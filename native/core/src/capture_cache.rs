//! warmup.warm_turns and the shared VectorCache wire format. Newly written disk
//! rows are float32 widened from float16, as Python's VectorCache.put/flush.
use crate::meaning;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub struct Lock(File);
impl Lock {
    pub fn acquire(path: &Path, blocking: bool) -> Run<Option<Self>> {
        std::fs::create_dir_all(path.parent().ok_or("lock parent")?).map_err(err)?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)
            .map_err(err)?;
        loop {
            #[cfg(windows)]
            let acquired = file.try_lock().is_ok();
            #[cfg(unix)]
            let acquired = {
                use std::os::fd::AsRawFd;
                let mut lock: libc::flock = unsafe { std::mem::zeroed() };
                lock.l_type = libc::F_WRLCK as _;
                lock.l_whence = libc::SEEK_SET as _;
                lock.l_start = 0;
                lock.l_len = 0;
                unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLK, &lock) == 0 }
            };
            if acquired {
                return Ok(Some(Self(file)));
            }
            if !blocking {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        #[cfg(windows)]
        let _ = self.0.unlock();
        // Closing the descriptor releases the POSIX record lock used by fasteners.
    }
}

pub use crate::capture_files::atomic;

fn meta(dir: &Path) -> Value {
    let empty = || json!({"keys":{},"generation":0});
    let Some(value) = std::fs::read(dir.join("index.json"))
        .ok()
        .and_then(|v| serde_json::from_slice::<Value>(&v).ok())
    else {
        return empty();
    };
    let Some(keys) = value["keys"].as_object() else {
        return empty();
    };
    if !keys.is_empty() {
        let Some(dim) = value["dim"].as_u64().filter(|d| *d > 0) else {
            return empty();
        };
        let rows = keys.values().map(Value::as_u64).collect::<Option<Vec<_>>>();
        let Some(count) = rows
            .and_then(|rows| rows.into_iter().max())
            .and_then(|r| r.checked_add(1))
            .and_then(|n| n.checked_mul(dim))
            .and_then(|n| n.checked_mul(4))
        else {
            return empty();
        };
        let blob = value["blob"].as_str().unwrap_or("vectors.f32");
        if Path::new(blob).components().count() != 1
            || std::fs::metadata(dir.join(blob)).map_or(true, |m| m.len() < count)
        {
            return empty();
        }
    }
    value
}
pub fn save(dir: &Path, model: &str, generation: u64, new: &[(String, Vec<f32>)]) -> Run<usize> {
    let _lock = Lock::acquire(&dir.join("save.lock"), true)?.ok_or("cache lock")?;
    let old = meta(dir);
    if old["generation"].as_u64().unwrap_or(0) != generation {
        return Ok(0);
    }
    let mut keys = old["keys"].as_object().cloned().ok_or("cache keys")?;
    let dim = old["dim"]
        .as_u64()
        .unwrap_or_else(|| new.first().map_or(0, |(_, r)| r.len() as u64)) as usize;
    if dim == 0 {
        return Ok(0);
    }
    let committed = keys
        .values()
        .filter_map(Value::as_u64)
        .max()
        .map_or(0, |i| i + 1) as usize;
    let blob = if let Some(name) = old["blob"].as_str() {
        // A broken committed prefix must never be paired with newly computed rows.
        if Path::new(name).components().count() != 1 {
            return Err("cache blob name".into());
        }
        let path = dir.join(name);
        if path.metadata().map_err(err)?.len() < (committed * dim * 4) as u64 {
            return Err("index ahead of its blob".into());
        }
        path
    } else {
        dir.join(format!(
            "vectors-{}-{}.f32",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
    };
    let mut f = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(&blob)
        .map_err(err)?;
    f.set_len((committed * dim * 4) as u64).map_err(err)?;
    f.seek(SeekFrom::End(0)).map_err(err)?;
    let mut added = 0;
    for (key, row) in new {
        if keys.contains_key(key) {
            continue;
        }
        if row.len() != dim {
            return Err("vector dimension mismatch".into());
        }
        keys.insert(key.clone(), json!(committed + added));
        for &x in row {
            f.write_all(&meaning::round16(x).to_le_bytes())
                .map_err(err)?;
        }
        added += 1;
    }
    f.flush().map_err(err)?;
    atomic(
        &dir.join("index.json"),
        &json!({"dim":dim,"model":old["model"].as_str().unwrap_or(model),"keys":keys,"blob":blob.file_name().unwrap().to_string_lossy(),"generation":generation}),
    )?;
    for entry in std::fs::read_dir(dir).map_err(err)?.flatten() {
        let p = entry.path();
        if p != blob
            && entry.file_name().to_string_lossy().starts_with("vectors")
            && p.extension().and_then(|s| s.to_str()) == Some("f32")
        {
            let _ = std::fs::remove_file(p);
        }
    }
    Ok(added)
}

fn clear(dir: &Path, model: &str) -> Run<()> {
    let _lock = Lock::acquire(&dir.join("save.lock"), true)?.ok_or("cache lock")?;
    let old = meta(dir);
    let blob = format!(
        "vectors-{}-{}.f32",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    std::fs::write(dir.join(&blob), []).map_err(err)?;
    atomic(
        &dir.join("index.json"),
        &json!({"dim":old["dim"],"model":model,"keys":{},"blob":blob,"generation":old["generation"].as_u64().unwrap_or(0)+1}),
    )?;
    for entry in std::fs::read_dir(dir).map_err(err)?.flatten() {
        let p = entry.path();
        if entry.file_name().to_string_lossy().starts_with("vectors")
            && entry.file_name() != blob.as_str()
            && p.extension().and_then(|s| s.to_str()) == Some("f32")
        {
            let _ = std::fs::remove_file(p);
        }
    }
    Ok(())
}

#[derive(Default)]
pub struct Warm {
    after: i64,
    generation: Option<u64>,
    verified: bool,
}
impl Warm {
    pub fn pass(
        &mut self,
        db: &rusqlite::Connection,
        path: &Path,
        model: &str,
        limit: usize,
        pace: bool,
        mut encode: impl FnMut(&[&str]) -> Run<Vec<Vec<f32>>>,
    ) -> Run<usize> {
        let dir = meaning::cache_dir(path, model);
        let metadata = meta(&dir);
        let generation = metadata["generation"].as_u64().unwrap_or(0);
        if self.generation != Some(generation) {
            self.after = 0;
            self.generation = Some(generation);
            self.verified = false;
        }
        let keys = metadata["keys"].as_object().cloned().unwrap_or_default();
        if keys.is_empty() {
            self.after = 0;
        }
        let mut q=db.prepare("SELECT rowid,content_redacted,content_z FROM conversation_turns WHERE rowid>?1 AND role IN ('user','assistant','document') ORDER BY role='assistant',happened_at DESC").map_err(err)?;
        let rows = q
            .query_map([self.after], |r| {
                Ok((r.get::<_, i64>(0)?, meaning::unpack(r.get(1)?, r.get(2)?)))
            })
            .map_err(err)?;
        let (mut high, mut complete) = (self.after, true);
        let mut texts = vec![];
        let mut cached = vec![];
        let mut seen = HashSet::new();
        for row in rows {
            let (revision, text) = row.map_err(err)?;
            high = high.max(revision);
            for (_, piece) in meaning::turn_pieces(&text) {
                let clean = meaning::py_strip(&piece)
                    .chars()
                    .take(2000)
                    .collect::<String>();
                let key = meaning::key(model, &clean);
                if !seen.contains(&clean) && !keys.contains_key(&key) {
                    seen.insert(clean.clone());
                    texts.push(clean);
                } else if cached.len() < 400 && !cached.contains(&clean) {
                    cached.push(clean);
                }
            }
            if texts.len() >= limit {
                complete = false;
                break;
            }
        }
        drop(q);
        texts.truncate(limit);
        if !self.verified {
            self.verified = true;
            if cached.len() >= 4 {
                cached.truncate(16);
                if let Ok(cache) = meaning::Cache::load(&dir) {
                    let refs = cached.iter().map(String::as_str).collect::<Vec<_>>();
                    let fresh = encode(&refs)?;
                    let old = cached
                        .iter()
                        .map(|t| cache.get(&meaning::key(model, t)))
                        .collect::<Vec<_>>();
                    let cosine = |a: &[f32], b: &[f32]| {
                        let dot = a
                            .iter()
                            .zip(b)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum::<f64>();
                        let na = a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                        let nb = b.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                        dot / (na * nb).max(1e-9)
                    };
                    let mut bad = 0;
                    for (i, row) in fresh.iter().enumerate() {
                        let mut best = (0, f64::NEG_INFINITY);
                        for (j, other) in old.iter().enumerate() {
                            let c = other.map_or(f64::NEG_INFINITY, |v| cosine(row, v));
                            if c > best.1 {
                                best = (j, c);
                            }
                        }
                        if !(best.0 == i && old[i].map_or(false, |v| cosine(row, v) >= 0.9)) {
                            bad += 1;
                        }
                    }
                    if bad > cached.len() / 2 {
                        clear(&dir, model)?;
                        self.after = 0;
                        self.generation = None;
                        return self.pass(db, path, model, limit, pace, encode);
                    }
                }
            }
        }
        let mut new = vec![];
        for batch in texts.chunks(128) {
            let chunk_size = if pace { 32 } else { 128 };
            let backlog = batch.len() > chunk_size;
            for chunk in batch.chunks(chunk_size) {
                let began = Instant::now();
                for four in chunk.chunks(4) {
                    let refs = four.iter().map(String::as_str).collect::<Vec<_>>();
                    let vectors = encode(&refs)?;
                    for (text, vector) in four.iter().zip(vectors) {
                        new.push((meaning::key(model, text), vector));
                    }
                }
                if pace && backlog {
                    std::thread::sleep(began.elapsed());
                }
            }
        }
        if !new.is_empty() {
            save(&dir, model, generation, &new)?;
        }
        if complete {
            self.after = high;
        }
        Ok(texts.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paced_batches_stale_generations_and_broken_prefix_recovery() {
        unsafe {
            rusqlite::ffi::sqlite3_initialize();
        }
        let root = std::env::temp_dir().join(format!(
            "turnbook-cache-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("scratch.sqlite");
        let model = "fixture/model";
        let dir = meaning::cache_dir(&path, model);
        let db = rusqlite::Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE conversation_turns(content_redacted TEXT,content_z BLOB,role TEXT,happened_at TEXT)").unwrap();
        for i in 0..64 {
            db.execute(
                "INSERT INTO conversation_turns VALUES(?1,NULL,'user','2026-11-05')",
                [format!("fixture piece {i:04}")],
            )
            .unwrap();
        }
        let mut state = Warm::default();
        let mut calls = vec![];
        let began = Instant::now();
        assert_eq!(
            state
                .pass(&db, &path, model, 128, true, |texts| {
                    calls.push(texts.len());
                    std::thread::sleep(Duration::from_millis(2));
                    Ok(vec![vec![0.12345, 1.0006]; texts.len()])
                })
                .unwrap(),
            64
        );
        assert_eq!(calls, vec![4; 16]);
        assert!(
            began.elapsed() >= Duration::from_millis(64),
            "backlog did not rest after its encode chunks"
        );
        assert_eq!(
            state
                .pass(&db, &path, model, 128, false, |_| panic!(
                    "idle cache re-encoded"
                ))
                .unwrap(),
            0
        );
        let metadata = meta(&dir);
        let blob = dir.join(metadata["blob"].as_str().unwrap());
        OpenOptions::new()
            .append(true)
            .open(&blob)
            .unwrap()
            .write_all(b"unpublished tail")
            .unwrap();
        let foreign = meaning::key(model, "foreign text");
        assert_eq!(
            save(&dir, model, 0, &[(foreign.clone(), vec![0.5, 0.25])]).unwrap(),
            1
        );
        assert_eq!(blob.metadata().unwrap().len(), 65 * 2 * 4);
        assert_eq!(
            meaning::Cache::load(&dir).unwrap().get(&foreign).unwrap(),
            &[0.5, 0.25]
        );
        clear(&dir, model).unwrap();
        assert_eq!(std::fs::read_dir(&dir).unwrap().flatten()
            .filter(|e|e.file_name().to_string_lossy().starts_with("vectors")).count(),1);
        assert_eq!(
            save(&dir, model, 0, &[(foreign, vec![0.5, 0.25])]).unwrap(),
            0,
            "stale writer revived cleared vectors"
        );
        assert_eq!(
            state
                .pass(&db, &path, model, 10, false, |t| Ok(vec![
                    vec![0.1, 0.2];
                    t.len()
                ]))
                .unwrap(),
            10
        );
        assert_eq!(
            state
                .pass(&db, &path, model, 128, false, |t| Ok(vec![
                    vec![0.1, 0.2];
                    t.len()
                ]))
                .unwrap(),
            54
        );
        let metadata = meta(&dir);
        std::fs::write(dir.join(metadata["blob"].as_str().unwrap()), b"short").unwrap();
        assert_eq!(
            state
                .pass(&db, &path, model, 128, false, |t| Ok(vec![
                    vec![0.1, 0.2];
                    t.len()
                ]))
                .unwrap(),
            64,
            "broken committed prefix was trusted"
        );
        assert_eq!(meta(&dir)["keys"].as_object().unwrap().len(), 64);
        drop(db);
        // The path was created above under the OS temp directory and contains only this fixture.
        assert!(root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
}
