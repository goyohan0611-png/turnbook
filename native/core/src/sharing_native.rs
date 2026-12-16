//! Native sync-folder transport. All roots come from trusted startup configuration.
//! This is independent of the legacy IPC raw-read planner and its Windows scope policy.
use crate::{
    meaning::py_strip,
    sharing_crypto::{self, LineKey, SEALED},
    watchers, writes,
};
use fs2::FileExt;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub fn config_path() -> PathBuf {
    std::env::var_os("TURNBOOK_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| writes::home().join("config.json"))
}
pub fn config() -> Value {
    fs::read(config_path())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(json!({}))
}
pub fn save(changes: &Value) -> Run<()> {
    let path = config_path();
    fs::create_dir_all(path.parent().unwrap()).map_err(err)?;
    let _lock = lock(&path.with_extension("lock"))?;
    let mut settings = config();
    for (k, v) in changes.as_object().ok_or("CONFIG_OBJECT_REQUIRED")? {
        settings[k] = v.clone();
    }
    let text = serde_json::to_string_pretty(&settings).map_err(err)?;
    atomic(&path, text_newlines(&text).as_bytes())
}
pub fn atomic(path: &Path, bytes: &[u8]) -> Run<()> {
    let temp = path.with_file_name(format!(
        "{}.{}",
        path.file_name().unwrap().to_string_lossy(),
        crate::core_wire::random_hex(8)
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let result = (|| {
        let mut file = options.open(&temp).map_err(err)?;
        file.write_all(bytes).map_err(err)?;
        file.sync_all().map_err(err)?;
        drop(file);
        fs::rename(&temp, path).map_err(err)
    })();
    let _ = fs::remove_file(temp);
    result
}
pub(crate) fn lock(path: &Path) -> Run<File> {
    fs::create_dir_all(path.parent().unwrap()).map_err(err)?;
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(err)?;
    file.lock_exclusive().map_err(err)?;
    Ok(file)
}
pub fn text_newlines(s: &str) -> String {
    if cfg!(windows) {
        s.replace('\n', "\r\n")
    } else {
        s.to_string()
    }
}
pub(crate) fn text_read(path: &Path) -> Run<String> {
    Ok(fs::read_to_string(path)
        .map_err(err)?
        .replace("\r\n", "\n")
        .replace('\r', "\n"))
}
pub fn splitlines(s: &str) -> impl Iterator<Item = &str> {
    s.split_terminator([
        '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}',
        '\u{2029}',
    ])
}
pub(crate) fn append_file(path: &Path, lines: &[String]) -> Run<usize> {
    fs::create_dir_all(path.parent().unwrap()).map_err(err)?;
    let torn = File::open(path)
        .and_then(|mut f| {
            f.seek(SeekFrom::End(-1))?;
            let mut b = [0u8];
            f.read_exact(&mut b)?;
            Ok(b[0] != b'\n')
        })
        .unwrap_or(false);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(err)?;
    let text = format!("{}{}\n", if torn { "\n" } else { "" }, lines.join("\n"));
    file.write_all(text_newlines(&text).as_bytes())
        .map_err(err)?;
    file.sync_all().map_err(err)?;
    Ok(lines.len())
}
pub fn device_name() -> String {
    let raw = std::env::var("TURNBOOK_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or("device".into());
    let mut result = String::new();
    for c in crate::text::casefold(&raw).chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            result.push(c);
        } else if !result.ends_with('-') {
            result.push('-');
        }
    }
    let s = result.trim_matches('-');
    if s.is_empty() {
        "device".into()
    } else {
        s.into()
    }
}
pub fn log_name() -> Run<String> {
    if std::env::var("TURNBOOK_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .is_some()
    {
        return Ok(device_name());
    }
    if let Some(name) = config()["log_name"].as_str().filter(|s| !s.is_empty()) {
        return Ok(name.into());
    }
    let name = format!("{}-{}", device_name(), crate::core_wire::random_hex(3));
    // Hold the same config lock across check and write, retaining another process's suffix.
    let target = config_path();
    let _lock = lock(&target.with_extension("lock"))?;
    let mut settings = config();
    if let Some(name) = settings["log_name"].as_str().filter(|s| !s.is_empty()) {
        return Ok(name.into());
    }
    settings["log_name"] = json!(name);
    atomic(
        &target,
        text_newlines(&serde_json::to_string_pretty(&settings).map_err(err)?).as_bytes(),
    )?;
    Ok(name)
}
pub fn envelope(kind: &str, record: &Value, written_at: &str) -> Run<String> {
    if !["memory", "turn", "forget"].contains(&kind) {
        return Err("UNKNOWN_LOG_KIND".into());
    }
    Ok(sharing_crypto::line_json(
        &json!({"kind":kind,"device":device_name(),"written_at":written_at,"record":record}),
    ))
}
pub struct Folder {
    pub root: PathBuf,
    down: Option<Instant>,
}
impl Folder {
    pub fn new(root: &Path) -> Self {
        Self {
            root: watchers::resolve(root),
            down: None,
        }
    }
    pub fn id(&self) -> String {
        self.root.to_string_lossy().into_owned()
    }
    pub fn key(&self) -> Option<LineKey> {
        config()["folder_keys"][self.id()]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(LineKey::from_password)
    }
    pub fn log(&self) -> Run<PathBuf> {
        Ok(self.root.join("log").join(format!("{}.jsonl", log_name()?)))
    }
    pub fn append(&mut self, lines: &[String], require_delivery: bool) -> Run<usize> {
        if lines.is_empty() {
            return Ok(0);
        }
        let outbox = writes::home().join("outbox.jsonl");
        let _lock = if require_delivery {
            None
        } else {
            Some(lock(&outbox.with_extension("lock"))?)
        };
        let down = self
            .down
            .map_or(false, |t| t.elapsed() < Duration::from_secs(60));
        let waiting = if !require_delivery && !down && outbox.exists() {
            text_read(&outbox)?
                .split('\n')
                .filter(|l| !py_strip(l).is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        let mut all = waiting.clone();
        all.extend_from_slice(lines);
        let result = if down {
            Err("shared log unreachable a moment ago".into())
        } else {
            self.send(&all)
        };
        match result {
            Ok(_) => {
                self.down = None;
                if !waiting.is_empty() {
                    fs::remove_file(outbox).map_err(err)?;
                }
                Ok(lines.len())
            }
            Err(error) => {
                self.down = Some(Instant::now());
                if require_delivery {
                    return Err(error);
                }
                append_file(&outbox, lines)
            }
        }
    }
    pub fn send(&self, lines: &[String]) -> Run<usize> {
        let key = self.key();
        if self.root.join("sealed.json").exists() && key.is_none() {
            return Err("FOLDER_PASSWORD_NEEDED".into());
        }
        let sealed = lines
            .iter()
            .map(|line| match &key {
                Some(k) => k.seal(line.as_bytes()).map(|s| format!("{SEALED}{s}")),
                None => Ok(line.clone()),
            })
            .collect::<Run<Vec<_>>>()?;
        append_file(&self.log()?, &sealed)
    }
    pub fn lock_folder(&self, supplied: Option<&str>) -> Run<Option<String>> {
        let marker = self.root.join("sealed.json");
        let mut keys = config()["folder_keys"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let old = keys
            .get(&self.id())
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let mut made = None;
        let password = if marker.exists() {
            let pw = supplied
                .filter(|s| !s.is_empty())
                .or(old)
                .ok_or("FOLDER_PASSWORD_NEEDED")?;
            let check: Value = serde_json::from_slice(&fs::read(&marker).map_err(err)?)
                .map_err(|_| "FOLDER_PASSWORD_WRONG")?;
            if LineKey::from_password(pw)
                .open(check["check"].as_str().ok_or("FOLDER_PASSWORD_WRONG")?)
                .is_none()
            {
                return Err("FOLDER_PASSWORD_WRONG".into());
            }
            pw.to_string()
        } else if let Some(old) = old.filter(|_| supplied.filter(|s| !s.is_empty()).is_none()) {
            old.into()
        } else {
            use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
            let mut random = [0u8; 12];
            getrandom::getrandom(&mut random).map_err(err)?;
            let pw = supplied
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| URL_SAFE_NO_PAD.encode(random));
            made = Some(pw.clone());
            pw
        };
        let changed = old != Some(password.as_str());
        keys.insert(self.id(), json!(password));
        let mut changes = json!({"folder_keys":keys});
        if changed {
            changes["folder_reread"] = json!(self.id());
        }
        save(&changes)?;
        if !marker.exists() {
            fs::create_dir_all(&self.root).map_err(err)?;
            fs::write(
                marker,
                sharing_crypto::line_json(
                    &json!({"check":LineKey::from_password(&password).seal(b"turnbook")?}),
                ),
            )
            .map_err(err)?;
        }
        self.seal_own_log()?;
        Ok(made)
    }
    fn seal_own_log(&self) -> Run<usize> {
        let outbox = writes::home().join("outbox.jsonl");
        let _lock = lock(&outbox.with_extension("lock"))?;
        let log = self.log()?;
        if !log.exists() {
            return Ok(0);
        }
        let key = self.key().ok_or("FOLDER_PASSWORD_NEEDED")?;
        let text = text_read(&log)?;
        let mut count = 0;
        let lines = splitlines(&text)
            .filter(|s| !py_strip(s).is_empty())
            .map(|s| {
                if s.starts_with(SEALED) {
                    Ok(s.to_string())
                } else {
                    count += 1;
                    key.seal(s.as_bytes()).map(|s| format!("{SEALED}{s}"))
                }
            })
            .collect::<Run<Vec<_>>>()?;
        if count > 0 {
            let temporary = log.with_extension("sealing");
            fs::write(&temporary, text_newlines(&(lines.join("\n") + "\n"))).map_err(err)?;
            fs::rename(temporary, log).map_err(err)?;
        }
        Ok(count)
    }
    fn logs(&self) -> Run<Vec<PathBuf>> {
        let entries = match fs::read_dir(self.root.join("log")) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => return Err(err(e)),
        };
        let mut logs = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                #[cfg(windows)]
                {
                    p.extension()
                        .map_or(false, |s| s.eq_ignore_ascii_case("jsonl"))
                }
                #[cfg(not(windows))]
                {
                    p.extension().map_or(false, |s| s == "jsonl")
                }
            })
            .collect::<Vec<_>>();
        logs.sort_by(|a, b| {
            #[cfg(windows)]
            {
                crate::text::casefold(&a.to_string_lossy())
                    .cmp(&crate::text::casefold(&b.to_string_lossy()))
            }
            #[cfg(not(windows))]
            {
                a.cmp(b)
            }
        });
        Ok(logs)
    }
    pub fn read(
        &self,
        db: &Connection,
        mut budget: usize,
    ) -> Run<(Vec<String>, Vec<(String, u64, Option<String>)>, bool)> {
        let key = self.key();
        if self.root.join("sealed.json").exists() && key.is_none() {
            return Ok((vec![], vec![], false));
        }
        if config()["folder_reread"].as_str() == Some(&self.id()) {
            db.execute(
                "DELETE FROM brain_log_cursor WHERE source NOT LIKE 'postgres%'",
                [],
            )
            .map_err(err)?;
            save(&json!({"folder_reread":null}))?;
        }
        let (mut lines, mut cursors, mut more) = (vec![], vec![], false);
        for path in self.logs()? {
            if budget == 0 {
                more = true;
                break;
            }
            let source = path.file_name().unwrap().to_string_lossy().into_owned();
            let row: Option<(u64, Option<String>)> = db
                .query_row(
                    "SELECT offset,mark FROM brain_log_cursor WHERE source=?1",
                    [&source],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()
                .map_err(err)?;
            let (mut start, mark) = row.unwrap_or((0, None));
            let size = fs::metadata(&path).map_err(err)?.len();
            let mut file = File::open(&path).map_err(err)?;
            if size < start {
                start = 0;
            } else if start > 0 {
                if let Some(mark) = mark.filter(|s| !s.is_empty()) {
                    if mark_at(&mut file, start)? != mark {
                        start = 0;
                    }
                }
            }
            if size == start {
                continue;
            }
            file.seek(SeekFrom::Start(start)).map_err(err)?;
            let mut reader = BufReader::new(&mut file);
            let mut data = vec![];
            reader
                .by_ref()
                .take(budget as u64)
                .read_to_end(&mut data)
                .map_err(err)?;
            if start + (data.len() as u64) < size {
                reader.read_until(b'\n', &mut data).map_err(err)?;
            }
            let end = data.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
            more |= start + (data.len() as u64) < size;
            budget = budget.saturating_sub(end);
            if end > 0 {
                cursors.push((
                    source,
                    start + end as u64,
                    Some(mark_at(&mut file, start + end as u64)?),
                ));
            }
            for line in splitlines(&String::from_utf8_lossy(&data[..end])) {
                let line = py_strip(line);
                if line.is_empty() {
                    continue;
                }
                if let Some(s) = sharing_crypto::opened(key.as_ref(), line, false) {
                    lines.push(s);
                }
            }
        }
        Ok((lines, cursors, more))
    }
    pub fn scrub(&self, ids: &Value) -> Run<usize> {
        let keys = id_keys(ids);
        if keys.is_empty() {
            return Ok(0);
        }
        let key = self.key();
        let mut removed = 0;
        for path in self.logs()? {
            removed += blank(
                &path,
                |line| {
                    let text = String::from_utf8_lossy(line);
                    let text = py_strip(&text);
                    let opened = sharing_crypto::opened(key.as_ref(), text, false);
                    let s = opened.as_deref().filter(|s| !s.is_empty()).unwrap_or(text);
                    !s.contains("\"kind\": \"forget\"") && keys.iter().any(|k| s.contains(k))
                },
                true,
            )?;
        }
        Ok(removed)
    }
}
fn mark_at(file: &mut File, end: u64) -> Run<String> {
    file.seek(SeekFrom::Start(end.saturating_sub(4096)))
        .map_err(err)?;
    let mut bytes = vec![];
    file.take(end.min(4096))
        .read_to_end(&mut bytes)
        .map_err(err)?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}
pub fn cursor_db(path: &Path) -> Run<Connection> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    let db = Connection::open(path).map_err(err)?;
    db.busy_timeout(Duration::from_secs(30)).map_err(err)?;
    db.execute_batch("CREATE TABLE IF NOT EXISTS brain_log_cursor(source TEXT PRIMARY KEY,offset INTEGER NOT NULL);CREATE TABLE IF NOT EXISTS brain_log_pending(line TEXT PRIMARY KEY);").map_err(err)?;
    let has_mark = db
        .prepare("PRAGMA table_info(brain_log_cursor)")
        .map_err(err)?
        .query_map([], |r| r.get::<_, String>(1))
        .map_err(err)?
        .any(|r| r.as_deref() == Ok("mark"));
    if !has_mark {
        if let Err(e) = db.execute("ALTER TABLE brain_log_cursor ADD COLUMN mark TEXT", []) {
            if !e.to_string().contains("duplicate column") {
                return Err(err(e));
            }
        }
    }
    Ok(db)
}
pub fn id_keys(ids: &Value) -> Vec<String> {
    // _keys uses ensure_ascii=True even though shared envelopes themselves use Unicode.
    fn ascii_string(s: &str) -> String {
        let mut out = String::from("\"");
        for c in s.chars() {
            if c as u32 >= 128 {
                for u in c.encode_utf16(&mut [0; 2]) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            } else {
                let q = serde_json::to_string(&c.to_string()).unwrap();
                out.push_str(&q[1..q.len() - 1]);
            }
        }
        out.push('"');
        out
    }
    let mut keys = vec![];
    for (name, field) in [("turn_ids", "turn_id"), ("memory_ids", "memory_id")] {
        for id in ids[name]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            keys.push(format!("\"{field}\": {}", ascii_string(id)));
        }
    }
    keys
}
pub fn blank(path: &Path, mut doomed: impl FnMut(&[u8]) -> bool, strict: bool) -> Run<usize> {
    let result = (|| {
        let mut reader = BufReader::new(File::open(path).map_err(err)?);
        let (mut spans, mut offset) = (vec![], 0u64);
        let mut line = vec![];
        while reader.read_until(b'\n', &mut line).map_err(err)? > 0 {
            let body = if line.last() == Some(&b'\n') {
                &line[..line.len() - 1]
            } else {
                &line
            };
            if doomed(body) {
                spans.push((offset, body.len()));
            }
            offset += line.len() as u64;
            line.clear();
        }
        if !spans.is_empty() {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .map_err(err)?;
            for (offset, size) in &spans {
                file.seek(SeekFrom::Start(*offset)).map_err(err)?;
                file.write_all(&vec![b' '; *size]).map_err(err)?;
            }
        }
        Ok(spans.len())
    })();
    if !path.exists() || !strict && result.is_err() {
        Ok(0)
    } else {
        result
    }
}
pub fn drop_outbox(ids: &Value) -> Run<usize> {
    let path = writes::home().join("outbox.jsonl");
    if !path.exists() {
        return Ok(0);
    }
    let _lock = lock(&path.with_extension("lock"))?;
    let text = text_read(&path)?;
    let keys = id_keys(ids);
    let lines = splitlines(&text).collect::<Vec<_>>();
    let kept = lines
        .iter()
        .filter(|s| s.contains("\"kind\": \"forget\"") || !keys.iter().any(|k| s.contains(k)))
        .copied()
        .collect::<Vec<_>>();
    if kept.len() != lines.len() {
        fs::write(
            path,
            text_newlines(&kept.iter().map(|s| format!("{s}\n")).collect::<String>()),
        )
        .map_err(err)?;
    }
    Ok(lines.len() - kept.len())
}

pub(crate) fn open_store(path: &Path) -> Run<Connection> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    let db = Connection::open(path).map_err(err)?;
    db.busy_timeout(Duration::from_secs(30)).map_err(err)?;
    db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")
        .map_err(err)?;
    db.execute_batch(include_str!("sharing_schema.sql"))
        .map_err(err)?;
    for (k, v) in [
        ("store_id", crate::core_wire::random_hex(16)),
        ("contract_version", "local-brain-v0.1".into()),
        ("clock", "SOURCE_LOCAL".into()),
    ] {
        db.execute(
            "INSERT OR IGNORE INTO local_brain_meta VALUES(?1,?2)",
            params![k, v],
        )
        .map_err(err)?;
    }
    for (k, v) in [
        ("contract_version", "local-brain-v0.1"),
        ("clock", "SOURCE_LOCAL"),
    ] {
        let stored: String = db
            .query_row(
                "SELECT value FROM local_brain_meta WHERE key=?1",
                [k],
                |r| r.get(0),
            )
            .map_err(err)?;
        if stored != v {
            return Err("LOCAL_BRAIN_CLOCK_OR_CONTRACT_CHANGED".into());
        }
    }
    Ok(db)
}
fn land(
    mut items: Vec<(Value, String)>,
    db: &Connection,
    path: &Path,
) -> Run<(usize, usize, Vec<(Value, String)>)> {
    let (mut imported, mut conflicts) = (0, 0);
    while !items.is_empty() {
        let (mut progress, mut retry) = (false, vec![]);
        for (item, line) in items {
            let outcome = if item["kind"] == "memory" {
                crate::sharing_records::memory(db, &item["record"], path)
            } else {
                let mut turn = item["record"].clone();
                for k in ["source_ordinal", "redaction_count"] {
                    if k == "redaction_count" && turn.get(k).is_none() {
                        continue;
                    }
                    let n = turn[k]
                        .as_i64()
                        .or_else(|| turn[k].as_str().and_then(|s| s.trim().parse().ok()))
                        .or_else(|| turn[k].as_bool().map(i64::from));
                    if let Some(n) = n {
                        turn[k] = json!(n);
                    }
                }
                crate::capture_writer::record_turn(db, &turn)
            };
            // Every memory temporarily disabling foreign keys restores it before the next one.
            db.pragma_update(None, "foreign_keys", true).map_err(err)?;
            match outcome {
                Ok(value) => {
                    progress = true;
                    if value["disposition"] != "ALREADY_RECORDED"
                        && value["disposition"] != "FORGOTTEN"
                    {
                        imported += 1;
                    }
                }
                Err(e) if e == "SUPERSEDED_LOCAL_MEMORY_NOT_FOUND" => retry.push((item, line)),
                // Domain validation errors are conflicts; SQL and I/O failures must not advance cursors.
                Err(e)
                    if !e.is_empty() && e.bytes().all(|b| b.is_ascii_uppercase() || b == b'_') =>
                {
                    conflicts += 1
                }
                Err(e) => return Err(e),
            }
        }
        items = retry;
        if !progress {
            break;
        }
    }
    Ok((imported, conflicts, items))
}
impl Folder {
    pub fn sync_batch(&self, path: &Path, budget: usize) -> Run<(Value, bool)> {
        let cursor = cursor_db(path)?;
        let (fresh, cursors, more) = self.read(&cursor, budget)?;
        import_batch(path, fresh, cursors, more, |ids| self.scrub(ids))
    }
}

/// Shared importer: record commits precede cursor commits for both transports.
pub(crate) fn import_batch(path: &Path, fresh: Vec<String>,
    cursors: Vec<(String, u64, Option<String>)>, more: bool,
    mut scrub: impl FnMut(&Value) -> Run<usize>) -> Run<(Value, bool)> {
        let cursor = cursor_db(path)?;
        let pending = cursor
            .prepare("SELECT line FROM brain_log_pending")
            .map_err(err)?
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        if pending.is_empty() && fresh.is_empty() && cursors.is_empty() {
            return Ok((json!({"imported":0,"conflicts":0,"waiting":0}), false));
        }
        let mut items = pending
            .into_iter()
            .chain(fresh)
            .filter_map(|line| {
                let item: Value = serde_json::from_str(&line).ok()?;
                let kind = item["kind"].as_str()?;
                if !["memory", "turn", "forget"].contains(&kind)
                    || !item["record"].is_object()
                    || item.get("written_at").map_or(false, |v| !v.is_string())
                {
                    return None;
                }
                Some((item, line))
            })
            .collect::<Vec<_>>();
        items.sort_by(|a, b| {
            a.0["written_at"]
                .as_str()
                .unwrap_or("")
                .cmp(b.0["written_at"].as_str().unwrap_or(""))
        });
        let forgets = items
            .iter()
            .filter(|(v, _)| v["kind"] == "forget")
            .map(|(v, _)| v["record"].clone())
            .collect::<Vec<_>>();
        items.retain(|(v, _)| v["kind"] != "forget");
        let db = open_store(path)?;
        let (mut imported, mut conflicts, mut waiting) = land(items, &db, path)?;
        if !forgets.is_empty() {
            for ids in &forgets {
                // Received tombstones use the same propagated-copy, queue and staging cleanup
                // as a local forget, with no second outbound notice.
                forget_ids(path, ids, None)?;
            }
            let mut ids = json!({"turn_ids":[],"memory_ids":[]});
            for record in &forgets {
                for k in ["turn_ids", "memory_ids"] {
                    ids[k]
                        .as_array_mut()
                        .unwrap()
                        .extend(record[k].as_array().into_iter().flatten().cloned());
                }
            }
            let _ = scrub(&ids);
            if !waiting.is_empty() {
                let (i, c, w) = land(waiting, &db, path)?;
                imported += i;
                conflicts += c;
                waiting = w;
            }
        }
        // Imports commit first. A crash here causes a safe idempotent re-read.
        cursor.execute_batch("BEGIN").map_err(err)?;
        let committed: Run<()> = (|| {
            for (source, offset, mark) in cursors {
                cursor.execute("INSERT OR REPLACE INTO brain_log_cursor(source,offset,mark) VALUES(?1,?2,?3)",params![source,offset,mark]).map_err(err)?;
            }
            cursor
                .execute("DELETE FROM brain_log_pending", [])
                .map_err(err)?;
            for (_, line) in &waiting {
                cursor
                    .execute("INSERT OR IGNORE INTO brain_log_pending VALUES(?1)", [line])
                    .map_err(err)?;
            }
            Ok(())
        })();
        cursor
            .execute_batch(if committed.is_ok() {
                "COMMIT"
            } else {
                "ROLLBACK"
            })
            .map_err(err)?;
        committed?;
        Ok((
            json!({"imported":imported,"conflicts":conflicts,"waiting":waiting.len()}),
            more,
        ))
}
impl Folder {
    pub fn sync(&self, path: &Path) -> Run<Value> {
        retry_deletions(path, None, true)?;
        let (mut imported, mut conflicts) = (0, 0);
        loop {
            let (result, more) = self.sync_batch(path, 8 * 1024 * 1024)?;
            imported += result["imported"].as_u64().unwrap();
            conflicts += result["conflicts"].as_u64().unwrap();
            if !more {
                return Ok(
                    json!({"imported":imported,"conflicts":conflicts,"waiting":result["waiting"]}),
                );
            }
        }
    }
}

/// Only folders are claimed here; the ordered Postgres migration has a separate transport.
pub fn configured(service: &Value) -> Option<Folder> {
    let value = service["memory_folder"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("TURNBOOK_FOLDER")
                .ok()
                .filter(|s| !s.is_empty())
        })
        .or_else(|| config()["memory_folder"].as_str().map(str::to_owned))?;
    if value.is_empty()
        || value == "local"
        || value.starts_with("gm1.")
        || value.starts_with("postgres://")
        || value.starts_with("postgresql://")
    {
        return None;
    }
    let base = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .unwrap_or_default();
    let path = if value == "~" {
        PathBuf::from(base)
    } else if value.starts_with("~/") || value.starts_with("~\\") {
        PathBuf::from(base).join(&value[2..])
    } else {
        PathBuf::from(value)
    };
    Some(Folder::new(&path))
}
pub fn scrub_staging(contents: &[String]) -> Run<usize> {
    let wanted = contents
        .iter()
        .map(|s| py_strip(s))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    if wanted.is_empty() {
        return Ok(0);
    }
    fn matched(v: &Value, wanted: &[&str]) -> bool {
        match v {
            Value::String(s) => crate::redact::redact(s, true, false)
                .map_or(false, |(s, _)| wanted.contains(&py_strip(&s))),
            Value::Array(a) => a.iter().any(|v| matched(v, wanted)),
            Value::Object(o) => o.values().any(|v| matched(v, wanted)),
            _ => false,
        }
    }
    let mut roots = vec![writes::home().join("opencode")];
    if let Ok(entries) = fs::read_dir(writes::home().join("hooks")) {
        roots.extend(entries.filter_map(Result::ok).map(|e| e.path()));
    }
    let mut count = 0;
    for root in roots {
        if let Ok(entries) = fs::read_dir(root) {
            for path in entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().map_or(false, |e| e == "jsonl"))
            {
                count += blank(
                    &path,
                    |line| {
                        serde_json::from_slice::<Value>(line)
                            .ok()
                            .map_or(false, |v| matched(&v, &wanted))
                    },
                    false,
                )?;
            }
        }
    }
    Ok(count)
}
pub fn forget_ids(path: &Path, ids: &Value, folder: Option<&Folder>) -> Run<Value> {
    forget_destination(path, ids, folder.map(|f| f.id()).as_deref())
}
pub(crate) fn forget_destination(path: &Path, ids: &Value, destination: Option<&str>) -> Run<Value> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    if ids["turn_ids"].as_array().map_or(true, |a| a.is_empty())
        && ids["memory_ids"].as_array().map_or(true, |a| a.is_empty())
    {
        let retry = retry_deletions(path, destination, false)?;
        let mut result = json!({"turns":0,"memories":0});
        for (key, value) in retry.as_object().unwrap() {
            result[key] = value.clone();
        }
        return Ok(result);
    }
    let db = Connection::open(path).map_err(err)?;
    db.busy_timeout(Duration::from_secs(30)).map_err(err)?;
    let turns = ids["turn_ids"].as_array().cloned().unwrap_or_default();
    let mut contents = vec![];
    let has_turns = db
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE name='conversation_turns'",
            [],
            |_| Ok(()),
        )
        .is_ok();
    if has_turns {
        for id in &turns {
            if let Some(text) = db
                .query_row(
                    "SELECT content_redacted,content_z FROM conversation_turns WHERE turn_id=?1",
                    [id.as_str()],
                    |r| Ok(crate::meaning::unpack(r.get(0)?, r.get(1)?)),
                )
                .optional()
                .map_err(err)?
            {
                contents.push(text);
            }
        }
    }
    let mut request = ids.clone();
    request["turn_ids"] = json!(turns);
    if !request["memory_ids"].is_array() {
        request["memory_ids"] = json!([]);
    }
    request["ids"] = json!([]);
    if let Some(destination) = destination {
        request["destination"] = json!(destination);
    }
    let erased = writes::forget(&db, &request)?;
    request["memory_ids"] = erased["memory_ids"]
        .as_array()
        .map(|a| json!(a))
        .unwrap_or(json!([]));
    let mut result = json!({"turns":erased["turns"],"memories":erased["memories"]});
    drop(db);
    drop_outbox(&request)?;
    result["staging_lines_removed"] = json!(scrub_staging(&contents)?);
    let retry = retry_deletions(path, destination, false)?;
    for (k, v) in retry.as_object().unwrap() {
        result[k] = v.clone();
    }
    Ok(result)
}
pub fn retry_deletions(path: &Path, destination: Option<&str>, wait: bool) -> Run<Value> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    let mut outcome = json!({"shared_lines_removed":0,"shared_delete_pending":0});
    if !path.is_file() {
        return Ok(outcome);
    }
    let db = Connection::open(path).map_err(err)?;
    db.busy_timeout(Duration::from_secs(30)).map_err(err)?;
    if db
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE name='forget_jobs'",
            [],
            |_| Ok(()),
        )
        .is_err()
    {
        return Ok(outcome);
    }
    let now = crate::capture_loop::epoch();
    let mut query = db
        .prepare("SELECT job_id,destination,ids_json,sent,attempts,next_try FROM forget_jobs")
        .map_err(err)?;
    let jobs = query
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, bool>(3)?,
                r.get::<_, u32>(4)?,
                r.get::<_, f64>(5)?,
            ))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    drop(query);
    let mut removed = 0;
    for (job, target, payload, sent, attempts, next_try) in jobs {
        if destination.map_or(false, |d| d != target) || wait && next_try > now {
            continue;
        }
        // URL jobs use libpq, never a local path named after a URL.
        if target.starts_with("postgres://") || target.starts_with("postgresql://") {
            let ids: Value = serde_json::from_str(&payload).map_err(err)?;
            let result = (|| {
                drop_outbox(&ids)?;
                let mut hub = crate::sharing_pg::Hub::configured(&target)?;
                if !sent {
                    hub.append(&[envelope("forget", &ids, &crate::capture_loop::now())?])?;
                    db.execute("UPDATE forget_jobs SET sent=1 WHERE job_id=?1", [&job]).map_err(err)?;
                }
                hub.scrub(&ids)
            })();
            match result {
                Ok(n) => { removed += n; db.execute("DELETE FROM forget_jobs WHERE job_id=?1", [&job]).map_err(err)?; },
                Err(_) => { db.execute("UPDATE forget_jobs SET attempts=attempts+1,last_error='OperationalError',next_try=?1 WHERE job_id=?2",
                    params![now+(60.0*2f64.powi(attempts.min(6) as i32)).min(3600.0),job]).map_err(err)?; },
            }
            continue;
        }
        let ids: Value = serde_json::from_str(&payload).map_err(err)?;
        let mut folder = Folder::new(Path::new(&target));
        let result = (|| {
            drop_outbox(&ids)?;
            if !sent {
                folder.append(
                    &[envelope("forget", &ids, &crate::capture_loop::now())?],
                    true,
                )?;
                db.execute("UPDATE forget_jobs SET sent=1 WHERE job_id=?1", [&job])
                    .map_err(err)?;
            }
            folder.scrub(&ids)
        })();
        match result {
            Ok(n) => {
                removed += n;
                db.execute("DELETE FROM forget_jobs WHERE job_id=?1", [&job])
                    .map_err(err)?;
            }
            Err(e) => {
                let kind = if e.contains("Access is denied")
                    || e.contains("Permission denied")
                    || e.contains("FOLDER_PASSWORD_NEEDED")
                {
                    "PermissionError"
                } else {
                    "OSError"
                };
                db.execute("UPDATE forget_jobs SET attempts=attempts+1,last_error=?1,next_try=?2 WHERE job_id=?3",params![kind,crate::capture_loop::epoch()+(60.0*2f64.powi(attempts.min(6) as i32)).min(3600.0),job]).map_err(err)?;
            }
        }
    }
    let count: i64 = if let Some(target) = destination {
        db.query_row(
            "SELECT count(*) FROM forget_jobs WHERE destination=?1",
            [target],
            |r| r.get(0),
        )
        .map_err(err)?
    } else {
        db.query_row("SELECT count(*) FROM forget_jobs", [], |r| r.get(0))
            .map_err(err)?
    };
    outcome["shared_lines_removed"] = json!(removed);
    outcome["shared_delete_pending"] = json!(count);
    Ok(outcome)
}
