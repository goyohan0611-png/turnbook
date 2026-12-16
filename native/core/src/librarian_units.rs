//! Rebuildable exchange units. No generative model and no work on the hook thread.
use crate::librarian_tokenizer::CompactTokenizer;
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::time::{Duration, Instant};
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
pub fn spaced(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<_> = m.keys().collect();
            keys.sort();
            format!(
                "{{{}}}",
                keys.iter()
                    .map(|k| format!("{}: {}", serde_json::to_string(k).unwrap(), spaced(&m[*k])))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        Value::Array(a) => format!("[{}]", a.iter().map(spaced).collect::<Vec<_>>().join(", ")),
        _ => serde_json::to_string(v).unwrap(),
    }
}
pub fn build_units(history: &Value, history_id: &str) -> Run<Vec<Value>> {
    let mut units = Vec::new();
    static FILE: std::sync::OnceLock<fancy_regex::Regex> = std::sync::OnceLock::new();
    static CHANGED: std::sync::OnceLock<fancy_regex::Regex> = std::sync::OnceLock::new();
    let file=FILE.get_or_init(||fancy_regex::Regex::new(&crate::python_regex::pattern(r"(?<!\w)(?:[A-Za-z]:[/\\]|/)?(?:[\w.@-]+[/\\])*[\w.@-]+\.(?:rs|py|tsx?|jsx?|json|toml|md|sql|ya?ml|css|html|sh|cpp|h)(?!\w)")).expect("file pattern"));
    let changed=CHANGED.get_or_init(||fancy_regex::Regex::new(&crate::python_regex::pattern(r"(?i)\b(?:edit(?:ed)?|modif(?:y|ied)|add(?:ed)?|creat(?:e|ed)|chang(?:e|ed)|delet(?:e|ed)|renam(?:e|ed)|updat(?:e|ed)|fix(?:ed)?|patch(?:ed)?)\b|수정|추가|생성|변경|삭제")).expect("changed pattern"));
    for (si, session) in history["sessions"]
        .as_array()
        .ok_or("SESSIONS")?
        .iter()
        .enumerate()
    {
        let turns = session["turns"].as_array().ok_or("TURNS")?;
        let mut t = 0;
        while t < turns.len() {
            let user = &turns[t];
            if user["role"] != "user" {
                t += 1;
                continue;
            }
            let assistant = turns
                .get(t + 1)
                .filter(|a| a["role"] == "assistant")
                .cloned()
                .unwrap_or(json!({}));
            let mut refs = vec![json!([si, t])];
            if assistant.get("role").is_some() {
                refs.push(json!([si, t + 1]));
            }
            let did: Vec<String> = s(&assistant, "text")
                .split([
                    '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}',
                    '\u{2028}', '\u{2029}',
                ])
                .map(crate::meaning::py_strip)
                .filter(|l| l.starts_with("Did:"))
                .map(str::to_string)
                .collect();
            let mut files = BTreeSet::new();
            for value in [session, user, &assistant] {
                if let Some(a) = value["files_changed"].as_array() {
                    for p in a {
                        files.insert(p.as_str().ok_or("FILE_STRING")?.to_string());
                    }
                }
            }
            for line in &did {
                if changed.is_match(line).map_err(err)? {
                    for m in file.find_iter(line) {
                        files.insert(m.map_err(err)?.as_str().to_string());
                    }
                }
            }
            let field = |key: &str| {
                user.get(key)
                    .or_else(|| session.get(key))
                    .or_else(|| history.get(key))
                    .cloned()
                    .unwrap_or(json!("unknown"))
            };
            let header = json!({"date":session["date"],"app":field("app"),"project_folder":field("project_folder"),"files_changed":files,"did":did});
            let mut lines = vec![
                format!("Date: {}", s(&header, "date")),
                format!("App: {}", s(&header, "app")),
                format!("Project: {}", s(&header, "project_folder")),
            ];
            if !files.is_empty() {
                lines.push(format!(
                    "Files: {}",
                    files.into_iter().collect::<Vec<_>>().join(", ")
                ));
            }
            lines.extend(did);
            let header_text = lines.join("\n");
            let mut unit = json!({"id":format!("{history_id}:s{si}:u{t}"),"history":history_id,"refs":refs,"header":header,"header_text":header_text,"user":user["text"],"assistant":s(&assistant,"text"),"previous_id":null,"next_id":null,"version":"exchange-v1"});
            unit["text"] = json!(format!(
                "{}\nUser: {}\nAssistant: {}",
                s(&unit, "header_text"),
                s(&unit, "user"),
                s(&unit, "assistant")
            ));
            unit["source_sha256"] = json!(hex::encode(Sha256::digest(spaced(&unit).as_bytes())));
            t += refs.len();
            units.push(unit);
        }
    }
    for i in 0..units.len() {
        if i > 0 {
            units[i]["previous_id"] = units[i - 1]["id"].clone();
        }
        if i + 1 < units.len() {
            units[i]["next_id"] = units[i + 1]["id"].clone();
        }
    }
    Ok(units)
}
pub fn clip(text: &str, tok: &CompactTokenizer, budget: usize) -> Run<String> {
    if tok.pieces(text)?.len() <= budget {
        return Ok(text.into());
    }
    let chars: Vec<char> = text.chars().collect();
    let (mut lo, mut hi) = (0, chars.len());
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let part: String = chars[..mid].iter().collect();
        if tok.pieces(&part)?.len() <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut result: String = chars[..lo].iter().collect();
    while tok.pieces(&result)?.len() > budget {
        result.pop();
    }
    Ok(result)
}
pub fn prepare(unit: &Value, tok: &CompactTokenizer, budget: usize) -> Run<String> {
    let header = clip(s(unit, "header_text"), tok, (budget / 5).min(20).max(10))?;
    let available =
        budget.saturating_sub(tok.pieces(&format!("{header}\nUser: \nAssistant: "))?.len());
    let user = s(unit, "user");
    let assistant = s(unit, "assistant");
    let mut ub = tok.pieces(user)?.len().min(available / 2);
    let mut ab = tok.pieces(assistant)?.len().min(available - ub);
    ub = tok.pieces(user)?.len().min(available - ab);
    loop {
        let text = format!(
            "{header}\nUser: {}\nAssistant: {}",
            clip(user, tok, ub)?,
            clip(assistant, tok, ab)?
        );
        if tok.pieces(&text)?.len() <= budget {
            return Ok(text);
        }
        if ub > ab {
            ub -= 1;
        } else if ab > 0 {
            ab -= 1;
        } else {
            return clip(&text, tok, budget);
        }
    }
}
pub fn prepared_units(history: &Value, id: &str, tok: &CompactTokenizer) -> Run<Vec<Value>> {
    let mut units = build_units(history, id)?;
    for u in &mut units {
        u["prepared_text"] = json!(prepare(u, tok, 96)?);
        u["prepared_save_text"] = json!(prepare(u, tok, 62)?);
    }
    Ok(units)
}
pub fn prepared_pair(
    a: &str,
    b: &str,
    tok: &CompactTokenizer,
    maximum: usize,
) -> Run<(String, String)> {
    let (mut ac, mut bc) = (tok.pieces(a)?.len(), tok.pieces(b)?.len());
    while ac + bc > maximum.saturating_sub(4) {
        if ac > bc {
            ac -= 1;
        } else {
            bc -= 1;
        }
    }
    Ok((clip(a, tok, ac)?, clip(b, tok, bc)?))
}
pub fn seed(db: &Connection) -> Run<usize> {
    let after = db
        .query_row(
            "SELECT value FROM store_flags WHERE name='librarian_seed'",
            [],
            |r| r.get::<_, String>(0),
        )
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let mut q=db.prepare("SELECT revision,client,client_session_id,source_path FROM conversation_turns WHERE revision>?1 ORDER BY revision LIMIT 32").map_err(err)?;
    let rows = q
        .query_map([after], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    drop(q);
    let tx = db.unchecked_transaction().map_err(err)?;
    let mut high = after;
    for (rev, c, se, source) in &rows {
        tx.execute(
            "INSERT OR IGNORE INTO librarian_unit_jobs VALUES(?1,?2,?3,1)",
            params![c, se, source],
        )
        .map_err(err)?;
        high = *rev;
    }
    tx.execute(
        "INSERT OR REPLACE INTO store_flags VALUES('librarian_seed',?1)",
        [high.to_string()],
    )
    .map_err(err)?;
    tx.commit().map_err(err)?;
    Ok(rows.len())
}
pub fn backfill<F>(
    db: &Connection,
    tok: &CompactTokenizer,
    digest: &str,
    model: &str,
    paced: bool,
    mut embed: F,
) -> Run<usize>
where
    F: FnMut(&[String]) -> Run<Vec<Vec<f32>>>,
{
    let mut began = Instant::now();
    seed(db)?;
    let job=db.query_row("SELECT client,session_id,source_path,generation FROM librarian_unit_jobs ORDER BY client,session_id,source_path LIMIT 1",[],|r|Ok((r.get::<_,String>(0)?,r.get::<_,String>(1)?,r.get::<_,String>(2)?,r.get::<_,i64>(3)?))).ok();
    let Some((client, session, source, generation)) = job else {
        return Ok(0);
    };
    let mut q=db.prepare("SELECT turn_id,role,content_redacted,content_z,happened_at,cwd FROM conversation_turns WHERE client=?1 AND client_session_id=?2 AND source_path=?3 ORDER BY source_ordinal,revision").map_err(err)?;
    let rows = q
        .query_map(params![client, session, source], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<Vec<u8>>>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Option<String>>(5)?,
            ))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    drop(q);
    let turns:Vec<Value>=rows.iter().map(|r|json!({"role":r.1,"text":crate::meaning::unpack(Some(r.2.clone()),r.3.clone()),"app":client,"project_folder":r.5.as_deref().filter(|s|!s.is_empty()).unwrap_or("unknown")})).collect();
    let date: String = rows
        .first()
        .map_or("", |r| r.4.as_str())
        .chars()
        .take(10)
        .collect();
    let identity = format!(
        "{client}:{session}:{}",
        &hex::encode(Sha256::digest(source.as_bytes()))[..16]
    );
    let units = prepared_units(
        &json!({"sessions":[{"date":date,"turns":turns}]}),
        &identity,
        tok,
    )?;
    let mut ready = Vec::new();
    for u in units {
        let cached=db.query_row("SELECT vector FROM librarian_units WHERE id=?1 AND source_sha256=?2 AND tokenizer_sha256=?3 AND vector_model=?4",params![s(&u,"id"),s(&u,"source_sha256"),digest,model],|r|r.get::<_,Vec<u8>>(0)).ok();
        let blob = if let Some(blob) = cached {
            blob
        } else {
            let vectors = embed(&[s(&u, "prepared_text").into()])?;
            let v = vectors.first().ok_or("UNIT_VECTOR_MISSING")?;
            if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
                return Err("UNIT_VECTOR_INVALID".into());
            }
            v.iter()
                .flat_map(|v| half::f16::from_f32(*v).to_f32().to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let tx = db.unchecked_transaction().map_err(err)?;
        if tx.query_row("SELECT generation FROM librarian_unit_jobs WHERE client=?1 AND session_id=?2 AND source_path=?3",params![client,session,source],|r|r.get::<_,i64>(0)).ok()!=Some(generation){return Ok(0);}
        let refs = u["refs"].as_array().ok_or("UNIT_REFS")?;
        let user = &rows[refs[0][1].as_u64().ok_or("UNIT_REF")? as usize].0;
        let assistant = refs
            .get(1)
            .map(|r| rows[r[1].as_u64().unwrap() as usize].0.as_str());
        tx.execute("INSERT OR REPLACE INTO librarian_units VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",params![s(&u,"id"),client,session,source,user,assistant,u["previous_id"].as_str(),u["next_id"].as_str(),s(&u,"source_sha256"),digest,crate::writes::canonical(&u),s(&u,"prepared_text"),s(&u,"prepared_save_text"),blob,model]).map_err(err)?;
        tx.commit().map_err(err)?;
        ready.push((u, blob));
        if paced {
            std::thread::sleep((began.elapsed() * 2).max(Duration::from_millis(10)));
            began = Instant::now();
        }
    }
    let tx = db.unchecked_transaction().map_err(err)?;
    let current=tx.query_row("SELECT generation FROM librarian_unit_jobs WHERE client=?1 AND session_id=?2 AND source_path=?3",params![client,session,source],|r|r.get::<_,i64>(0)).ok();
    if current != Some(generation) {
        return Ok(0);
    }
    let ids: Vec<Value> = ready.iter().map(|(u, _)| u["id"].clone()).collect();
    tx.execute("DELETE FROM librarian_units WHERE client=?1 AND session_id=?2 AND source_path=?3 AND id NOT IN (SELECT value FROM json_each(?4))",params![client,session,source,serde_json::to_string(&ids).map_err(err)?]).map_err(err)?;
    tx.execute("DELETE FROM librarian_unit_jobs WHERE client=?1 AND session_id=?2 AND source_path=?3 AND generation=?4",params![client,session,source,generation]).map_err(err)?;
    tx.commit().map_err(err)?;
    Ok(ready.len())
}
pub fn prepared_texts(db: &Connection, turns: &[Value]) -> Option<Vec<String>> {
    let mut q=db.prepare("SELECT prepared_text FROM librarian_units u WHERE (user_turn_id=?1 OR assistant_turn_id=?1) AND NOT EXISTS (SELECT 1 FROM librarian_unit_jobs j WHERE j.client=u.client AND j.session_id=u.session_id AND j.source_path=u.source_path) LIMIT 1").ok()?;
    turns
        .iter()
        .map(|t| q.query_row([s(t, "turn_id")], |r| r.get(0)).ok())
        .collect()
}

pub fn start(
    brain: std::sync::Arc<std::sync::Mutex<crate::packet::Brain>>,
    path: std::path::PathBuf,
    folder: std::path::PathBuf,
) {
    std::thread::Builder::new()
        .name("librarian-units".into())
        .spawn(move || {
            lower_priority();
            let Ok(db) = crate::capture_writer::open(&path) else {
                return;
            };
            let mut loaded = None;
            let spec = brain
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .embedder
                .unit_spec();
            let mut encoder = None;
            let shelver = crate::librarian_resident::Resident::new(folder.clone(),1);
            let mut model_digest = None;
            let mut used = std::time::Instant::now();
            let mut failed_prepare = None::<std::time::Instant>;
            loop {
                let file = folder.join("sentencepiece.bpe.model");
                let pending = pending_units(&db);
                if pending && loaded.is_none() && failed_prepare.map_or(true,|at|at.elapsed().as_secs()>=60) {
                    if folder == crate::librarian_assets::folder() && crate::librarian_assets::prepare().is_err() {
                        failed_prepare=Some(std::time::Instant::now());
                        std::thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                    if let Ok(bytes) = std::fs::read(&file) {
                        if let Ok(tok) = CompactTokenizer::load(&file) {
                            loaded = Some((tok, hex::encode(Sha256::digest(bytes))));
                        }
                    }
                }
                if let Some((tok, digest)) = loaded.as_ref().filter(|_| pending) {
                    let model = brain
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .model
                        .clone();
                    let _ = backfill(&db, tok, digest, &model, true, |texts| {
                        if encoder.is_none() {
                            encoder = Some(spec.load()?);
                        }
                        let canonical: Vec<String> = texts
                            .iter()
                            .map(|t| crate::meaning::py_strip(t).chars().take(2000).collect())
                            .collect();
                        encoder.as_mut().ok_or("UNIT_MODEL_MISSING")?.encode(
                            &canonical.iter().map(String::as_str).collect::<Vec<_>>(),
                            false,
                        )
                    });
                    used=std::time::Instant::now();
                }
                if used.elapsed().as_secs_f64() >= crate::librarian_resident::idle_minutes()*60. {
                    loaded=None;
                    encoder=None;
                }
                if crate::librarian_shelving::enabled() {
                    if pending_relations(&db) {
                        if model_digest.is_none() {
                            model_digest = if folder == crate::librarian_assets::folder() {
                                // An existing prepared DB may precede this model's installation.
                                // The first actual comparison prepares and verifies the pinned bytes.
                                Some(crate::librarian_assets::manifest()["files"][0]["sha256"]
                                    .as_str().unwrap().to_string())
                            } else {
                                crate::librarian::FILES.iter().map(|f|folder.join(f))
                                    .find_map(|p|std::fs::read(p).ok()).map(|b|hex::encode(Sha256::digest(b)))
                            };
                        }
                        if let Some(digest)=model_digest.as_ref() {
                            let _=crate::librarian_shelving::shelve(&db,true,digest,true,|a,b|
                                shelver.save_scores(a,b));
                        }
                    }
                }
                std::thread::sleep(Duration::from_secs(2));
            }
        })
        .ok();
}
pub fn pending_relations(db:&Connection) -> bool {
    db.query_row("SELECT 1 FROM librarian_relation_jobs j JOIN librarian_units u ON u.id=j.unit_id WHERE NOT EXISTS(SELECT 1 FROM librarian_unit_jobs b WHERE b.client=u.client AND b.session_id=u.session_id AND b.source_path=u.source_path) LIMIT 1",[],|_|Ok(())).is_ok()
}
pub fn pending_units(db:&Connection) -> bool {
    db.query_row("SELECT EXISTS(SELECT 1 FROM librarian_unit_jobs) OR EXISTS(SELECT 1 FROM conversation_turns WHERE revision>COALESCE((SELECT CAST(value AS INTEGER) FROM store_flags WHERE name='librarian_seed'),0))",[],|r|r.get::<_,bool>(0)).unwrap_or(false)
}
pub fn lower_priority() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
        }
        SetThreadPriority(GetCurrentThread(), -1);
    }
    #[cfg(unix)]
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
}
