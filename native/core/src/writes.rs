//! Local-only writes. Prepare every supported path before opening a writer. Once execution
//! starts, errors are terminal results: the front must never retry an uncertain write.
use crate::{meaning::py_strip, memory, packet::Brain, redact, session, temporal};
use rusqlite::{params, params_from_iter, Connection};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[path = "../../src/brain.rs"]
mod maintenance;

pub enum Answer {
    Unsupported,
    Complete(Value),
    Failed(String),
}
type Run = Result<Value, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn s<'a>(v: &'a Value, k: &str, default: &'a str) -> &'a str {
    v[k].as_str().unwrap_or(default)
}
fn nonnull<'a>(v: &'a Value, k: &str) -> Option<&'a Value> {
    v.get(k).filter(|v| !v.is_null())
}
pub(crate) fn home() -> PathBuf {
    maintenance::home()
}
pub(crate) fn config() -> Value {
    let path = std::env::var_os("TURNBOOK_CONFIG")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("config.json"));
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(json!({}))
}
fn table(db: &Connection, name: &str) -> bool {
    db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name=?1)",
        [name],
        |r| r.get(0),
    )
    .unwrap_or(false)
}
fn columns(db: &Connection, name: &str, wanted: &[&str]) -> bool {
    let Ok(mut q) = db.prepare(&format!("PRAGMA table_info({name})")) else {
        return false;
    };
    let Ok(rows) = q.query_map([], |r| r.get::<_, String>(1)) else {
        return false;
    };
    let have: HashSet<_> = rows.filter_map(Result::ok).collect();
    wanted.iter().all(|s| have.contains(*s))
}
fn strings(v: &Value) -> Option<Vec<String>> {
    let mut out = vec![];
    for item in v.as_array()? {
        let t = py_strip(item.as_str()?);
        if t.is_empty() {
            return None;
        }
        if !out.iter().any(|x| x == t) {
            out.push(t.to_string());
        }
    }
    Some(out)
}
fn exact_json(v: &Value) -> bool {
    match v {
        Value::Number(n) if n.is_f64() => {
            n.as_f64().map_or(false, |v| v.abs() < 9007199254740992.0)
        }
        Value::Array(a) => a.iter().all(exact_json),
        Value::Object(o) => o.values().all(exact_json),
        _ => true,
    }
}
// Python canonical JSON, including its float exponent spellings. Fingerprints cover actual
// timestamps and generated ids; the comparison checker verifies them before mapping clocks.
pub fn canonical(v: &Value) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        Value::Object(a) => {
            let mut keys: Vec<_> = a.keys().collect();
            keys.sort();
            format!(
                "{{{}}}",
                keys.iter()
                    .map(|k| format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap(),
                        canonical(&a[*k])
                    ))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        Value::Number(n) if n.is_f64() => {
            let f = n.as_f64().unwrap();
            if f != 0.0 && (f.abs() < 1e-4 || f.abs() >= 1e16) {
                let raw = format!("{f:e}");
                let (mantissa, power) = raw.split_once('e').unwrap();
                let power: i32 = power.parse().unwrap();
                format!(
                    "{mantissa}e{}{abs:02}",
                    if power < 0 { "-" } else { "+" },
                    abs = power.abs()
                )
            } else {
                serde_json::to_string(v).unwrap()
            }
        }
        _ => serde_json::to_string(v).unwrap(),
    }
}
fn hash(v: &Value) -> String {
    hex::encode(Sha256::digest(canonical(v).as_bytes()))
}
fn forgotten(db: &Connection, id: &str) -> bool {
    db.query_row("SELECT 1 FROM forgotten_ids WHERE id=?1", [id], |_| Ok(()))
        .is_ok()
}
fn invalid(reason: &str) -> Value {
    json!({"status":"INVALID", "reason":reason})
}
fn task_ok(t: &str) -> bool {
    let mut it = t.chars();
    t.len() <= 80
        && it.next().map_or(false, |c| c.is_ascii_alphanumeric())
        && it.all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
}
fn valid_shape(a: &Value, keys: &[&str], required: &[&str], list: &[&str], nums: &[&str]) -> bool {
    let Some(obj) = a.as_object() else {
        return false;
    };
    if obj.keys().any(|k| !keys.contains(&k.as_str()))
        || required.iter().any(|k| !a[*k].is_string())
    {
        return false;
    }
    for (k, v) in obj {
        if v.is_null() && !required.contains(&k.as_str()) {
            continue;
        }
        if list.contains(&k.as_str()) {
            if !v
                .as_array()
                .map_or(false, |a| a.iter().all(Value::is_string))
            {
                return false;
            }
        } else if nums.contains(&k.as_str()) {
            if !v.is_number() {
                return false;
            }
        } else if k == "attributes" {
            if !v.is_object() {
                return false;
            }
        } else if !v.is_string() {
            return false;
        }
    }
    true
}

fn prepare_remember(db: &Connection, a: &Value, now: &str, mask: bool) -> Option<Value> {
    // Python checks tombstones against the raw id before _text strips it. Keep this
    // unusual spelling on that reference path rather than silently change its behavior.
    if nonnull(a, "memory_id")
        .and_then(Value::as_str)
        .map_or(false, |id| py_strip(id) != id)
    {
        return None;
    }
    if !exact_json(&a["attributes"]) {
        return None;
    }
    if db
        .query_row("PRAGMA journal_mode", [], |r| r.get::<_, String>(0))
        .ok()?
        != "wal"
    {
        return None;
    }
    if !valid_shape(
        a,
        &[
            "content",
            "title",
            "memory_type",
            "source_ref",
            "scope",
            "tags",
            "entities",
            "effective_at",
            "source_type",
            "supersedes_memory_id",
            "memory_id",
            "memory_class",
            "modality",
            "retention",
            "importance",
            "confidence",
            "attributes",
            "related_memory_ids",
            "about",
            "attribute",
        ],
        &["content"],
        &["tags", "entities", "related_memory_ids"],
        &["importance", "confidence"],
    ) {
        return None;
    }
    for k in ["memory_type", "source_ref", "scope", "source_type"] {
        if a.get(k).map_or(false, Value::is_null) {
            return None;
        }
    }
    if !columns(
        db,
        "local_brain_memories",
        &["revision", "fingerprint", "supersedes_memory_id"],
    ) || !columns(
        db,
        "local_brain_memory_profiles",
        &["schema_version", "attributes_json", "fingerprint"],
    ) {
        return None;
    }
    let meta: String = db
        .query_row(
            "SELECT value FROM local_brain_meta WHERE key='clock'",
            [],
            |r| r.get(0),
        )
        .ok()?;
    let contract: String = db
        .query_row(
            "SELECT value FROM local_brain_meta WHERE key='contract_version'",
            [],
            |r| r.get(0),
        )
        .ok()?;
    if meta != "SOURCE_LOCAL" || contract != "local-brain-v0.1" {
        return None;
    }
    let content = redact::clean(a["content"].as_str()?, mask)?;
    if content.is_empty() {
        return Some(json!({"skip":true}));
    }
    let title = redact::clean(s(a, "title", ""), mask)?;
    let title = if title.is_empty() {
        content
            .split([
                '\n', '\r', '\x0b', '\x0c', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}',
                '\u{2029}',
            ])
            .next()?
            .chars()
            .take(80)
            .collect()
    } else {
        title
    };
    let mut masked = redact::masked(
        &json!({"tags":a["tags"],"entities":a["entities"],"source_ref":s(a,"source_ref","conversation"),"attributes":a["attributes"],"about":a["about"],"attribute":a["attribute"]}),
        mask,
    )?;
    for k in ["tags", "entities"] {
        masked[k] = Value::Array(
            masked[k]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|v| v.as_str().map_or(false, |s| !py_strip(s).is_empty()))
                .collect(),
        );
    }
    let mut attributes = masked["attributes"].as_object().cloned().map(Value::Object);
    let about = s(&masked, "about", "").to_string();
    let attribute = s(&masked, "attribute", "").to_string();
    if !about.is_empty() && !attribute.is_empty() {
        let attrs = attributes.get_or_insert(json!({}));
        attrs["fact"] = json!(format!(
            "{}|{}",
            memory::normalized(&about),
            memory::normalized(&attribute)
        ));
        if !masked["entities"]
            .as_array()?
            .iter()
            .any(|v| v.as_str() == Some(about.as_str()))
        {
            masked["entities"].as_array_mut()?.push(json!(about));
        }
    }
    let effective = nonnull(a, "effective_at")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| temporal::normalize(s, true))
        .unwrap_or(Some(now.to_string()))?;
    // Invalid values and SDK coercion paths are answered by the Python service.
    if effective.as_str() > now {
        return None;
    }
    let mut id = s(a, "memory_id", "").to_string();
    if id.is_empty() {
        let mut bytes = [0u8; 16];
        getrandom::getrandom(&mut bytes).ok()?;
        bytes[6] = (bytes[6] & 15) | 64;
        bytes[8] = (bytes[8] & 63) | 128;
        id = format!("brain-{}", hex::encode(bytes));
    }
    let scope = py_strip(s(a, "scope", "global"));
    let kind = py_strip(s(a, "memory_type", "fact")).to_uppercase();
    let source_type = py_strip(s(a, "source_type", "mcp-client"));
    let source_ref = py_strip(s(&masked, "source_ref", ""));
    if [scope, kind.as_str(), source_type, source_ref, id.trim()]
        .iter()
        .any(|s| s.is_empty())
    {
        return None;
    }
    let normalized = json!({"memory_id":py_strip(&id),"scope":scope,"memory_type":kind,"title":py_strip(&title),"content":content,"effective_at":effective,"known_at":now,"actor":"assistant","tags":strings(&masked["tags"])? ,"entities":strings(&masked["entities"])? ,"provenance":{"source_type":source_type,"source_ref":source_ref},"supersedes_memory_id":nonnull(a,"supersedes_memory_id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(py_strip)});
    let class = memory::infer_memory_class(&kind);
    let modality = [
        ("conversation", "CONVERSATION"),
        ("codex", "CONVERSATION"),
        ("document", "DOCUMENT"),
        ("code", "CODE"),
        ("git", "CODE"),
        ("file", "FILE"),
        ("web", "WEB"),
        ("browser", "WEB"),
        ("manual", "MANUAL"),
        ("mcp", "MANUAL"),
        ("system", "SYSTEM"),
    ]
    .into_iter()
    .find(|(t, _)| source_type.to_lowercase().contains(t))
    .map_or("OTHER", |(_, v)| v);
    let durable = ["FACT", "PREFERENCE", "DECISION", "STATE", "SUMMARY"].contains(&class);
    let mut profile = json!({"schema_version":"universal-personal-memory-v0.5","memory_class":class,"modality":modality,"retention":if durable {"DURABLE"} else {"EPISODIC"},"importance":if durable {0.7} else {0.5},"confidence":1.0,"attributes":attributes.clone().unwrap_or(json!({})),"related_memory_ids":[]});
    for (k, choices) in [
        (
            "memory_class",
            &[
                "EPISODE",
                "FACT",
                "PREFERENCE",
                "DECISION",
                "TASK",
                "ARTIFACT",
                "RELATION",
                "STATE",
                "SUMMARY",
            ][..],
        ),
        (
            "modality",
            &[
                "CONVERSATION",
                "DOCUMENT",
                "CODE",
                "FILE",
                "WEB",
                "MANUAL",
                "SYSTEM",
                "OTHER",
            ][..],
        ),
        ("retention", &["EPISODIC", "DURABLE", "PINNED"][..]),
    ] {
        if let Some(v) = nonnull(a, k) {
            let v = v.as_str()?.to_uppercase();
            if !choices.contains(&v.as_str()) {
                return None;
            }
            profile[k] = json!(v);
        }
    }
    for k in ["importance", "confidence"] {
        if let Some(v) = nonnull(a, k) {
            let n = v.as_f64()?;
            if !(0.0..=1.0).contains(&n) {
                return None;
            }
            profile[k] = json!(n);
        }
    }
    if let Some(v) = nonnull(a, "related_memory_ids") {
        profile["related_memory_ids"] = json!(strings(v)?);
    }
    let requested = attributes.is_some()
        || [
            "memory_class",
            "modality",
            "retention",
            "importance",
            "confidence",
            "related_memory_ids",
        ]
        .iter()
        .any(|k| nonnull(a, k).is_some());
    Some(
        json!({"memory":normalized,"profile":profile,"requested":requested,"scope":s(a,"scope","global")}),
    )
}

pub(crate) fn remember(db: &Connection, p: &Value, path: &Path) -> Run {
    if p["skip"] == true {
        return Ok(json!({"status":"SKIPPED","reason":"NO_PUBLIC_CONTENT"}));
    }
    db.pragma_update(None, "secure_delete", true).map_err(err)?;
    let (m, profile) = (&p["memory"], &p["profile"]);
    let id = s(m, "memory_id", "");
    let finish = |v: Value| {
        let mut v = v;
        v["scope"] = p["scope"].clone();
        v["store"] = json!(path.to_string_lossy());
        v["indexing"] = json!("background");
        v
    };
    let cited_forgotten = profile["attributes"]["from_turns"]
        .as_array()
        .map_or(false, |a| {
            a.iter().filter_map(Value::as_str).any(|t| forgotten(db, t))
        });
    if forgotten(db, id) || cited_forgotten {
        return Ok(finish(json!({"memory_id":id,"disposition":"FORGOTTEN"})));
    }
    let fingerprint = hash(m);
    let profile_fingerprint = hash(profile);
    let existing = db
        .query_row(
            "SELECT revision,fingerprint FROM local_brain_memories WHERE memory_id=?1",
            [id],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
        )
        .ok();
    if let Some((_, ref old)) = existing {
        if old != &fingerprint {
            return Err("LOCAL_MEMORY_ID_COLLISION".into());
        }
    }
    let mut dangling = false;
    if existing.is_none() {
        if let Some(target) = m["supersedes_memory_id"].as_str() {
            let scope = db
                .query_row(
                    "SELECT scope FROM local_brain_memories WHERE memory_id=?1",
                    [target],
                    |r| r.get::<_, String>(0),
                )
                .ok();
            if scope.is_none() && !forgotten(db, target) {
                return Err("SUPERSEDED_LOCAL_MEMORY_NOT_FOUND".into());
            }
            if scope
                .as_deref()
                .map_or(false, |scope| scope != s(m, "scope", ""))
            {
                return Err("CROSS_SCOPE_MEMORY_SUPERSESSION_FORBIDDEN".into());
            }
            dangling = scope.is_none();
        }
    }
    db.pragma_update(None, "foreign_keys", !dangling)
        .map_err(err)?;
    db.execute_batch("BEGIN").map_err(err)?;
    let run = (|| {
        let revision = if let Some((revision, _)) = existing {
            revision
        } else {
            db.execute("INSERT INTO local_brain_memories(memory_id,scope,memory_type,title,content,effective_at,known_at,actor,tags_json,entities_json,provenance_json,supersedes_memory_id,fingerprint) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",params![id,s(m,"scope",""),s(m,"memory_type",""),s(m,"title",""),s(m,"content",""),s(m,"effective_at",""),s(m,"known_at",""),s(m,"actor","assistant"),canonical(&m["tags"]),canonical(&m["entities"]),canonical(&m["provenance"]),m["supersedes_memory_id"].as_str(),fingerprint]).map_err(err)?;
            db.last_insert_rowid()
        };
        if p["requested"] == true {
            let old = db
                .query_row(
                    "SELECT fingerprint FROM local_brain_memory_profiles WHERE memory_id=?1",
                    [id],
                    |r| r.get::<_, String>(0),
                )
                .ok();
            if old.as_ref().map_or(false, |v| v != &profile_fingerprint) {
                return Err("UNIVERSAL_MEMORY_PROFILE_COLLISION".into());
            }
            if old.is_none() {
                db.execute("INSERT INTO local_brain_memory_profiles(memory_id,schema_version,memory_class,modality,retention,importance,confidence,attributes_json,related_memory_ids_json,fingerprint) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",params![id,s(profile,"schema_version",""),s(profile,"memory_class",""),s(profile,"modality",""),s(profile,"retention",""),profile["importance"].as_f64(),profile["confidence"].as_f64(),canonical(&profile["attributes"]),canonical(&profile["related_memory_ids"]),profile_fingerprint]).map_err(err)?;
            }
        }
        Ok(finish(
            json!({"memory_id":id,"revision":revision,"disposition":if existing.is_some(){"ALREADY_RECORDED"}else{"RECORDED"}}),
        ))
    })();
    db.execute_batch(if run.is_ok() { "COMMIT" } else { "ROLLBACK" })
        .map_err(err)?;
    run
}

fn text(v: &Value, size: usize, mask: bool) -> Result<String, String> {
    let Some(t) = v.as_str().filter(|s| s.chars().count() <= size) else {
        return Err(format!("Expected text of at most {size} characters"));
    };
    redact::clean(t, mask).ok_or_else(|| "unsupported_redaction".into())
}
fn prepare_work(a: &Value, mask: bool) -> Option<Result<Value, String>> {
    if !valid_shape(
        a,
        &[
            "action",
            "workspace",
            "agent",
            "expected_revision",
            "objective",
            "summary",
            "next_action",
            "references",
            "checks",
            "task",
            "assigned_to",
            "depends_on",
            "takeover",
        ],
        &["action", "workspace"],
        &["references", "checks", "depends_on"],
        &["expected_revision"],
    ) {
        return None;
    }
    for k in ["agent", "task"] {
        if a.get(k).map_or(false, Value::is_null) {
            return None;
        }
    }
    if ![
        "assign",
        "claim",
        "checkpoint",
        "pause",
        "complete",
        "clear",
    ]
    .contains(&s(a, "action", ""))
    {
        return None;
    }
    if nonnull(a, "expected_revision").map_or(false, |v| v.as_i64().is_none()) {
        return None;
    }
    // Resolve regex limitations before a WorkState connection creates any table.
    for (k, v) in a.as_object()? {
        if k != "workspace" && k != "task" && k != "depends_on" {
            redact::masked(v, mask)?;
        }
    }
    Some((|| {
        let key = session::workspace_key(s(a, "workspace", " "))
            .ok_or("An absolute workspace path is required")?;
        let task = s(a, "task", "main");
        if !task_ok(task) {
            return Err("task must be 1-80 letters, digits, dots, underscores or hyphens".into());
        }
        let action = s(a, "action", "");
        let takeover = nonnull(a, "takeover")
            .map(|v| text(v, 500, mask))
            .transpose()?;
        if takeover
            .as_ref()
            .map_or(false, |s| action != "claim" || s.is_empty())
        {
            return Err("takeover is the user's request, and only for claim".into());
        }
        let revision = a["expected_revision"]
            .as_i64()
            .filter(|n| *n >= 0)
            .ok_or("Read status first and pass its expected_revision (0 if empty)")?;
        let agent = text(&json!(s(a, "agent", "")), 200, mask)?;
        if agent.is_empty() {
            return Err("An app/session identifier is required".into());
        }
        let mut patch = json!({});
        for (k, size) in [
            ("objective", 1000),
            ("summary", 4000),
            ("next_action", 2000),
        ] {
            if let Some(v) = nonnull(a, k) {
                patch[k] = json!(text(v, size, mask)?);
            }
        }
        if patch.get("objective").map_or(false, |v| v == "") {
            return Err("An objective cannot be empty".into());
        }
        for k in ["references", "checks"] {
            if let Some(v) = nonnull(a, k) {
                let list = v.as_array().unwrap();
                if list.len() > 10 {
                    return Err("Expected at most 10 text entries".into());
                }
                let list = list
                    .iter()
                    .map(|v| text(v, 512, mask))
                    .collect::<Result<Vec<_>, _>>()?;
                patch[k] = json!(list
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>());
            }
        }
        let target = nonnull(a, "assigned_to")
            .map(|v| text(v, 200, mask))
            .transpose()?;
        if let Some(v) = nonnull(a, "depends_on") {
            let list = v.as_array().unwrap();
            if list.len() > 10 {
                return Err("Expected at most 10 task dependencies".into());
            }
            let mut deps = vec![];
            for item in list {
                let item = item.as_str().unwrap();
                if !task_ok(item) {
                    return Err(
                        "task must be 1-80 letters, digits, dots, underscores or hyphens".into(),
                    );
                }
                if !deps.contains(&item) {
                    deps.push(item);
                }
            }
            if deps.contains(&task) {
                return Err("A task cannot depend on itself".into());
            }
            patch["depends_on"] = json!(deps);
        }
        Ok(
            json!({"key":key,"task":task,"action":action,"revision":revision,"agent":agent,"patch":patch,"target":target,"takeover":takeover,"workspace":a["workspace"]}),
        )
    })())
}
fn board_supported(db: &Connection) -> bool {
    if !table(db, "work_items") {
        return true;
    }
    if !columns(
        db,
        "work_items",
        &[
            "workspace",
            "task_id",
            "revision",
            "packet",
            "is_open",
            "updated_at",
        ],
    ) {
        return false;
    }
    let Ok(mut q) = db.prepare("SELECT packet FROM work_items") else {
        return false;
    };
    let Ok(rows) = q.query_map([], |r| r.get::<_, String>(0)) else {
        return false;
    };
    for row in rows {
        let Some(p) = row
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        else {
            return false;
        };
        if [
            "workspace",
            "task",
            "state",
            "owner",
            "updated_at",
            "objective",
            "summary",
            "next_action",
        ]
        .iter()
        .any(|k| !p[*k].is_string())
            || p["revision"].as_i64().map_or(true, |n| n < 1)
        {
            return false;
        }
        if temporal::normalize(s(&p, "updated_at", ""), true).is_none()
            || !["EMPTY", "READY", "ACTIVE", "PAUSED", "COMPLETE"].contains(&s(&p, "state", ""))
        {
            return false;
        }
        for k in ["references", "checks"] {
            if !p[k]
                .as_array()
                .map_or(false, |a| a.iter().all(Value::is_string))
            {
                return false;
            }
        }
        if let Some(deps) = p.get("depends_on") {
            if !deps.as_array().map_or(false, |a| {
                a.iter().all(|v| v.as_str().map_or(false, task_ok))
            }) {
                return false;
            }
        }
        if let Some(revs) = p.get("dependency_revisions") {
            if !revs
                .as_object()
                .map_or(false, |o| o.values().all(|v| v.as_i64().is_some()))
            {
                return false;
            }
        }
        if p.get("assigned_to").map_or(false, |v| !v.is_string()) {
            return false;
        }
    }
    true
}
fn read_work(db: &Connection, key: &str, task: &str) -> Result<Option<Value>, String> {
    use rusqlite::OptionalExtension;
    db.query_row(
        "SELECT packet FROM work_items WHERE workspace=?1 AND task_id=?2",
        params![key, task],
        |r| r.get::<_, String>(0),
    )
    .optional()
    .map_err(err)?
    .map(|s| serde_json::from_str(&s).map_err(err))
    .transpose()
}
fn current_dependency(db: &Connection, key: &str, packet: &Value) -> Result<bool, String> {
    let mut pending = vec![packet.clone()];
    let mut seen = HashSet::new();
    while let Some(item) = pending.pop() {
        if !seen.insert(s(&item, "task", "").to_string()) {
            continue;
        }
        for dep in item["depends_on"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let Some(p) = read_work(db, key, dep)? else {
                return Ok(false);
            };
            if p["state"] != "COMPLETE" || item["dependency_revisions"][dep] != p["revision"] {
                return Ok(false);
            }
            pending.push(p);
        }
    }
    Ok(true)
}
fn quiet(db: &Connection, owner: &str, before: &Value, now: &str) -> Option<i64> {
    let (app, session) = owner.split_once(':')?;
    if !["claude-code", "claude-cowork", "codex"].contains(&app) || session.is_empty() {
        return None;
    }
    let (happened,path)=db.query_row("SELECT happened_at,source_path FROM conversation_turns WHERE client=?1 AND client_session_id=?2 ORDER BY happened_at DESC LIMIT 1",params![app,session],|r|Ok((r.get::<_,String>(0)?,r.get::<_,String>(1)?))).ok()?;
    let mtime = std::fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    let stamp = |v: &str| {
        let (s, us) = temporal::parse(v, true)?;
        Some(s * 1000000 + us)
    };
    let now = stamp(now)? - temporal::offset() * 1000000;
    let updated = stamp(s(before, "updated_at", ""))? - temporal::offset() * 1000000;
    let happened = stamp(&happened)? - temporal::offset() * 1000000;
    Some(now - updated.max(happened).max(mtime.as_micros() as i64))
}
fn work(db: &Connection, p: &Value, now: &str) -> Run {
    db.execute_batch("PRAGMA secure_delete=ON; CREATE TABLE IF NOT EXISTS work_items(workspace TEXT NOT NULL,task_id TEXT NOT NULL,revision INTEGER NOT NULL,packet TEXT NOT NULL,is_open INTEGER NOT NULL DEFAULT 0,updated_at TEXT NOT NULL DEFAULT '',PRIMARY KEY(workspace,task_id)); CREATE INDEX IF NOT EXISTS work_items_queue ON work_items(workspace,is_open DESC,updated_at DESC,task_id);").map_err(err)?;
    if let Some(reason) = p["invalid"].as_str() {
        return Ok(invalid(reason));
    }
    db.execute_batch("BEGIN IMMEDIATE").map_err(err)?;
    let run = (|| {
        let (key, task, action, agent) = (
            s(p, "key", ""),
            s(p, "task", ""),
            s(p, "action", ""),
            s(p, "agent", ""),
        );
        let before = read_work(db, key, task)?.unwrap_or(Value::Null);
        let revision = before["revision"].as_i64().unwrap_or(0);
        let state = s(&before, "state", "");
        let patch = &p["patch"];
        let target = s(p, "target", "");
        let takeover = s(p, "takeover", "");
        let mut reason = "";
        let mut taken = "";
        if p["revision"] != revision {
            reason = "REVISION_CHANGED";
        } else if ["claim", "assign"].contains(&action) {
            if state == "ACTIVE" {
                if takeover.is_empty() || before["owner"] == agent {
                    reason = "OWNER_STILL_ACTIVE";
                } else {
                    match quiet(db, s(&before, "owner", ""), &before, now) {
                        None => reason = "OWNER_ACTIVITY_UNKNOWN",
                        Some(t) if t < 300000000 => reason = "OWNER_RECENTLY_ACTIVE",
                        _ => taken = s(&before, "owner", ""),
                    }
                }
            } else if action == "assign" && ["READY", "PAUSED"].contains(&state) {
                reason = "TASK_ALREADY_ASSIGNED";
            } else if action == "assign" && target.is_empty() {
                reason = "ASSIGNEE_REQUIRED";
            } else if !["PAUSED", "READY"].contains(&state) && s(patch, "objective", "").is_empty()
            {
                reason = "OBJECTIVE_REQUIRED";
            } else if action == "claim" && ["READY", "PAUSED"].contains(&state) {
                let assignee = s(&before, "assigned_to", "any");
                if assignee != "any"
                    && agent != assignee
                    && !agent.starts_with(&format!("{assignee}:"))
                {
                    reason = "ASSIGNED_TO_ANOTHER_AGENT";
                }
            }
        } else if before.is_null() || state == "EMPTY" {
            reason = "NO_WORK";
        } else if action == "clear" {
            if state == "ACTIVE" {
                reason = "OWNER_STILL_ACTIVE";
            }
        } else if state != "ACTIVE" || before["owner"] != agent {
            reason = "NOT_ACTIVE_OWNER";
        }
        if reason.is_empty()
            && action == "pause"
            && s(patch, "next_action", s(&before, "next_action", "")).is_empty()
        {
            reason = "NEXT_ACTION_REQUIRED";
        }
        let continuing = ["ACTIVE", "PAUSED", "READY"].contains(&state);
        if !taken.is_empty() && reason.is_empty() && !s(patch, "objective", "").is_empty() {
            reason = "OBJECTIVE_IS_INHERITED";
        }
        if reason.is_empty() && continuing && patch.get("depends_on").is_some() {
            reason = "DEPENDENCIES_ARE_FIXED";
        }
        let deps = if continuing {
            &before["depends_on"]
        } else {
            &patch["depends_on"]
        };
        if reason.is_empty() && ["assign", "claim"].contains(&action) && !continuing {
            let mut pending = deps.as_array().cloned().unwrap_or_default();
            let mut seen = HashSet::new();
            while let Some(dep) = pending.pop() {
                let dep = dep.as_str().unwrap_or("");
                if dep == task {
                    reason = "DEPENDENCY_CYCLE";
                    break;
                }
                if !seen.insert(dep.to_string()) {
                    continue;
                }
                if let Some(record) = read_work(db, key, dep)? {
                    pending.extend(record["depends_on"].as_array().cloned().unwrap_or_default());
                }
            }
        }
        let mut revisions = json!({});
        let mut inputs = vec![];
        if reason.is_empty() && ["assign", "claim", "complete"].contains(&action) {
            for dep in deps
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                let Some(record) = read_work(db, key, dep)? else {
                    reason = "MISSING_DEPENDENCY";
                    break;
                };
                revisions[dep] = record["revision"].clone();
                let mut input = json!({});
                for k in [
                    "task",
                    "revision",
                    "state",
                    "objective",
                    "summary",
                    "references",
                    "checks",
                ] {
                    input[k] = record[k].clone();
                }
                inputs.push(input);
                if ["claim", "complete"].contains(&action) {
                    if record["state"] != "COMPLETE" {
                        reason = "DEPENDENCIES_NOT_COMPLETE";
                        break;
                    }
                    if !current_dependency(db, key, &record)? {
                        reason = "DEPENDENCY_CHANGED";
                        break;
                    }
                }
            }
            if action == "complete"
                && reason.is_empty()
                && revisions
                    != before
                        .get("dependency_revisions")
                        .cloned()
                        .unwrap_or(json!({}))
            {
                reason = "DEPENDENCY_CHANGED";
            }
        }
        if !reason.is_empty() {
            return Ok(
                json!({"status":"CONFLICT","reason":reason,"revision":revision,"work":before}),
            );
        }
        let fresh = action == "clear"
            || before.is_null()
            || (["claim", "assign"].contains(&action)
                && !["PAUSED", "READY"].contains(&state)
                && taken.is_empty());
        let mut packet = if fresh {
            json!({"objective":"","summary":"","next_action":"","references":[],"checks":[],"depends_on":[],"dependency_revisions":{},"assigned_to":"any"})
        } else {
            before.clone()
        };
        if action != "clear" {
            for (k, v) in patch.as_object().unwrap() {
                packet[k] = v.clone();
            }
        }
        if ["assign", "pause"].contains(&action) {
            packet["assigned_to"] = json!(if target.is_empty() { "any" } else { target });
        }
        if action == "complete" {
            packet["next_action"] = patch.get("next_action").cloned().unwrap_or(json!(""));
            if patch.get("checks").is_none() {
                packet["checks"] = json!(packet["checks"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .filter(|c| !c.starts_with("(recorded before"))
                    .map(|c| format!("(recorded before completion) {c}"))
                    .collect::<Vec<_>>());
            }
        }
        if action == "claim" {
            packet["dependency_revisions"] = revisions;
            packet.as_object_mut().unwrap().shift_remove("taken_over");
            if !taken.is_empty() {
                let utc = temporal::normalize(now, false)
                    .and_then(|_| temporal::parse(now, false))
                    .and_then(|(s, us)| temporal::format(s - temporal::offset(), us))
                    .ok_or("clock")?;
                packet["taken_over"] =
                    json!({"from":taken,"because":takeover,"at":format!("{}+00:00",&utc[..19])});
            }
        }
        let utc = temporal::parse(now, false)
            .and_then(|(s, us)| temporal::format(s - temporal::offset(), us))
            .ok_or("clock")?;
        packet["workspace"] = p["workspace"].clone();
        packet["task"] = json!(task);
        packet["revision"] = json!(revision + 1);
        packet["state"] = json!(match action {
            "assign" => "READY",
            "claim" | "checkpoint" => "ACTIVE",
            "pause" => "PAUSED",
            "complete" => "COMPLETE",
            _ => "EMPTY",
        });
        packet["owner"] = json!(if ["clear", "assign"].contains(&action) {
            ""
        } else {
            agent
        });
        packet["updated_at"] = json!(format!("{utc}+00:00"));
        db.execute("INSERT INTO work_items(workspace,task_id,revision,packet,is_open,updated_at) VALUES(?1,?2,?3,?4,?5,?6) ON CONFLICT(workspace,task_id) DO UPDATE SET revision=excluded.revision,packet=excluded.packet,is_open=excluded.is_open,updated_at=excluded.updated_at",params![key,task,revision+1,py_json(&packet),["ACTIVE","READY","PAUSED"].contains(&s(&packet,"state","")),s(&packet,"updated_at","")]).map_err(err)?;
        let mut result = json!({"status":"OK","revision":revision+1,"work":packet});
        if action == "claim" {
            result["inputs"] = json!(inputs);
        }
        Ok(result)
    })();
    db.execute_batch(if run.is_ok() { "COMMIT" } else { "ROLLBACK" })
        .map_err(err)?;
    run
}
// json.dumps(..., ensure_ascii=False), used in work_items.packet (key order is preserved).
fn py_json(v: &Value) -> String {
    match v {
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), py_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        _ => canonical(v),
    }
}

pub fn call(brain: &mut Brain, name: &str, a: &Value, now: &str) -> Answer {
    if !["brain_remember", "brain_work", "brain_forget"].contains(&name)
    {
        return Answer::Unsupported;
    }
    let Some((path, ..)) = brain.seen.clone() else {
        return Answer::Unsupported;
    };
    let sharing = crate::sharing_service::Sharing::new(&path, &json!({}));
    if sharing.enabled() { let _ = sharing.pull(); brain.refresh(); }
    let mask = config()["mask_secrets"] != false;
    if name == "brain_forget" && valid_shape(a, &["query", "ids"], &[], &["ids"], &[]) {
        let ids = a["ids"].as_array().map_or(false, |a| !a.is_empty());
        if !ids {
            let query = s(a, "query", "");
            if query.is_empty() {
                return Answer::Complete(json!({"status":"QUERY_OR_IDS_REQUIRED","candidates":[]}));
            }
            let Some(found) = crate::recall::call(
                brain,
                "brain_recall",
                &json!({"query":query,"limit":10,"as_of":now}),
                now,
            ) else {
                return Answer::Unsupported;
            };
            let mut candidates = vec![];
            for m in found["matches"].as_array().into_iter().flatten() {
                let Some(text) = preview(s(m, "content", "")) else {
                    return Answer::Unsupported;
                };
                candidates.push(json!({"id":m["memory_id"],"kind":"memory","when":m["effective_at"],"preview":text}));
            }
            for t in found["conversation_turns"].as_array().into_iter().flatten() {
                let Some(text) = preview(s(t, "content", "")) else {
                    return Answer::Unsupported;
                };
                candidates.push(json!({"id":t["turn_id"],"kind":format!("{} turn in {}",s(t,"role",""),s(t,"client","")),"when":t["happened_at"],"preview":text}));
            }
            return Answer::Complete(
                json!({"status":"CANDIDATES","candidates":candidates,"next":"Show these numbered with their masked previews exactly as given, ask which to delete, then call brain_forget with those ids."}),
            );
        }
    }
    let prepared = match name {
        "brain_remember" => prepare_remember(&brain.db, a, now, mask),
        "brain_work" => {
            if !board_supported(&brain.db) {
                return Answer::Unsupported;
            }
            prepare_work(a, mask).map(|p| p.unwrap_or_else(|e| json!({"invalid":e})))
        }
        _ => prepare_forget(&brain.db, a),
    };
    let Some(prepared) = prepared else {
        return Answer::Unsupported;
    };
    let db = match Connection::open_with_flags(
        &path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) {
        Ok(db) => db,
        Err(e) => return Answer::Failed(err(e)),
    };
    if let Err(e) = db.busy_timeout(std::time::Duration::from_secs(30)) {
        return Answer::Failed(err(e));
    }
    let result = match name {
        "brain_remember" => remember(&db, &prepared, &path),
        "brain_work" => work(&db, &prepared, now),
        _ => {
            let ids = prepared["ids"].as_array().unwrap();
            let keys = ids.iter().map(|v|v.as_str().unwrap().to_string()).collect::<Vec<_>>();
            let turns = ids_query(&db, "SELECT turn_id FROM conversation_turns WHERE turn_id IN ($IDS)", &keys);
            let memories = ids_query(&db, "SELECT memory_id FROM local_brain_memories WHERE memory_id IN ($IDS)", &keys);
            turns.and_then(|turns| memories.and_then(|memories| {
                let missing = keys.iter().filter(|k|!turns.contains(k) && !memories.contains(k)).collect::<Vec<_>>();
                let shared = sharing.forget(&json!({"turn_ids":turns,"memory_ids":memories}))?;
                let mut result = json!({"status":"FORGOTTEN"});
                for (key, value) in shared.as_object().unwrap() {
                    result[key] = value.clone();
                }
                result["not_found"] = json!(missing);
                Ok(result)
            }))
        },
    };
    drop(db);
    brain.refresh();
    if let Ok(ref v) = result {
        if name == "brain_remember" && v["disposition"] == "RECORDED" {
            let mut memory = prepared["memory"].clone();
            if prepared["requested"] == true {
                for key in ["memory_class","modality","retention","importance","confidence","attributes","related_memory_ids"] {
                    memory[key] = prepared["profile"][key].clone();
                }
            }
            let _ = sharing.publish("memory", &memory, now);
        }
        if ["brain_remember", "brain_forget"].contains(&name) && v["status"] != "SKIPPED" {
            crate::metadata::changed();
        }
    }
    match result {
        Ok(v) => Answer::Complete(v),
        Err(e) => Answer::Failed(e),
    }
}

fn preview(text: &str) -> Option<String> {
    if text.chars().any(|c| c.is_numeric() && !c.is_ascii_digit()) {
        return None;
    }
    let mut out = vec![];
    let mut hide = false;
    for token in text
        .split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .filter(|s| !s.is_empty())
    {
        let lower = token.to_lowercase();
        let bare = token.trim_matches(|c| ".,!?\"'()[]{}".contains(c));
        let hint = [
            "password",
            "passwd",
            "pw",
            "pin",
            "비밀번호",
            "비번",
            "암호",
            "key",
            "token",
            "secret",
            "api",
        ]
        .iter()
        .any(|w| lower.contains(w));
        if hint && (token.contains(':') || token.contains('=')) {
            let sep = if token.contains(':') { ':' } else { '=' };
            let (head, tail) = token.split_once(sep).unwrap();
            out.push(format!("{head}{sep}****"));
            hide = tail.is_empty();
            continue;
        }
        if hide && ["is", "was", "=", ":", "->", "는", "은", "이", "가"].contains(&lower.as_str())
        {
            out.push(token.to_string());
            continue;
        }
        let alpha = |c| {
            matches!(
                unicode_general_category::get_general_category(c),
                unicode_general_category::GeneralCategory::UppercaseLetter
                    | unicode_general_category::GeneralCategory::LowercaseLetter
                    | unicode_general_category::GeneralCategory::TitlecaseLetter
                    | unicode_general_category::GeneralCategory::ModifierLetter
                    | unicode_general_category::GeneralCategory::OtherLetter
            )
        };
        let mixed = bare.chars().any(|c| c.is_ascii_digit()) && bare.chars().any(alpha);
        let secret = hide || mixed || bare.chars().any(|c| "!@#$%^&*_=+<>|~`\\".contains(c));
        out.push(if secret { "****".into() } else { token.into() });
        hide = hint;
    }
    let out = out.join(" ");
    Some(if out.chars().count() > 90 {
        format!("{}…", out.chars().take(90).collect::<String>())
    } else {
        out
    })
}
fn staging_present() -> bool {
    // Staging scrubbing and old undelivered sharing jobs remain Python's paths. Refuse before
    // deletion, including when sharing was disabled after those files/jobs were created.
    if home().join("outbox.jsonl").exists() {
        return true;
    }
    let jsonl = |p: &Path| {
        std::fs::read_dir(p)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .any(|e| e.path().extension().map_or(false, |x| x == "jsonl"))
    };
    if jsonl(&home().join("opencode")) {
        return true;
    }
    std::fs::read_dir(home().join("hooks"))
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .any(|e| jsonl(&e.path()))
}
fn prepare_forget(db: &Connection, a: &Value) -> Option<Value> {
    if !valid_shape(a, &["query", "ids"], &[], &["ids"], &[]) {
        return None;
    }
    let ids = a["ids"].as_array()?;
    if ids.is_empty() || ids.len() > 900 {
        return None;
    }
    // The Python selection treats either missing source table as no ids found. Old packed
    // schemas need Python's migrations instead of a partial erase.
    for (name, cols) in [
        (
            "conversation_turns",
            &["content_z", "content_redacted", "revision", "turn_id"][..],
        ),
        ("local_brain_memories", &["memory_id"][..]),
    ] {
        if table(db, name) && !columns(db, name, cols) {
            return None;
        }
    }
    Some(a.clone())
}
fn ids_query(db: &Connection, sql: &str, ids: &[String]) -> Result<Vec<String>, String> {
    let marks = vec!["?"; ids.len()].join(",");
    let mut q = db.prepare(&sql.replace("$IDS", &marks)).map_err(err)?;
    let rows = q
        .query_map(params_from_iter(ids), |r| r.get::<_, String>(0))
        .map_err(err)?;
    rows.collect::<Result<Vec<_>, _>>().map_err(err)
}
pub(crate) fn forget(db: &Connection, p: &Value) -> Run {
    let ids: Vec<String> = p["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let (turns, mut memories) =
        if let (Some(turns), Some(memories)) = (p["turn_ids"].as_array(), p["memory_ids"].as_array()) {
            (turns.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
             memories.iter().filter_map(Value::as_str).map(str::to_owned).collect())
        } else if p["capture"] == true {
            (ids.clone(), vec![])
        } else if table(db, "conversation_turns") && table(db, "local_brain_memories") {
            (
                ids_query(
                    db,
                    "SELECT turn_id FROM conversation_turns WHERE turn_id IN ($IDS)",
                    &ids,
                )?,
                ids_query(
                    db,
                    "SELECT memory_id FROM local_brain_memories WHERE memory_id IN ($IDS)",
                    &ids,
                )?,
            )
        } else {
            (vec![], vec![])
        };
    let missing: Vec<_> = ids
        .iter()
        .filter(|id| !turns.contains(id) && !memories.contains(id))
        .cloned()
        .collect();
    if turns.is_empty() && memories.is_empty() {
        return Ok(
            json!({"status":"FORGOTTEN","turns":0,"memories":0,"shared_lines_removed":0,"shared_delete_pending":0,"not_found":missing}),
        );
    }
    db.execute_batch("BEGIN IMMEDIATE; PRAGMA secure_delete=ON;")
        .map_err(err)?;
    let run = (|| {
        for name in ["conversation_turns_fts", "associative_engrams_fts"] {
            if table(db, name) {
                let _ = db.execute(
                    &format!("INSERT INTO {name}({name},rank) VALUES('secure-delete',1)"),
                    [],
                );
            }
        }
        if !turns.is_empty() {
            for (name,query) in [("semantic_ingestion_audit","SELECT memory_id FROM semantic_ingestion_audit WHERE turn_id IN ($IDS) AND memory_id IS NOT NULL"),("local_brain_memory_profiles","SELECT DISTINCT p.memory_id FROM local_brain_memory_profiles p,json_each(p.attributes_json,'$.from_turns') j WHERE j.value IN ($IDS)")]{
                if table(db,name){let additions=ids_query(db,query,&turns)?;let additions:Vec<_>=additions.into_iter().filter(|m|!memories.contains(m)).collect();memories.extend(additions);}
            }
        }
        db.execute_batch("CREATE TABLE IF NOT EXISTS forgotten_ids(id TEXT PRIMARY KEY)")
            .map_err(err)?;
        for id in turns.iter().chain(&memories) {
            db.execute("INSERT OR IGNORE INTO forgotten_ids VALUES(?1)", [id])
                .map_err(err)?;
        }
        if !turns.is_empty() {
            let marks = vec!["?"; turns.len()].join(",");
            let mut q=db.prepare(&format!("SELECT revision,content_redacted,content_z FROM conversation_turns WHERE turn_id IN ({marks})")).map_err(err)?;
            let rows = q
                .query_map(params_from_iter(&turns), |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        crate::meaning::unpack(r.get(1)?, r.get(2)?),
                    ))
                })
                .map_err(err)?;
            for row in rows {
                let (rev, text) = row.map_err(err)?;
                db.execute("INSERT INTO conversation_turns_fts(conversation_turns_fts,rowid,content_redacted) VALUES('delete',?1,?2)",params![rev,text]).map_err(err)?;
            }
            db.execute(
                &format!("DELETE FROM conversation_turns WHERE turn_id IN ({marks})"),
                params_from_iter(&turns),
            )
            .map_err(err)?;
        }
        if !memories.is_empty() {
            for name in ["local_brain_memories", "local_brain_memory_profiles"] {
                if table(db, name) {
                    let marks = vec!["?"; memories.len()].join(",");
                    db.execute(
                        &format!("DELETE FROM {name} WHERE memory_id IN ({marks})"),
                        params_from_iter(&memories),
                    )
                    .map_err(err)?;
                }
            }
        }
        let sources: Vec<_> = turns.iter().chain(&memories).cloned().collect();
        if !sources.is_empty() && table(db, "associative_engrams") {
            let engrams = ids_query(
                db,
                "SELECT engram_id FROM associative_engrams WHERE source_id IN ($IDS)",
                &sources,
            )?;
            if !engrams.is_empty() {
                let marks = vec!["?"; engrams.len()].join(",");
                for (name, col) in [
                    ("associative_engrams_fts", "engram_id"),
                    ("associative_terms", "engram_id"),
                    ("associative_edges", "source_engram_id"),
                    ("associative_edges", "target_engram_id"),
                    ("associative_pending_edges", "source_engram_id"),
                    ("associative_pending_edges", "target_engram_id"),
                    ("associative_engrams", "engram_id"),
                ] {
                    if table(db, name) {
                        db.execute(
                            &format!("DELETE FROM {name} WHERE {col} IN ({marks})"),
                            params_from_iter(&engrams),
                        )
                        .map_err(err)?;
                    }
                }
            }
        }
        if let Some(destination)=p["destination"].as_str() {
            db.execute_batch("CREATE TABLE IF NOT EXISTS forget_jobs(job_id TEXT PRIMARY KEY,destination TEXT NOT NULL,ids_json TEXT NOT NULL,attempts INTEGER NOT NULL DEFAULT 0,last_error TEXT,sent INTEGER NOT NULL DEFAULT 0,next_try REAL NOT NULL DEFAULT 0)").map_err(err)?;
            let mut sorted_turns=turns.clone(); sorted_turns.sort(); sorted_turns.dedup();
            let mut sorted_memories=memories.clone(); sorted_memories.sort(); sorted_memories.dedup();
            let payload=crate::sharing_crypto::ascii_json(&json!({"turn_ids":sorted_turns,"memory_ids":sorted_memories}));
            let job_id=hex::encode(Sha256::digest(format!("{destination}\0{payload}").as_bytes()));
            db.execute("INSERT OR IGNORE INTO forget_jobs(job_id,destination,ids_json) VALUES(?1,?2,?3)",params![job_id,destination,payload]).map_err(err)?;
        }
        let mut result=json!({"status":"FORGOTTEN","turns":turns.len(),"memories":memories.len(),"staging_lines_removed":0,"shared_lines_removed":0,"shared_delete_pending":0,"not_found":missing});
        if p.get("turn_ids").is_some() {result["memory_ids"]=json!(memories);}
        Ok(result)
    })();
    db.execute_batch(if run.is_ok() { "COMMIT" } else { "ROLLBACK" })
        .map_err(err)?;
    if run.is_ok() {
        let _ = db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)");
    }
    run
}
