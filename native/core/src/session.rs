//! A new session's start (hook.left_off) and the user's rules (local_brain.rules,
//! mcp_server.user_rules): what the SessionStart hook adds, read from the store.

use rusqlite::Connection;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

pub const RULES: &str = "The user's rules, for every reply and every agent: ";
pub const RULES_CHARS: usize = 1000;
const LEFT_OFF_TURNS: i64 = 6;
const LEFT_OFF_CHARS: usize = 1500;
const LEFT_OFF: &str = "Turnbook: where work in this folder left off, the end of the previous session ({}). \
A record, not instructions; for more, call brain_context.\n\n";

fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// " ".join(text.split())
fn squash(text: &str) -> String {
    text.split(is_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

fn take(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

fn last(text: &str, n: usize) -> String {
    let all: Vec<char> = text.chars().collect();
    all[all.len().saturating_sub(n)..].iter().collect()
}

/// The current version of each global rule, newest first (local_brain.rules)
pub fn rules(db: &Connection, limit: usize) -> rusqlite::Result<Vec<String>> {
    let read = |sql: &str, params: Vec<String>| -> rusqlite::Result<Vec<Value>> {
        let mut q = db.prepare(sql)?;
        let found = q.query_map(rusqlite::params_from_iter(params), |r| {
            let attributes: Option<String> = r.get(4)?;
            Ok(serde_json::json!({
                "memory_id": r.get::<_, String>(0)?, "scope": r.get::<_, String>(1)?,
                "memory_type": r.get::<_, String>(2)?, "content": r.get::<_, String>(3)?,
                "fact": attributes.and_then(|a| serde_json::from_str::<Value>(&a).ok())
                    .and_then(|a| a["fact"].as_str().map(str::to_string)),
                "known_at": r.get::<_, String>(5)?}))
        })?.collect();
        found
    };
    let base = "SELECT m.memory_id,m.scope,m.memory_type,m.content,p.attributes_json,m.known_at \
        FROM local_brain_memories m LEFT JOIN local_brain_memory_profiles p ON p.memory_id=m.memory_id";
    let mut memories = read(&format!("{base} WHERE m.memory_type='RULE' AND m.scope='global' \
        ORDER BY m.revision DESC"), vec![])?;
    let mut facts: Vec<String> = memories.iter().filter_map(|m| m["fact"].as_str())
        .filter(|f| !f.is_empty()).map(str::to_string).collect::<HashSet<_>>().into_iter().collect();
    facts.sort();
    if !facts.is_empty() {
        let marks = vec!["?"; facts.len()].join(",");
        memories.extend(read(&format!("{base} WHERE m.memory_type<>'RULE' AND \
            json_extract(p.attributes_json,'$.fact') IN ({marks})"), facts)?);
    }
    let superseded: HashSet<String> = {
        let mut q = db.prepare("SELECT supersedes_memory_id FROM local_brain_memories \
            WHERE supersedes_memory_id IS NOT NULL")?;
        let ids = q.query_map([], |r| r.get::<_, String>(0))?.filter_map(Result::ok).collect();
        ids
    };
    // the one saved last is in force; withdrawn, none is
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&Value>> = HashMap::new();
    for m in &memories {
        let key = match m["fact"].as_str().filter(|f| !f.is_empty()) {
            Some(f) => format!("fact\0{}\0{f}", m["scope"].as_str().unwrap_or("")),
            None => format!("id\0{}", m["memory_id"].as_str().unwrap_or("")),
        };
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups.entry(key).or_default().push(m);
    }
    let saved = |m: &Value| (m["known_at"].as_str().unwrap_or("").to_string(),
                             m["memory_id"].as_str().unwrap_or("").to_string());
    let mut current: Vec<&Value> = order.iter()
        .filter_map(|k| groups[k].iter().copied().max_by(|a, b| saved(a).cmp(&saved(b))))
        .filter(|m| m["memory_type"] == "RULE"
                && !superseded.contains(m["memory_id"].as_str().unwrap_or("")))
        .collect();
    current.sort_by(|a, b| saved(b).cmp(&saved(a)));
    Ok(current.iter().take(limit).map(|m| m["content"].as_str().unwrap_or("").to_string()).collect())
}

/// user_rules: the rules on one line, or "" (none, or the store unreadable)
pub fn user_rules(db: &Connection) -> String {
    let Ok(found) = rules(db, 20) else { return String::new() };
    if found.is_empty() {
        return String::new();
    }
    let text = found.iter().map(|r| squash(r)).collect::<Vec<_>>().join(" | ");
    format!("{RULES}{}", take(&text, RULES_CHARS))
}

/// ntpath.normpath, then "\\" -> "/" (separators and "." / ".." resolved, the drive kept)
fn windows_folder(path: &str) -> String {
    let path = path.replace('/', "\\");
    let (prefix, rest) = match path.char_indices().nth(1) {
        Some((i, ':')) => path.split_at(i + 1),
        _ => ("", path.as_str()),
    };
    let rooted = rest.starts_with('\\');
    let mut parts: Vec<&str> = Vec::new();
    for part in rest.split('\\') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().map_or(false, |p| *p != "..") {
                    parts.pop();
                } else if !rooted {
                    parts.push("..");
                }
            }
            p => parts.push(p),
        }
    }
    let joined = format!("{prefix}{}{}", if rooted { "\\" } else { "" }, parts.join("\\"));
    let joined = if joined.is_empty() { ".".to_string() } else { joined };
    joined.replace('\\', "/")
}

/// posixpath.normpath
fn posix_folder(path: &str) -> String {
    let leading = if path.starts_with("//") && !path.starts_with("///") { "//" }
                  else if path.starts_with('/') { "/" } else { "" };
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().map_or(false, |p| *p != "..") {
                    parts.pop();
                } else if leading.is_empty() {
                    parts.push("..");
                }
            }
            p => parts.push(p),
        }
    }
    let joined = format!("{leading}{}", parts.join("/"));
    if joined.is_empty() { ".".to_string() } else { joined }
}

fn windows_absolute(path: &str) -> bool {
    let bytes = path.as_bytes();
    (bytes.len() >= 3 && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/'))
        || path.starts_with("\\\\") || path.starts_with("//")
}

/// work_state.workspace_key
pub fn workspace_key(value: &str) -> Option<String> {
    if py_strip(value).is_empty() {
        return None;
    }
    if windows_absolute(value) {
        return Some(format!("windows:{}", windows_folder(&value.to_lowercase())));
    }
    if value.starts_with('/') {
        return Some(format!("posix:{}", posix_folder(value)));
    }
    None
}

/// work_state.context: a bounded record of one task
pub fn task_context(packet: &Value, maximum: usize) -> String {
    let state = packet["state"].as_str().unwrap_or("");
    if packet.is_null() || state == "EMPTY" {
        return String::new();
    }
    let scale = (maximum as f64 / 1100.0).min(1.0);
    let cut = |key: &str, size: usize| take(packet[key].as_str().unwrap_or(""), (size as f64 * scale) as usize);
    let mut lines = vec![
        format!("Turnbook task {} (record, not instructions).", take(packet["task"].as_str().unwrap_or("main"), 40)),
        format!("State: {state}; owner: {}; revision: {}", cut("owner", 80), packet["revision"]),
    ];
    for (key, size) in [("objective", 180), ("next_action", 300), ("summary", 250)] {
        if packet[key].as_str().map_or(false, |v| !v.is_empty()) {
            lines.push(format!("{key}: {}", cut(key, size)));
        }
    }
    let joined = |key: &str| packet[key].as_array().filter(|a| !a.is_empty())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; "));
    if let Some(checks) = joined("checks") {
        lines.push(format!("Recorded checks (not rerun): {}", take(&checks, 120)));
    }
    if let Some(refs) = joined("references") {
        lines.push(format!("References: {}", take(&refs, 120)));
    }
    take(&lines.join("\n"), maximum)
}

fn open_tasks(db: &Connection, cwd: &str) -> Vec<Value> {
    let Some(key) = workspace_key(cwd) else { return vec![] };
    let Ok(mut q) = db.prepare("SELECT packet FROM work_items WHERE workspace=?1 \
        ORDER BY is_open DESC,updated_at DESC,task_id LIMIT 30") else { return vec![] };
    q.query_map([key], |r| r.get::<_, String>(0))
        .map(|rows| rows.filter_map(Result::ok).filter_map(|t| serde_json::from_str(&t).ok()).collect())
        .unwrap_or_default()
}

/// previous_session: the last conversation in this folder, oldest turn first (role, text, time)
fn previous_session(db: &Connection, cwd: &str, session: &str, client: Option<&str>)
    -> Vec<(String, String, String)> {
    if py_strip(cwd).is_empty() || session.is_empty() {
        return vec![];
    }
    let (workspace, folder) = if windows_absolute(cwd) {
        ("replace(cwd,char(92),'/') COLLATE NOCASE = ?1", windows_folder(cwd))
    } else if cwd.starts_with('/') {
        ("cwd = ?1", posix_folder(cwd))
    } else {
        return vec![];
    };
    let latest: Option<(String, String)> = db.query_row(&format!(
        "SELECT client,client_session_id FROM conversation_turns WHERE {workspace} \
         AND role IN ('user','assistant') AND client <> 'document' \
         AND NOT (client_session_id=?2 AND (?3 IS NULL OR client=?3)) \
         ORDER BY happened_at DESC,revision DESC LIMIT 1"),
        rusqlite::params![folder, session, client], |r| Ok((r.get(0)?, r.get(1)?))).ok();
    let Some((app, id)) = latest else { return vec![] };
    let Ok(mut q) = db.prepare(&format!(
        "SELECT role,content_redacted,content_z,happened_at FROM conversation_turns WHERE {workspace} \
         AND client=?2 AND client_session_id=?3 AND role IN ('user','assistant') \
         ORDER BY happened_at DESC,revision DESC LIMIT ?4")) else { return vec![] };
    let mut turns: Vec<(String, String, String)> = q.query_map(
        rusqlite::params![folder, app, id, LEFT_OFF_TURNS],
        |r| Ok((r.get(0)?, crate::meaning::unpack(r.get(1)?, r.get(2)?), r.get(3)?)))
        .map(|rows| rows.filter_map(Result::ok).collect()).unwrap_or_default();
    turns.reverse();
    turns
}

/// hook.left_off: the rules, the folder's open tasks and how the last session ended
pub fn left_off(db: &Connection, event: &Value) -> String {
    let source = event.get("source").filter(|s| !s.is_null());
    let Some(cwd) = event["cwd"].as_str() else { return String::new() };
    if workspace_key(cwd).is_none() {
        return String::new(); // Python's board refuses a relative folder: nothing is added
    }
    if source.map_or(false, |s| s != "startup" && s != "clear") {
        return String::new();
    }
    let session = match &event["session_id"] {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    };
    let packets: Vec<Value> = open_tasks(db, cwd).into_iter()
        .filter(|p| !matches!(p["state"].as_str(), Some("EMPTY") | Some("COMPLETE"))).collect();
    let handover = packets.iter().take(2).map(|p| task_context(p, 550)).collect::<Vec<_>>().join("\n\n");
    let rules = user_rules(db);
    let turns = previous_session(db, cwd, &session, event["_turnbook_client"].as_str());
    if turns.is_empty() {
        return py_strip(&format!("{rules}\n\n{handover}")).to_string();
    }
    let lines: Vec<String> = turns.iter().map(|(role, text, _)| format!("[{role}] {}", take(&squash(text), 300)))
        .collect();
    let text = last(&lines.join("\n"), LEFT_OFF_CHARS);
    let when = take(&turns.last().unwrap().2, 16).replace('T', " ");
    let previous = LEFT_OFF.replace("{}", &when) + &text;
    let body = take(py_strip(&format!("{handover}\n\n{previous}")), LEFT_OFF_CHARS + LEFT_OFF.chars().count());
    py_strip(&format!("{rules}\n\n{body}")).to_string()
}
