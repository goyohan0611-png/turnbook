//! Side-effect-free transcript reading and preparation for the native capture loop
//! and the optional Python one-pass adapter. Writers commit events before cursors.
use crate::{meaning::py_strip, redact};
use fancy_regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;

// A large/growing transcript can use the Python reader without a partial native
// commit, and the response always fits the authenticated endpoint's 4 MiB frame.
const MAX_PLAN: usize = 2 << 20;

fn regex(pattern: &str) -> Result<Regex, fancy_regex::Error> { Regex::new(&crate::python_regex::pattern(pattern)) }
fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64() != Some(0.0),
    }
}
fn scalar(v: &Value) -> Option<String> {
    if let Some(value)=crate::json_compat::scalar(v){return Some(value.into());}
    Some(match v {
        Value::String(s) if !s.contains(crate::json_compat::SURROGATE) => s.clone(),
        Value::Number(_) => crate::writes::canonical(v),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        _ => return None,
    })
}
fn either<'a>(a: &'a Value, b: &'a Value) -> &'a Value {
    if truth(a) {
        a
    } else {
        b
    }
}
fn strip_blocks(text: &str) -> Option<String> {
    let re = regex(r"(?s)<(system-reminder|task-notification|local-command-caveat|local-command-stdout|command-name|command-message|command-args)\b[^>]*>.*?</\1>").ok()?;
    let mut out = String::new();
    let mut start = 0;
    for m in re.find_iter(text) {
        let m = m.ok()?;
        out.push_str(&text[start..m.start()]);
        start = m.end();
    }
    out.push_str(&text[start..]);
    Some(out)
}
fn blocks(content: &Value, types: &[&str]) -> Option<String> {
    let mut texts = vec![];
    for b in content.as_array()? {
        if types.contains(&b["type"].as_str().unwrap_or("")) {
            // Claude's get(text, "") accepts missing text, but a non-string makes
            // join raise. Refuse the plan so Python retains that exact behavior.
            texts.push(match b.get("text") {
                None => "",
                Some(v) => v.as_str()?,
            });
        }
    }
    Some(texts.join("\n"))
}
fn claude_message(item: &Value) -> Option<Option<(String, String)>> {
    if truth(&item["isSidechain"]) || truth(&item["isMeta"]) || truth(&item["isCompactSummary"]) {
        return Some(None);
    }
    if item["type"] == "attachment" && item["attachment"]["type"] == "queued_command" {
        let a = &item["attachment"];
        if a["humanTurn"] == false || a["commandMode"] != "prompt" {
            return Some(None);
        }
        let text = if a["prompt"].is_array() {
            blocks(&a["prompt"], &["text"])?
        } else if let Some(s) = a["prompt"].as_str() {
            s.to_string()
        } else {
            return Some(None);
        };
        return Some(Some(("user".into(), strip_blocks(&text)?)));
    }
    let role = item["type"].as_str().unwrap_or("");
    if !["user", "assistant"].contains(&role) {
        return Some(None);
    }
    let content = &item["message"]["content"];
    let text = if let Some(s) = content.as_str() {
        s.to_string()
    } else if content.is_array() {
        blocks(content, &["text"])?
    } else {
        return Some(None);
    };
    Some(Some((role.to_string(), strip_blocks(&text)?)))
}
fn message(item: &Value, claude: bool) -> Option<Option<(String, String)>> {
    if claude {
        return claude_message(item);
    }
    let p = &item["payload"];
    let role = p["role"].as_str().unwrap_or("");
    if item["type"] != "response_item"
        || p["type"] != "message"
        || !["user", "assistant"].contains(&role)
    {
        return Some(None);
    }
    let text = if let Some(s) = p["content"].as_str() {
        s.to_string()
    } else if let Some(a) = p["content"].as_array() {
        a.iter()
            .filter(|b| {
                ["input_text", "output_text", "text"].contains(&b["type"].as_str().unwrap_or(""))
            })
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        String::new()
    };
    Some(Some((role.into(), text)))
}
fn forget_call(item: &Value, claude: bool) -> bool {
    if claude {
        return item["type"] == "assistant"
            && !truth(&item["isSidechain"])
            && item["message"]["content"].as_array().map_or(false, |a| {
                a.iter().any(|b| {
                    b["type"] == "tool_use"
                        && b["name"].as_str().unwrap_or("").ends_with("brain_forget")
                })
            });
    }
    let p = &item["payload"];
    if ["function_call", "custom_tool_call"].contains(&p["type"].as_str().unwrap_or("")) {
        return p["name"].as_str().unwrap_or("").ends_with("brain_forget");
    }
    p["item"]["type"] == "McpToolCall" && p["item"]["tool"] == "brain_forget"
}
fn ran(command: &str) -> String {
    // Python splitlines also recognises CR, VT, FF and the Unicode line separators.
    let first = py_strip(command)
        .split([
            '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}',
            '\u{2029}',
        ])
        .next()
        .unwrap_or("");
    if first.is_empty() {
        String::new()
    } else {
        format!(
            "ran: {}",
            py_strip(first).chars().take(200).collect::<String>()
        )
    }
}
fn codex_actions(text: &str) -> Option<Vec<String>> {
    // Rust's word boundaries include combining marks; Python's do not. Refuse
    // unsupported Unicode before extracting actions, even if a mismatch would
    // otherwise hide the entire action (and never reach the masking preflight).
    redact::redact(text, false, true)?;
    let mut done = vec![];
    let given: Option<Value> = crate::json_compat::parse(text).ok();
    if let Some(g) = given.as_ref().filter(|v| v.is_object()) {
        let command = either(&g["cmd"], &g["command"]);
        if let Some(s) = command.as_str() {
            done.push(ran(s));
        } else if let Some(a) = command.as_array() {
            if a.iter().all(Value::is_string) {
                let start = if a
                    .get(1)
                    .and_then(Value::as_str)
                    .map_or(false, |s| ["-c", "-lc", "-Command", "/c"].contains(&s))
                {
                    2
                } else {
                    0
                };
                done.push(ran(&a[start..]
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" ")));
            }
        }
    } else {
        let re = regex(r#"\bcmd\s*:\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"#).ok()?;
        for c in re.captures_iter(text) {
            let c = c.ok()?;
            let s = c.get(1)?.as_str();
            if s.starts_with('"') {
                if let Ok(s) = serde_json::from_str::<String>(s) {
                    done.push(ran(&s));
                }
            } else {
                done.push(ran(&s[1..s.len() - 1]));
            }
        }
    }
    let re = regex(r#"(?m)\*\*\* (?:Add|Update|Delete) File: (.+?)(?=\\n|\n|"|$)"#).ok()?;
    for c in re.captures_iter(text) {
        done.push(format!("edited {}", py_strip(c.ok()?.get(1)?.as_str())));
    }
    done.retain(|s| !s.is_empty());
    Some(done)
}
fn actions(item: &Value, claude: bool) -> Option<Vec<String>> {
    let mut done = vec![];
    if claude {
        if item["type"] != "assistant" || truth(&item["isSidechain"]) {
            return Some(done);
        }
        if let Some(a) = item["message"]["content"].as_array() {
            for b in a {
                if b["type"] != "tool_use" {
                    continue;
                }
                let given = &b["input"];
                let name = b["name"].as_str().unwrap_or("");
                if ["Bash", "PowerShell"].contains(&name) {
                    if let Some(s) = given["command"].as_str() {
                        let why = py_strip(given["description"].as_str().unwrap_or(""));
                        done.push(format!(
                            "{}{}",
                            ran(s),
                            if why.is_empty() {
                                String::new()
                            } else {
                                format!("  ({why})")
                            }
                        ));
                    }
                } else if ["Edit", "Write", "MultiEdit", "NotebookEdit"].contains(&name) {
                    if let Some(target) =
                        either(&given["file_path"], &given["notebook_path"]).as_str()
                    {
                        done.push(format!("edited {target}"));
                    }
                }
            }
        }
    } else {
        let p = &item["payload"];
        if item["type"] == "response_item"
            && ["function_call", "custom_tool_call"].contains(&p["type"].as_str().unwrap_or(""))
        {
            let v = either(&p["input"], &p["arguments"]);
            done = codex_actions(&if truth(v) { scalar(v)? } else { String::new() })?;
        }
    }
    done.retain(|s| !s.is_empty());
    Some(done)
}
fn did(pending: &[String]) -> String {
    let mut unique = vec![];
    for p in pending {
        if !unique.contains(&p) {
            unique.push(p);
        }
    }
    format!(
        "Did:\n{}{}",
        unique
            .iter()
            .take(40)
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        if unique.len() > 40 {
            format!("\n(+{} more)", unique.len() - 40)
        } else {
            String::new()
        }
    )
}
fn copilot_message(item: &Value) -> Option<(String, String)> {
    let role = match item["type"].as_str()? {
        "user.message" => "user",
        "assistant.message" => "assistant",
        _ => return None,
    };
    Some((role.into(), item["data"]["content"].as_str()?.to_string()))
}
fn other_forget(item: &Value, reader: &str) -> Option<bool> {
    if reader == "copilot-cli" {
        if item["type"] != "assistant.message" {
            return Some(false);
        }
        if !truth(&item["data"]["toolRequests"]) {
            return Some(false);
        }
        let a = item["data"]["toolRequests"].as_array()?;
        for call in a {
            if truth(call) && !call.is_object() {
                return None;
            }
            if call["name"]
                .as_str()
                .unwrap_or("")
                .ends_with("brain_forget")
            {
                return Some(true);
            }
        }
        return Some(false);
    }
    if item["role"] != "assistant" {
        return Some(false);
    }
    let content = &item["message"]["content"];
    if !truth(content) {
        return Some(false);
    }
    for block in content.as_array()? {
        if !block.is_object() || block["type"] != "tool_use" {
            continue;
        }
        if truth(&block["input"]) && !block["input"].is_object() {
            return None;
        }
        if block["name"]
            .as_str()
            .unwrap_or("")
            .ends_with("brain_forget")
            || block["input"]["toolName"]
                .as_str()
                .unwrap_or("")
                .ends_with("brain_forget")
        {
            return Some(true);
        }
    }
    Some(false)
}

/// cursor_time without OS clock APIs or chrono. Unrecognised forms defer to Python.
pub fn cursor_time(text: &str) -> Option<Option<String>> {
    let re = regex(r"<timestamp>\s*\w+, (\w{3} \d{1,2}, \d{4}, \d{1,2}:\d{2} [AP]M) \(UTC([+-]\d{1,2})?(?::(\d{2}))?\)\s*</timestamp>").ok()?;
    let Some(c) = re.captures(text).ok()? else {
        return Some(None);
    };
    let date = regex(r"^(\w{3}) (\d{1,2}), (\d{4}), (\d{1,2}):(\d{2}) ([AP]M)$").ok()?;
    let d = date.captures(c.get(1)?.as_str()).ok()??;
    let months = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let month = match months
        .iter()
        .position(|m| *m == d.get(1).unwrap().as_str().to_lowercase())
    {
        Some(i) => i + 1,
        None => return Some(None),
    };
    let num = |i| crate::python_regex::integer(d.get(i)?.as_str());
    let (day, year, hour, minute) = (num(2)?, num(3)?, num(4)?, num(5)?);
    if !(1..=12).contains(&hour) || minute > 59 {
        return Some(None);
    }
    let hour = hour % 12 + if d.get(6)?.as_str() == "PM" { 12 } else { 0 };
    let at = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:00");
    if crate::temporal::normalize(&at, false).is_none() {
        return Some(None);
    }
    let hours: i64 = c.get(2).map_or(Some(0), |v| crate::python_regex::integer(v.as_str()))?;
    let minutes: i64 = c.get(3).map_or(Some(0), |v| crate::python_regex::integer(v.as_str()))?;
    let offset = hours * 60 + minutes * if hours >= 0 { 1 } else { -1 };
    if offset.abs() >= 24 * 60 {
        return None;
    }
    Some(Some(format!(
        "{at}{}{:02}:{:02}",
        if offset < 0 { "-" } else { "+" },
        offset.abs() / 60,
        offset.abs() % 60
    )))
}
fn cursor_message(
    item: &mut Value,
    said_at: &mut Option<String>,
    seen: &mut bool,
) -> Option<Option<(String, String)>> {
    let role = item["role"].as_str().unwrap_or("").to_string();
    let content = &item["message"]["content"];
    if !["user", "assistant"].contains(&role.as_str()) || !content.is_array() {
        return Some(None);
    }
    let mut text = blocks(content, &["text"])?;
    // Guard regex differences even in the discarded timestamp/query wrappers.
    redact::redact(&text, false, true)?;
    if role == "user" {
        if let Some(at) = cursor_time(&text)? {
            *said_at = Some(at);
        }
        *seen = true;
        let query = regex(r"(?s)<user_query>\s*(.*?)\s*</user_query>").ok()?;
        if let Some(c) = query.captures(&text).ok()? {
            text = c.get(1)?.as_str().to_string();
        } else {
            let re = regex(r"<timestamp>.*?</timestamp>").ok()?;
            let mut out = String::new();
            let mut start = 0;
            for m in re.find_iter(&text) {
                let m = m.ok()?;
                out.push_str(&text[start..m.start()]);
                start = m.end();
            }
            out.push_str(&text[start..]);
            text = out;
        }
    }
    if let Some(at) = said_at {
        item["timestamp"] = json!(at);
    }
    Some(Some((role, text)))
}

fn meta(path: &Path, reader_kind: &str) -> Option<(String, Value)> {
    let claude = reader_kind == "claude-code";
    let mut session = path.file_stem()?.to_str()?.to_string();
    if reader_kind == "cursor" {
        return Some((session, Value::Null));
    }
    if reader_kind == "copilot-cli" {
        session = path.parent()?.file_name()?.to_str()?.to_string();
    }
    let mut cwd = Value::Null;
    let mut reader = BufReader::new(File::open(path).ok()?);
    let mut line = vec![];
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line).ok()? == 0 {
            break;
        }
        // Python's metadata reader replaces invalid UTF-8, unlike the strict body reader.
        let Ok(item) = crate::json_compat::parse(&String::from_utf8_lossy(&line)) else {
            break;
        };
        if !item.is_object() {
            return None;
        }
        if claude {
            if truth(&item["cwd"]) {
                if truth(&item["sessionId"]) {
                    session = scalar(&item["sessionId"])?;
                }
                cwd = item["cwd"].clone();
                break;
            }
        } else if reader_kind == "copilot-cli" {
            let data = &item["data"];
            if truth(data) && !data.is_object() {
                return None;
            }
            let context = &data["context"];
            if truth(context) && !context.is_object() {
                return None;
            }
            cwd = context["cwd"].clone();
            break;
        } else {
            let p = &item["payload"];
            if truth(p) && !p.is_object() {
                return None;
            }
            let sid = either(&p["session_id"], &p["id"]);
            if truth(sid) {
                session = scalar(sid)?;
            }
            cwd = p["cwd"].clone();
            break;
        }
    }
    if cwd.as_str().map_or(false,|s|s.contains(crate::json_compat::SURROGATE)){return None;}
    Some((session, cwd))
}

struct Plan<'a> {
    client: &'a str,
    session: String,
    cwd: Value,
    path: &'a str,
    now: &'a str,
    claude: bool,
    copilot: bool,
    mask: bool,
    quiet: bool,
    events: Vec<Value>,
    redactions: i64,
    unknown: serde_json::Map<String, Value>,
    error: Option<Value>,
}
impl Plan<'_> {
    fn keep(&mut self, role: &str, raw: &str, item: &Value, line_start: u64) -> Option<()> {
        if self.error.is_some(){return Some(());}
        if self.quiet {
            if role == "assistant" {
                return Some(());
            }
            self.quiet = false;
            self.events.push(json!({"kind": "resume"}));
        }
        if let Some(error)=crate::json_compat::encoding_error(raw){self.error=Some(error);return Some(());}
        let (cleaned, count) = redact::redact(raw, self.mask, false)?;
        if cleaned.is_empty() {
            return Some(());
        }
        self.redactions += count;
        if role == "user" {
            let re = regex(r"^\s*<([a-z][a-z0-9_-]{2,40})>").ok()?;
            if let Some(c) = re.captures(&cleaned).ok()? {
                let k = c.get(1)?.as_str();
                let n = self.unknown.get(k).and_then(Value::as_u64).unwrap_or(0);
                self.unknown.insert(k.into(), json!(n + 1));
            }
        }
        let ordinal = match item.get("ordinal").filter(|v| !v.is_null()) {
            None => line_start as i64,
            Some(Value::String(s)) => crate::python_regex::integer(s)?,
            Some(Value::Bool(b)) => i64::from(*b),
            Some(v) => v.as_i64()?,
        };
        let identity = if self.copilot && truth(&item["id"]) {
            scalar(&item["id"])?
        } else if self.claude && truth(&item["uuid"]) {
            scalar(&item["uuid"])?
        } else {
            ordinal.to_string()
        };
        let hash = hex::encode(Sha256::digest(raw.as_bytes()));
        let binding = format!("{}\0{identity}\0{hash}", self.session);
        let id = format!(
            "{}-turn-{}",
            self.client,
            hex::encode(Sha256::digest(binding.as_bytes()))
        );
        self.events.push(json!({"kind": "turn", "turn": {
            "turn_id": id, "client": self.client, "client_session_id": self.session,
            "cwd": self.cwd, "happened_at": if truth(&item["timestamp"]) { item["timestamp"].clone() } else { json!(self.now) },
            "known_at": self.now, "role": role, "content_redacted": cleaned,
            "raw_sha256": hash, "redaction_count": count, "source_path": self.path,
            "source_ordinal": ordinal
        }}));
        Some(())
    }
}

/// The legacy preparation packet, now produced locally for the scheduled writer.
pub fn prepare(request: &Value) -> Option<Value> {
    let mut result=read(request)?;
    if result["missing"]==true{return Some(result);}
    if result.get("session").is_none(){
        let reader=request["reader"].as_str().or_else(||request["client"].as_str())?;
        let(session,cwd)=meta(Path::new(request["path"].as_str()?),reader)?;
        result["quiet"]=json!(request["quiet"][&session].as_bool().unwrap_or(false));
        result["session"]=json!(session);result["cwd"]=json!(cwd);
        result["said_at"]=Value::Null;
    }
    result["said_seen"]=json!(true);
    for event in result["events"].as_array_mut()? {
        if event["kind"]=="turn"{event["turn"]["scope"]=json!("global");}
    }
    Some(result)
}

/// One file, from its previous complete-line cursor. None means no effects.
pub fn read(request: &Value) -> Option<Value> {
    let client = request["client"].as_str()?;
    if request["internal"] != true && ![
        "codex",
        "claude-code",
        "claude-cowork",
        "opencode",
        "copilot-cli",
        "cursor",
        "gemini-cli",
    ]
    .contains(&client)
    {
        return None;
    }
    let reader_kind = request["reader"].as_str().unwrap_or(client);
    if !["codex", "claude-code", "copilot-cli", "cursor"].contains(&reader_kind) {
        return None;
    }
    let claude = reader_kind == "claude-code";
    let source = request["path"].as_str()?;
    let path = Path::new(source);
    let info = match path.metadata() {
        Ok(info) => info,
        Err(_) => return Some(json!({"missing": true})),
    };
    let old = request["offset"].as_u64()?;
    let start = if info.len() < old { 0 } else { old };
    if info.len() == start {
        return Some(
            json!({"offset": start, "scanned_rows": 0, "events": [], "redactions": 0, "unknown_blocks": {}}),
        );
    }
    if request["internal"] != true && info.len().saturating_sub(start) > MAX_PLAN as u64 {
        return None;
    }
    let (session, cwd) = meta(path, reader_kind)?;
    let quiet = request["quiet"][&session].as_bool().unwrap_or(false);
    let mut plan = Plan {
        client,
        session,
        cwd,
        path: source,
        now: request["now"].as_str()?,
        claude,
        copilot: reader_kind == "copilot-cli",
        mask: request["mask"].as_bool()?,
        quiet,
        events: vec![],
        redactions: 0,
        unknown: serde_json::Map::new(),
        error: None,
    };
    let mut reader = BufReader::new(File::open(path).ok()?);
    reader.seek(SeekFrom::Start(start)).ok()?;
    let (mut committed, mut position, mut scanned) = (start, start, 0);
    let mut pending = vec![];
    let mut pending_at: Option<(Value, u64)> = None;
    let mut line = vec![];
    let mut said_at = request["said_at"].as_str().map(str::to_string);
    let mut said_seen = false;
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line).ok()?;
        if n == 0 || !line.ends_with(b"\n") {
            break;
        }
        let line_start = position;
        position += n as u64;
        if request["internal"] != true && position - start > MAX_PLAN as u64 {
            return None;
        }
        committed = position;
        scanned += 1;
        let Ok(text) = std::str::from_utf8(&line) else {
            continue;
        };
        let mut item = match crate::json_compat::parse(text) {
            Ok(item) => item,
            Err(_) if text.contains("\\u") || text.contains("NaN") || text.contains("Infinity") => {
                return None
            }
            Err(_) => continue,
        };
        if !item.is_object() {
            continue;
        }
        for key in ["payload", "message", "data"] {
            if truth(&item[key]) && !item[key].is_object() {
                return None;
            }
        }
        let forget = if ["cursor", "copilot-cli"].contains(&reader_kind) {
            other_forget(&item, reader_kind)?
        } else {
            forget_call(&item, claude)
        };
        if forget {
            plan.quiet = true;
            plan.events.push(json!({"kind": "forget", "at": if truth(&item["timestamp"]) { item["timestamp"].clone() } else { json!(plan.now) }}));
            continue;
        }
        let acts = actions(&item, claude)?;
        let message = match reader_kind {
            "cursor" => cursor_message(&mut item, &mut said_at, &mut said_seen)?,
            "copilot-cli" => copilot_message(&item),
            _ => message(&item, claude)?,
        };
        let message = message.and_then(|(role, mut text)| {
            if role == "user" {
                if let Some(i) = text.find("Turnbook memory: what the user said or saved before") {
                    text = text[..i]
                        .trim_end_matches(|c: char| {
                            c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
                        })
                        .to_string();
                }
            }
            if py_strip(&text).is_empty() {
                None
            } else {
                Some((role, crate::json_compat::replace_surrogates(&text)))
            }
        });
        if let Some((role, raw)) = message {
            if !pending.is_empty() {
                let (item, at) = pending_at.as_ref()?;
                plan.keep("assistant", &did(&pending), item, *at)?;
                pending.clear();
            }
            plan.keep(&role, &raw, &item, line_start)?;
            if plan.error.is_some(){break;}
        }
        if !acts.is_empty() {
            if pending.is_empty() {
                pending_at = Some((item, line_start));
            }
            pending.extend(acts);
        }
    }
    if !pending.is_empty() {
        let (item, at) = pending_at.as_ref()?;
        let modified = info
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs_f64();
        if request["epoch_now"].as_f64()? - modified < request["settle"].as_f64()? {
            committed = *at;
        } else {
            plan.keep("assistant", &did(&pending), item, *at)?;
        }
    }
    if request["internal"] != true && plan.error.is_some(){return None;}
    let mut answer = json!({"offset": committed, "scanned_rows": scanned, "events": plan.events,
        "session": plan.session, "cwd": plan.cwd, "quiet": plan.quiet,
        "said_at": said_at, "said_seen": said_seen,
        "redactions": plan.redactions, "unknown_blocks": plan.unknown});
    if let Some(error)=plan.error{answer["error"]=error;}
    if request["internal"] != true && answer.to_string().len() > MAX_PLAN {
        return None;
    }
    Some(answer)
}

/// Migration cleanup is calculated separately from new-turn scanning: a baseline
/// may already be at EOF, and older ids were not always bound to the record uuid.
pub fn cleanup(request:&Value)->Option<Value>{
    let source=request["path"].as_str()?;let path=Path::new(source);
    let kind=request["reader"].as_str()?;let client=request["client"].as_str()?;
    let claude=kind=="claude-code";let mut hashes=vec![];let mut ids=vec![];
    let mut reader=BufReader::new(File::open(path).ok()?);let mut line=vec![];let mut position=0u64;
    loop{
        line.clear();let n=reader.read_until(b'\n',&mut line).ok()?;if n==0{break;}
        let start=position;position+=n as u64;
        let Ok(text)=std::str::from_utf8(&line)else{continue};
        if !(if claude{text.contains("\"isCompactSummary\"")}else{text.contains("\"response_item\"")}){continue;}
        let mut item=match crate::json_compat::parse(text){Ok(v)=>v,Err(_)if text.contains("\\u")||text.contains("NaN")||text.contains("Infinity")=>return None,Err(_)=>continue};if !item.is_object(){continue;}
        if claude{
            if item["isCompactSummary"]!=true{continue;}
            for k in ["isCompactSummary","isMeta","isSidechain"]{item.as_object_mut()?.remove(k);}
        }
        let Some((role,mut raw))=message(&item,claude)? else{continue};
        if !claude&&role!="user"{continue;}
        if role=="user"{if let Some(i)=raw.find("Turnbook memory: what the user said or saved before"){raw=raw[..i].trim_end().into();}}
        if py_strip(&raw).is_empty(){continue;}
        raw=crate::json_compat::replace_surrogates(&raw);
        if !claude&&!redact::redact(&raw,request["mask"]!=false,false)?.0.is_empty(){continue;}
        let hash=hex::encode(Sha256::digest(raw.as_bytes()));
        if !hashes.contains(&hash){hashes.push(hash.clone());}
        if claude{
            let(session,_)=meta(path,kind)?;
            let ordinal=match item.get("ordinal").filter(|v|!v.is_null()){
                None=>start.to_string(),Some(Value::String(s))=>crate::python_regex::integer(s)?.to_string(),Some(Value::Bool(b))=>i64::from(*b).to_string(),Some(v)=>v.as_i64()?.to_string(),
            };
            let identity=if truth(&item["uuid"]){scalar(&item["uuid"])?}else{ordinal};
            ids.push(format!("{client}-turn-{}",hex::encode(Sha256::digest(format!("{session}\0{identity}\0{hash}").as_bytes()))));
        }
    }
    hashes.sort();ids.sort();ids.dedup();
    Some(json!({"hashes":hashes,"ids":ids}))
}
