//! turnbook-hook (native): what src/turnbook/hook.py does per message, without starting Python.
//!
//!   turnbook-hook <agent> <event> [plugin]      stdin: the agent's hook JSON
//!
//! For agents with no transcript Turnbook reads (Gemini CLI) it appends what was said, in Claude
//! Code's record shape, to ~/.turnbook/hooks/<agent>/<session>.jsonl, `<private>` left out first
//! and the same reply never twice; a brain_forget call leaves its marker. That write never
//! depends on the brain service. The memory for the message (and a new session's "where it
//! left off") comes from the brain service within DEADLINE; no service, nothing added. Any
//! failure is silent: memory must never stand in the way of a message.

mod brain;
mod private;

use brain::Brain;
use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEADLINE: Duration = Duration::from_secs(3);

/// agents whose own transcripts the capture service reads: the hook only adds memory
fn inject_only(agent: &str) -> Option<&'static str> {
    match agent {
        "claude-code" | "codex" => Some("UserPromptSubmit"),
        "copilot-cli" => Some("userPromptTransformed"),
        _ => None,
    }
}

/// agent, event -> (who said it, the field that holds the text)
fn recorded(agent: &str, event: &str) -> Option<(&'static str, &'static str)> {
    match (agent, event) {
        ("gemini-cli", "BeforeAgent") => Some(("user", "prompt")),
        ("gemini-cli", "AfterAgent") => Some(("assistant", "prompt_response")),
        _ => None,
    }
}

fn now() -> String {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let (secs, micros) = (since.as_secs() as i64, since.subsec_micros());
    let (days, rest) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // days to a civil date (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{micros:06}Z",
            rest / 3600, rest % 3600 / 60, rest % 60)
}

fn uuid() -> String {
    let mut b = [0u8; 16];
    let _ = getrandom::getrandom(&mut b);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex::encode(b);
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

fn append(path: &Path, line: &Value) -> std::io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600); // what was typed, before masking: this user only
    }
    let mut file = options.open(path)?;
    let mut text = serde_json::to_string(line).unwrap_or_default();
    text.push('\n');
    file.write_all(text.as_bytes())
}

/// The file's last record (read from its end only: a session's file grows).
fn last_record(path: &Path, window: u64) -> Value {
    let Ok(mut file) = std::fs::File::open(path) else { return Value::Null };
    let size = file.seek(SeekFrom::End(0)).unwrap_or(0);
    let _ = file.seek(SeekFrom::Start(size.saturating_sub(window)));
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    let text = String::from_utf8_lossy(&bytes);
    text.lines().last().and_then(|l| serde_json::from_str(l).ok()).unwrap_or(Value::Null)
}

/// Append what the event says to the agent's transcript; the text, or None.
fn record(agent: &str, event_name: &str, event: &Value) -> Option<String> {
    let session = event["session_id"].as_str().unwrap_or("default").to_string();
    let name: String = session.chars().filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let folder = brain::home().join("hooks").join(agent);
    let path = folder.join(format!("{}.jsonl", if name.is_empty() { "default" } else { &name }));
    if event_name == "AfterTool" {
        // brain_forget was called: the conversation about deleting is not kept (privacy.md)
        let tool = event["tool_name"].as_str().unwrap_or("");
        if tool.ends_with("brain_forget") {
            let _ = std::fs::create_dir_all(&folder);
            let _ = append(&path, &json!({"type": "assistant", "uuid": uuid(),
                "sessionId": session, "cwd": event["cwd"], "timestamp": now(),
                "message": {"content": [{"type": "tool_use", "name": tool}]}}));
        }
        return None;
    }
    let (role, field) = recorded(agent, event_name)?;
    let raw = event[field].as_str()?;
    let text = private::strip_private(raw).trim().to_string();
    if text.is_empty() {
        return None;
    }
    std::fs::create_dir_all(&folder).ok()?;
    if role == "assistant" && path.exists() {
        // AfterAgent can fire again for the same reply: stored once
        let last = last_record(&path, text.len() as u64 * 2 + 4096);
        if last["type"] == role && last["message"]["content"] == text.as_str() {
            return Some(text);
        }
    }
    append(&path, &json!({"type": role, "uuid": uuid(), "sessionId": session,
        "cwd": event["cwd"], "timestamp": now(), "message": {"content": text}})).ok()?;
    Some(text)
}

/// Whether ~/.claude/settings.json holds turnbook-install's hook for this event: the plugin's
/// copy then stays silent (one packet per message, not two).
fn installer_hook(event_name: &str) -> bool {
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME"))
        .map(PathBuf::from).unwrap_or_default();
    let Ok(text) = std::fs::read_to_string(home.join(".claude").join("settings.json")) else {
        return false;
    };
    let Ok(settings) = serde_json::from_str::<Value>(&text) else { return false };
    let Some(entries) = settings["hooks"][event_name].as_array() else { return false };
    // the installer's command, Python's or this binary's, quoted or not; never a plugin's copy
    let ours = |command: &str| {
        ["turnbook.hook", "graph_mind.hook", "turnbook-hook"].iter().any(|n| command.contains(n))
            && command.contains(&format!("claude-code {event_name}"))
            && !command.trim_end().ends_with(" plugin")
    };
    entries.iter().filter(|e| e.get("matcher").map_or(true, |m| m.as_str() == Some("")))
        .filter_map(|e| e["hooks"].as_array())
        .flatten()
        .filter(|c| c["type"].as_str().unwrap_or("command") == "command")
        .filter_map(|c| c["command"].as_str())
        .any(ours)
}

/// The answer for one request within what is left of DEADLINE: the Rust core's when it runs
/// ("core": true) and serves this store, else the capture service's.
fn ask(request: Value, began: Instant) -> Option<String> {
    let left = DEADLINE.checked_sub(began.elapsed())?;
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("hook-memory".into()).spawn(move || {
        let _ = send.send(ask_service(request, began));
    }).ok()?;
    // Bound the whole exchange, including authentication and Windows socket
    // timeout granularity. The optional worker cannot hold up this hook process.
    receive.recv_timeout(left).ok().flatten()
}

fn ask_service(request: Value, began: Instant) -> Option<String> {
    for file in ["core.json", "brain.json"] {
        let Some(left) = DEADLINE.checked_sub(began.elapsed()) else { return None };
        let Ok(mut brain) = Brain::connect_to(file, Duration::from_millis(300).min(left)) else {
            continue; // not running (or a stale file): the next one
        };
        brain.wait_at_most(DEADLINE.checked_sub(began.elapsed())?);
        let Ok(answer) = brain.ask(request.clone()) else { continue };
        if began.elapsed() > DEADLINE {
            return None;
        }
        if answer["ok"].as_bool() != Some(true) {
            continue; // another store, or an op it does not have: the capture service
        }
        return answer["text"].as_str().map(str::to_string).filter(|t| !t.is_empty());
    }
    None
}

fn reply(agent: &str, event_name: &str, text: Option<&str>, event: &Value, began: Instant)
    -> Value {
    let wanted = (agent == "gemini-cli" && event_name == "BeforeAgent")
        || inject_only(agent) == Some(event_name);
    let Some(text) = text.filter(|t| !t.is_empty() && wanted) else { return json!({}) };
    let message: String = text.chars().take(4000).collect();
    let db = std::env::var("TURNBOOK_DB").ok().filter(|d| !d.is_empty());
    let Some(memory) = ask(json!({"op": "context", "message": message, "db": db}), began) else {
        return json!({});
    };
    if agent == "copilot-cli" {
        // its only way in: the text the model receives, extended
        let base = event["transformedPrompt"].as_str().unwrap_or(text);
        return json!({"modifiedTransformedPrompt": format!("{base}\n\n{memory}")});
    }
    json!({"hookSpecificOutput": {"hookEventName": event_name, "additionalContext": memory}})
}

fn main() {
    let began = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (agent, event_name) = match (args.first(), args.get(1)) {
        (Some(a), Some(e)) => (a.clone(), e.clone()),
        _ => {
            print!("{{}}");
            return;
        }
    };
    if args.get(2).map(String::as_str) == Some("plugin") && installer_hook(&event_name) {
        print!("{{}}"); // turnbook-install's hook adds the memory already
        return;
    }
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let event: Value = serde_json::from_str(if input.trim().is_empty() { "{}" } else { &input })
        .unwrap_or(json!({}));
    if agent == "opencode" && event_name == "recall" {
        // OpenCode's plugin: stdin is the message, stdout the text for its system prompt, the
        // user's rules first (OpenCode drops a server's instructions), kept if the search is late
        let db = std::env::var("TURNBOOK_DB").ok().filter(|d| !d.is_empty());
        let rules = ask(json!({"op": "rules", "db": db}), began).unwrap_or_default();
        let message: String = input.chars().take(4000).collect();
        let memory = ask(json!({"op": "context", "message": message, "db": db}), began)
            .unwrap_or_default();
        let text = [rules, memory].into_iter().filter(|t| !t.is_empty())
            .collect::<Vec<_>>().join("

");
        let _ = std::io::stdout().write_all(text.as_bytes());
        return;
    }
    let answer = if event_name == "SessionStart" {
        let mut start = event.clone();
        start["_turnbook_client"] = json!(agent);
        let db = std::env::var("TURNBOOK_DB").ok().filter(|d| !d.is_empty());
        match ask(json!({"op": "session", "event": start, "db": db}), began) {
            Some(context) => json!({"hookSpecificOutput": {"hookEventName": event_name,
                                                            "additionalContext": context}}),
            None => json!({}),
        }
    } else {
        let text = if inject_only(&agent).is_some() {
            event["prompt"].as_str().map(str::to_string)
        } else {
            record(&agent, &event_name, &event)
        };
        reply(&agent, &event_name, text.as_deref(), &event, began)
    };
    let mut out = std::io::stdout();
    let _ = out.write_all(serde_json::to_string(&answer).unwrap_or("{}".into()).as_bytes());
    let _ = out.flush();
}
