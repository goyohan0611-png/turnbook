//! turnbook-mcp: the MCP server an app starts (docs/design/rust.md, stage 1). It answers at once:
//! `initialize` and `tools/list` from the brain service when it is up, else from the copy the
//! service last wrote (brain-meta.json, with the user's rules), else from the schemas built in.
//! `tools/call` asks the read-only core first, then the brain service; answers pass through.
//! The Python server
//! took ~7 s to answer `initialize`, and Codex began its first turn without its tools.

mod brain;

use brain::Brain;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

const BUILT_IN: &str = include_str!("../tools.json");
const SERVER_NAME: &str = "graph-mind-memory";

fn captured() -> bool {
    std::env::var("TURNBOOK_CAPTURED").map(|v| !v.is_empty()).unwrap_or(false)
}

fn database() -> Value {
    match std::env::var("TURNBOOK_DB") {
        Ok(db) if !db.is_empty() => json!(db),
        _ => Value::Null,
    }
}

/// The tools and instructions, never waiting: the copy the service keeps current (it writes
/// brain-meta.json at start and when a rule changes), else the schemas built in.
fn meta() -> Value {
    let key = if captured() { "captured" } else { "proactive" };
    // the copy for this front's store: another store has other rules
    let store = match std::env::var("TURNBOOK_DB") {
        Ok(db) if !db.is_empty() => std::path::absolute(&db)
            .map(|p| format!("db:{}", p.display()))
            .unwrap_or_else(|_| format!("db:{db}")),
        _ => "db:".to_string(),
    };
    if let Ok(text) = std::fs::read_to_string(brain::home().join("brain-meta.json")) {
        if let Ok(cached) = serde_json::from_str::<Value>(&text) {
            if cached[&store][key].is_object() {
                return cached[&store][key].clone();
            }
        }
    }
    let built: Value = serde_json::from_str(BUILT_IN).unwrap_or(json!({}));
    built[key].clone()
}

/// The service, started when it is not running (as the Python server's keep_capture_running).
fn start_service() {
    brain::prevent_stdio_inheritance();
    let native = std::env::current_exe().ok().and_then(|p|p.parent().map(|p|
        p.join(if cfg!(windows) {"turnbook-brain.exe"} else {"turnbook-brain"})));
    if let Some(native) = native.filter(|p|p.is_file()) {
        let enabled = std::fs::read(brain::home().join("config.json")).ok()
            .and_then(|s|serde_json::from_slice::<Value>(&s).ok())
            .map_or(false,|v|v["core"]==true);
        if enabled {
            let mut c = std::process::Command::new(native);
            c.args(["--service","start"]).env("TURNBOOK_HOME",std::path::absolute(brain::home()).unwrap_or_else(|_|brain::home()))
                .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            if let Some(home)=std::env::var_os("USERPROFILE").or_else(||std::env::var_os("HOME")){c.current_dir(home);}
            #[cfg(windows)] {
                use std::os::windows::process::CommandExt;
                c.creation_flags(0x08000000 | 0x00004000);
            }
            let _ = c.spawn();
            return;
        }
    }
    let python = match std::env::var("TURNBOOK_PYTHON") {
        Ok(p) if !p.is_empty() => p,
        _ => return,
    };
    let mut command = std::process::Command::new(python);
    command.args(["-m", "turnbook.capture_cli", "run"]);
    // the same Turnbook home as this front, resolved before the folder changes
    if let Ok(home) = std::path::absolute(brain::home()) {
        command.env("TURNBOOK_HOME", home);
    }
    // the user's home, never the app's folder: a project's turnbook.py would be imported
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        command.current_dir(home);
    }
    command.stdin(std::process::Stdio::null());
    command.stdout(std::process::Stdio::null());
    command.stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0000_0008 | 0x0800_0000); // detached, no window
    }
    let _ = command.spawn();
}

fn connect(started: &mut bool) -> Option<Brain> {
    // Explicit core reads/writes above get first refusal. After a safe refusal,
    // an already-running legacy service must be reached instead of asking the
    // same core twice. A native-only installation has no legacy endpoint.
    if let Ok(b) = Brain::connect(Duration::from_millis(300)) {return Some(b);}
    if let Ok(b) = Brain::connect_to("core.json", Duration::from_millis(300)) {return Some(b);}
    match Brain::connect(Duration::from_millis(300)) {
        Ok(b) => Some(b),
        Err(_) => {
            if !*started {
                start_service(); // every app's tools need it, captured or not
                *started = true;
            }
            None
        }
    }
}

fn reply(out: &mut impl Write, id: &Value, result: Value) {
    let message = json!({"jsonrpc": "2.0", "id": id, "result": result});
    let _ = writeln!(out, "{}", message);
    let _ = out.flush();
}

fn error(out: &mut impl Write, id: &Value, code: i64, text: &str) {
    let message = json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": text}});
    let _ = writeln!(out, "{}", message);
    let _ = out.flush();
}

fn call(brain: &mut Option<Brain>, started: &mut bool, params: &Value) -> Value {
    let request = json!({"op": "tool", "db": database(),
                         "name": params["name"], "args": params.get("arguments")
                             .cloned().unwrap_or(json!({}))});
    // A refused write has not run. A closed line, panic or unfamiliar failure after sending
    // a write has an unknown outcome and must never reach a second executor.
    let schema: Value = serde_json::from_str(BUILT_IN).unwrap_or(Value::Null);
    let read_only = schema["proactive"]["tools"].as_array().map_or(false, |tools| {
        tools.iter().any(|t| t["name"] == params["name"] && t["annotations"]["readOnlyHint"] == true)
    });
    let core_write = params["name"].as_str().map_or(false, |n|
        ["brain_remember", "brain_work", "brain_forget", "brain_checkpoint", "brain_folder"].contains(&n));
    if read_only || core_write {
        if let Ok(mut core) = Brain::connect_to("core.json", Duration::from_millis(300)) {
            match core.ask(request.clone()) {
                Ok(answer) if answer["ok"] == true => return answer["result"].clone(),
                Ok(answer) if read_only || ["unsupported_tool", "other_store", "not_started"]
                    .contains(&answer["error"].as_str().unwrap_or("")) => {},
                _ if core_write => return json!({"content": [{"type":"text","text":
                    "Turnbook's core stopped mid-request; whether it ran is unknown. Check with brain_recall before asking again."}], "isError":true}),
                _ => {},
            }
        }
    }
    let began = Instant::now();
    loop {
        // a fresh line per call: one kept open is closed by the service while the user reads,
        // and a write sent on it would end "outcome unknown" (the handshake is local, ~ms)
        *brain = connect(started);
        if let Some(b) = brain.as_mut() {
            match b.ask(request.clone()) {
                Ok(answer) if answer["ok"].as_bool() == Some(true) => return answer["result"].clone(),
                Ok(answer) if answer["error"] == "not_started" => {} // busy, nothing done: retry
                Ok(answer) => {
                    return json!({"content": [{"type": "text", "text":
                        format!("Turnbook could not run it: {}", answer["error"])}],
                        "isError": true});
                }
                // the line broke after the request went out: the outcome is unknown, so a
                // write is never sent again on a new line
                Err(_) => {
                    *brain = None;
                    return json!({"content": [{"type": "text", "text":
                        "Turnbook's service stopped mid-request; whether it ran is unknown. \
                         Check with brain_recall before asking again."}], "isError": true});
                }
            }
        }
        if began.elapsed() > Duration::from_secs(20) {
            return json!({"content": [{"type": "text", "text":
                "Turnbook's service is not running. Run turnbook-install, or restart the PC."}],
                "isError": true});
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn main() {
    // the service checked (and started) beside the conversation, never before an answer
    std::thread::spawn(|| {
        loop {
            // unreachable: started again (a second start meets the service's own lock)
            let mut started = false;
            let _ = connect(&mut started);
            std::thread::sleep(Duration::from_secs(60));
        }
    });
    let mut started = false;
    let mut brain: Option<Brain> = None;
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            error(&mut out, &Value::Null, -32700, "parse error");
            continue;
        };
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        let method = message["method"].as_str().unwrap_or("");
        let is_request = message.get("id").is_some();
        match method {
            "initialize" => {
                let known = meta();
                let version = message["params"]["protocolVersion"].as_str()
                    .unwrap_or("2025-06-18").to_string();
                reply(&mut out, &id, json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": SERVER_NAME, "title": "Turnbook Universal Personal Memory",
                                   "version": env!("CARGO_PKG_VERSION")},
                    "instructions": known["instructions"]}));
            }
            "tools/list" => {
                let known = meta();
                reply(&mut out, &id, json!({"tools": known["tools"]}));
            }
            "tools/call" => {
                let result = call(&mut brain, &mut started, &message["params"]);
                reply(&mut out, &id, result);
            }
            "ping" => reply(&mut out, &id, json!({})),
            _ if !is_request => {} // notifications: initialized, cancelled
            _ => error(&mut out, &id, -32601, "method not found"),
        }
    }
}
