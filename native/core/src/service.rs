//! Native service lifetime. The supervisor owns service.lock and the worker's stdin;
//! a supervisor crash closes the pipe, so a replacement cannot leave an orphan core.
use crate::capture_cache::Lock;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
#[path = "../../src/brain.rs"]
mod transport;
pub use transport::prevent_stdio_inheritance;
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String { e.to_string() }
fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|s| s == name).and_then(|i| args.get(i+1)).cloned()
}
pub fn config() -> Run<Value> {
    config_at(&transport::home().join("automatic-capture.json"))
}
fn config_at(path: &Path) -> Run<Value> {
    let mut c: Value = serde_json::from_slice(&std::fs::read(path).map_err(err)?).map_err(err)?;
    if c["service_version"] != "automatic-capture-v0.2" { return Err("AUTOMATIC_CAPTURE_CONFIG_VERSION_MISMATCH".into()); }
    if !c["code_workspaces"].is_array() { return Err("AUTOMATIC_CAPTURE_WORKSPACES_REQUIRED".into()); }
    if !c["db_path"].is_string() { c["db_path"] = json!(transport::home().join("development.sqlite")); }
    Ok(c)
}
fn state(args: &[String]) -> PathBuf {
    arg(args,"--state-dir").map(PathBuf::from).unwrap_or_else(||transport::home().join("automatic-capture"))
}
fn command(args: &[String]) -> Run<Command> {
    prevent_stdio_inheritance();
    let mut c = Command::new(std::env::current_exe().map_err(err)?);
    c.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)] {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000 | 0x00004000);
    }
    Ok(c)
}
fn connect() -> Run<transport::Brain> {
    transport::Brain::connect_to("core.json",Duration::from_millis(300))
}
pub fn cli(args: &[String]) -> Option<Run<Value>> {
    let action = arg(args,"--service")?;
    Some((|| {
        match action.as_str() {
            "run" => supervise(args),
            "start" => {
                let state = state(args);
                let _start = Lock::acquire(&state.join("start.lock"),true)?.ok_or("START_LOCK")?;
                if Lock::acquire(&state.join("service.lock"),false)?.is_none() {
                    return Ok(json!({"status":"ALREADY_RUNNING"}));
                }
                let mut child_args = args.to_vec();
                let i = child_args.iter().position(|s|s=="--service").unwrap();
                child_args[i+1] = "run".into();
                let child = command(&child_args)?.spawn().map_err(err)?;
                Ok(json!({"status":"STARTED","pid":child.id()}))
            },
            "status" => Ok(match connect() {
                Ok(mut b) => b.ask(json!({"op":"capture_status"}))?,
                Err(_) => json!({"status":"NOT_STARTED"})
            }),
            "stop" | "restart" => {
                let mut b = connect()?;
                b.ask(json!({"op":format!("service_{action}")}))
            },
            _ => Err("SERVICE_COMMAND_REQUIRED: start/run/status/stop/restart".into())
        }
    })())
}
fn owned_remove(path: &Path, pid: u32) {
    if std::fs::read_to_string(path).ok().map_or(false,|s|s.trim()==pid.to_string()) {
        let _ = std::fs::remove_file(path);
    }
}
fn remove_endpoint(pid: u32) {
    let endpoint=transport::home().join("core.json");
    let info=std::fs::read(&endpoint).ok().and_then(|v|serde_json::from_slice::<Value>(&v).ok());
    if info.map_or(false,|v|v["pid"]==pid){let _=std::fs::remove_file(endpoint);}
}
fn supervise(args: &[String]) -> Run<Value> {
    let state = state(args);
    let Some(_lock) = Lock::acquire(&state.join("service.lock"),false)? else {
        return Ok(json!({"status":"ALREADY_RUNNING"}));
    };
    let pid = std::process::id();
    let pid_path = state.join("service.pid");
    std::fs::write(&pid_path,format!("{pid}\n")).map_err(err)?;
    let result = (|| {
        let mut startup_failures=0u32;
        loop {
            let mut config = arg(args,"--capture-config").map(PathBuf::from)
                .map_or_else(config,|p|config_at(&p))?;
            if crate::bootstrap::migrating(){config["migration"]=json!({"model":crate::bootstrap::GEMMA});}
            let mut worker = vec![];
            let mut i = 0;
            while i < args.len() {
                if ["--service","--state-dir","--capture-config"].contains(&args[i].as_str()) { i += 2; }
                else { worker.push(args[i].clone()); i += 1; }
            }
            if arg(&worker,"--db").is_none() { worker.extend(["--db".into(),config["db_path"].as_str().unwrap().into()]); }
            let log = std::fs::OpenOptions::new().create(true).append(true).open(state.join("native-service.log")).map_err(err)?;
            let mut child = command(&worker)?.env("TURNBOOK_SUPERVISOR_PID",pid.to_string())
                .stdin(Stdio::piped()).stderr(Stdio::from(log)).spawn().map_err(err)?;
            let child_pid = child.id();
            let began = Instant::now();
            let start = loop {
                if child.try_wait().map_err(err)?.is_some() { break Err("NATIVE_WORKER_START_FAILED".into()); }
                if let Ok(mut b) = connect() {
                    // Only accept this worker, never a stale endpoint from another process.
                    let info: Value = std::fs::read(transport::home().join("core.json")).ok()
                        .and_then(|v|serde_json::from_slice(&v).ok()).unwrap_or(Value::Null);
                    if info["pid"] == child_pid {
                        break b.ask(json!({"op":"capture_start","db":config["db_path"],"config":config,
                            "state_dir":state,"launcher_pid":pid}));
                    }
                }
                if began.elapsed() > Duration::from_secs(120) { break Err("NATIVE_WORKER_START_TIMEOUT".into()); }
                std::thread::sleep(Duration::from_millis(50));
            };
            if let Err(e) = start.and_then(|v|if v["ok"]==true {Ok(v)}else{Err(v["error"].to_string())}) {
                // A published worker can receive stop/restart before capture_start
                // finishes. Keep supervising that transition, just like a crash
                // after startup, and retain a requested stop's exit status.
                let until=Instant::now()+Duration::from_secs(1);
                let exit=loop {
                    if let Some(exit)=child.try_wait().map_err(err)?{break exit;}
                    if Instant::now()>=until {
                        let _=child.kill();break child.wait().map_err(err)?;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                };
                remove_endpoint(child_pid);
                if exit.code()==Some(76){return Ok(json!({"status":"STOPPED"}));}
                if let Ok(mut log)=std::fs::OpenOptions::new().append(true).open(state.join("native-service.log")){
                    let _=writeln!(log,"worker startup failed; retrying: {e}");
                }
                startup_failures=(startup_failures+1).min(5);
                std::thread::sleep(Duration::from_millis(500u64<<(startup_failures-1)));
                continue;
            }
            startup_failures=0;
            loop {
                if let Some(exit) = child.try_wait().map_err(err)? {
                    if exit.code() == Some(76) {
                        remove_endpoint(child_pid);
                        return Ok(json!({"status":"STOPPED"}));
                    }
                    break;
                }
                if let Ok(mut b) = connect() {
                    if let Ok(v) = b.ask(json!({"op":"capture_status"})) {
                        if v["capture"]["finished"] == true {
                            let _ = child.kill(); let _ = child.wait();
                            break;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    })();
    owned_remove(&pid_path,pid);
    result
}
