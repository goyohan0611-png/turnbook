//! The line to the brain service (src/turnbook/brain_service.py): find it through brain.json,
//! prove we know its token and make it prove the same (HMAC over each side's nonce, a tag per
//! direction: the token itself never crosses), then one JSON object per line each way.

use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use sha2::Sha256;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::time::Duration;

pub const MAX_LINE: usize = 4 * 1024 * 1024;

/// A detached descendant must not keep its caller's MCP/installer pipes open.
/// Rust replaces the child's standard handles, but Windows also inherits other
/// inheritable handles, including the parent's original standard pipe handles.
#[allow(dead_code)]
pub fn prevent_stdio_inheritance() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
            fn SetHandleInformation(handle: *mut std::ffi::c_void, mask: u32, flags: u32) -> i32;
        }
        for which in [-10i32, -11, -12] {
            let handle = GetStdHandle(which as u32);
            if !handle.is_null() && handle as usize != usize::MAX {
                let _ = SetHandleInformation(handle, 1, 0);
            }
        }
    }
}

/// ~/.turnbook, or TURNBOOK_HOME; an install from before the rename still in ~/.graph-mind.
pub fn home() -> PathBuf {
    if let Ok(configured) = std::env::var("TURNBOOK_HOME") {
        if !configured.is_empty() {
            return PathBuf::from(configured);
        }
    }
    let base = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    let (new, old) = (base.join(".turnbook"), base.join(".graph-mind"));
    if old.is_dir() && !new.exists() {
        old
    } else {
        new
    }
}

fn proof(token: &[u8], tag: &str, nonce: &str) -> String {
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(token).expect("any key length");
    mac.update(tag.as_bytes());
    mac.update(nonce.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

fn nonce() -> String {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes).expect("os randomness");
    hex::encode(bytes)
}

pub struct Brain {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    counter: u64,
}

impl Brain {
    /// Connected and both sides proven, or why not.
    #[allow(dead_code)] // the hook uses connect_to
    pub fn connect(wait: Duration) -> Result<Brain, String> {
        Brain::connect_to("brain.json", wait)
    }

    /// Another endpoint with the same handshake: core.json, the Rust core (native/core)
    pub fn connect_to(file: &str, wait: Duration) -> Result<Brain, String> {
        let info: Value = std::fs::read_to_string(home().join(file))
            .map_err(|e| format!("no brain.json: {e}"))
            .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))?;
        let port = info["port"].as_u64().ok_or("no port")?;
        let token = hex::decode(info["token"].as_str().ok_or("no token")?)
            .map_err(|e| e.to_string())?;
        let address = format!("127.0.0.1:{port}").parse().map_err(|_| "bad port")?;
        let stream = TcpStream::connect_timeout(&address, wait).map_err(|e| e.to_string())?;
        stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
        let reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
        let mut brain = Brain { stream, reader, counter: 0 };
        let hello = brain.read()?;
        let theirs = hello["nonce"].as_str().ok_or("no nonce")?.to_string();
        let mine = nonce();
        brain.send(&json!({"auth": proof(&token, "client", &theirs), "nonce": mine}))?;
        let answer = brain.read()?;
        let expected = proof(&token, "server", &mine);
        // a constant-time compare: the answer is not secret, but there is no reason to leak
        let got = answer["auth"].as_str().unwrap_or("").as_bytes();
        let same = got.len() == expected.len()
            && got.iter().zip(expected.as_bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
        if !same {
            return Err("not the brain service".into());
        }
        Ok(brain)
    }

    fn send(&mut self, value: &Value) -> Result<(), String> {
        let mut line = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        line.push(b'\n');
        self.stream.write_all(&line).map_err(|e| e.to_string())
    }

    fn read(&mut self) -> Result<Value, String> {
        let mut line = String::new();
        let n = (&mut self.reader)
            .take(MAX_LINE as u64 + 1)
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        if n == 0 || n > MAX_LINE {
            return Err("closed or too long".into());
        }
        serde_json::from_str(&line).map_err(|e| e.to_string())
    }

    /// How long a read or write may wait from now on (the hook's deadline).
    #[allow(dead_code)] // the hook only
    pub fn wait_at_most(&self, wait: Duration) {
        let wait = wait.max(Duration::from_millis(1));
        // both handles: on Windows a cloned socket keeps its own timeout
        self.reader.get_ref().set_read_timeout(Some(wait)).ok();
        self.stream.set_read_timeout(Some(wait)).ok();
        self.stream.set_write_timeout(Some(wait)).ok();
    }

    /// One request; its id is ours, unique within this process.
    pub fn ask(&mut self, mut request: Value) -> Result<Value, String> {
        self.counter += 1;
        if request.get("id").is_none() {
            request["id"] = json!(format!("{}-{}-{}", std::process::id(), nonce(), self.counter));
        }
        self.send(&request)?;
        self.read()
    }
}

use std::io::Read as _;
