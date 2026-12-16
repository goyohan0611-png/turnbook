//! Sharing owned by the core, with destinations bound to trusted startup settings.
use crate::sharing_native::{self, Folder};
use serde_json::{json, Value};
use std::{path::{Path, PathBuf}, sync::Mutex};
type Run<T> = Result<T, String>;

pub struct Sharing {
    db: PathBuf,
    folder: Mutex<Option<Folder>>,
    hub: Option<String>,
    down: Mutex<Option<std::time::Instant>>,
}
impl Sharing {
    pub fn new(db: &Path, config: &Value) -> Self {
        let raw = config["memory_folder"].as_str().filter(|s|!s.is_empty()).map(str::to_string)
            .or_else(||std::env::var("TURNBOOK_FOLDER").ok().filter(|s|!s.is_empty()))
            .or_else(||sharing_native::config()["memory_folder"].as_str().map(str::to_string));
        let hub = raw.filter(|v|v=="local" || v.starts_with("gm1.") || v.starts_with("postgres://") || v.starts_with("postgresql://"));
        Self { db: db.into(), folder: Mutex::new(sharing_native::configured(config)), hub,
            down: Mutex::new(None) }
    }
    pub fn enabled(&self) -> bool {
        self.hub.is_some() || self.folder.lock().unwrap_or_else(|p| p.into_inner()).is_some()
    }
    fn uri(&self) -> Run<Option<String>> {
        self.hub.as_ref().map(|v| {
            if v.starts_with("gm1.") { crate::sharing_pg::joined(v) }
            else if v=="local" { crate::sharing_pg::local() }
            else { Ok(v.clone()) }
        }).transpose()
    }
    pub fn publish(&self, kind: &str, record: &Value, at: &str) -> Run<()> {
        let line = sharing_native::envelope(kind, record, at)?;
        if let Some(uri) = self.uri()? {
            let mut down = self.down.lock().unwrap_or_else(|p|p.into_inner());
            let outbox = crate::writes::home().join("outbox.jsonl");
            let _lock = sharing_native::lock(&outbox.with_extension("lock"))?;
            let paused = down.map_or(false, |at|at.elapsed().as_secs()<60);
            let waiting = if !paused && outbox.exists() {
                sharing_native::text_read(&outbox)?.lines().filter(|s|!s.trim().is_empty()).map(str::to_string).collect::<Vec<_>>()
            } else { vec![] };
            let mut all = waiting.clone(); all.push(line.clone());
            let sent = !paused && crate::sharing_pg::Hub::configured(&uri).and_then(|mut h|h.append(&all)).is_ok();
            if sent {
                *down = None;
                if !waiting.is_empty() { std::fs::remove_file(outbox).map_err(|e|e.to_string())?; }
            } else {
                *down = Some(std::time::Instant::now());
                sharing_native::append_file(&outbox, &[line])?;
            }
            return Ok(());
        }
        let mut folder = self.folder.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(folder) = folder.as_mut() {
            folder.append(&[line], false)?;
        }
        Ok(())
    }
    pub fn pull(&self) -> Run<Value> {
        if let Some(uri) = self.uri()? { return crate::sharing_pg::Hub::configured(&uri)?.sync(&self.db); }
        let folder = self.folder.lock().unwrap_or_else(|p| p.into_inner());
        match folder.as_ref() {
            Some(folder) => folder.sync(&self.db),
            None => Ok(json!({"imported":0,"conflicts":0,"waiting":0})),
        }
    }
    pub fn forget(&self, ids: &Value) -> Run<Value> {
        if let Some(uri) = self.uri()? { return sharing_native::forget_destination(&self.db, ids, Some(&uri)); }
        let folder = self.folder.lock().unwrap_or_else(|p| p.into_inner());
        sharing_native::forget_ids(&self.db, ids, folder.as_ref())
    }
    pub fn retry(&self, wait: bool) -> Run<Value> {
        // Also drains old folder jobs after sharing was turned off.
        sharing_native::retry_deletions(&self.db, None, wait)
    }
    pub fn control(&self, request: &Value) -> Run<Value> {
        if let Some(asked) = request["db"].as_str() {
            let resolve = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.into());
            if resolve(Path::new(asked)) != resolve(&self.db) { return Err("other_store".into()); }
        }
        match request["action"].as_str().unwrap_or("") {
            "support" => Ok(json!({"native_sharing":1,"folder":self.folder.lock().unwrap_or_else(|p|p.into_inner()).is_some(),"postgres":self.hub.is_some()})),
            "publish" => {
                self.publish(request["kind"].as_str().unwrap_or("turn"), &request["record"],
                    request["now"].as_str().unwrap_or(&crate::capture_loop::now()))?;
                Ok(json!({}))
            },
            "pull" => self.pull(),
            "forget" => self.forget(&request["ids"]),
            "retry" => self.retry(request["wait"] == true),
            _ => Err("unknown_sharing_action".into()),
        }
    }
}
