//! Capture orchestration owned by the core: source discovery, baselines, durable
//! cursors, document/code scheduling, health/status, and one process per state dir.
use crate::{capture, capture_cache, capture_index, capture_writer, temporal, watchers};
use rusqlite::{params, params_from_iter, Connection};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn conversation_error(client:&str,detail:String)->Value{
    let mut value=detail.strip_prefix("PYTHON_CAPTURE_ERROR:")
        .and_then(|s|serde_json::from_str::<Value>(s).ok())
        .unwrap_or_else(||json!({"error":"ValueError","detail":detail}));
    value["source"]=json!(format!("conversation:{client}"));value
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
fn path(p: &Path) -> String {
    watchers::path_string(p)
}
fn json_file(p: &Path) -> Value {
    std::fs::read(p)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(json!({}))
}
fn entries(p: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(p)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect()
}
fn walk(p: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for child in entries(p) {
        if child.is_dir() && !child.is_symlink() {
            out.extend(walk(&child));
        } else if child.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            out.push(child);
        }
    }
    out.sort();
    out
}
pub fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
pub fn now() -> String {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    temporal::format(
        t.as_secs() as i64 + temporal::offset(),
        t.subsec_micros() as i64,
    )
    .unwrap()
}

struct Source {
    client: String,
    reader: String,
    root: PathBuf,
    cursor: PathBuf,
    staging: bool,
    cowork: bool,
    hook: bool,
}
pub struct Engine {
    pub config: Value,
    pub state: PathBuf,
    pub db: Connection,
    sharing: crate::sharing_service::Sharing,
    last_status: Option<Value>,
    status_at: f64,
    last_docs: Option<f64>,
    listed: HashMap<String, (f64, Vec<PathBuf>)>,
    checked_deletions: bool,
    idle_version: Option<Value>,
    idle_index: Option<Value>,
    last_code_scan: Option<f64>,
}
impl Engine {
    pub fn new(config: Value, state: PathBuf) -> Run<Self> {
        std::fs::create_dir_all(&state).map_err(err)?;
        let db = capture_writer::open(Path::new(s(&config, "db_path")))?;
        Ok(Self {
            sharing: crate::sharing_service::Sharing::new(Path::new(s(&config, "db_path")), &config),
            config,
            state,
            db,
            last_status: None,
            status_at: -1e9,
            last_docs: None,
            listed: HashMap::new(),
            checked_deletions: false,
            idle_version: None,
            idle_index: None,
            last_code_scan: None,
        })
    }
    pub fn code_due(&self, clock: f64) -> bool {
        self.last_code_scan.map_or(true, |at| {
            clock - at >= self.config["code_poll_seconds"].as_f64().unwrap_or(120.0)
        })
    }
    pub fn code_done(&mut self, clock: f64) {
        self.last_code_scan = Some(clock);
    }
    fn sources(&self) -> Vec<Source> {
        let base = std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(PathBuf::from)
            .unwrap_or_default();
        let home = crate::writes::home();
        let mut sources = vec![];
        let mut add = |client: &str, key: &str, default: PathBuf, reader: &str, staging: bool| {
            let root = if s(&self.config, key).is_empty() {
                default
            } else {
                PathBuf::from(s(&self.config, key))
            };
            if root.is_dir() {
                sources.push(Source {
                    client: client.into(),
                    reader: reader.into(),
                    root: watchers::resolve(&root),
                    cursor: self.state.join(if client == "codex" {
                        "codex-session-cursor.json".into()
                    } else {
                        format!("{client}-session-cursor.json")
                    }),
                    staging,
                    cowork: client == "claude-cowork",
                    hook: false,
                });
            }
        };
        add(
            "codex",
            "codex_sessions_root",
            PathBuf::new(),
            "codex",
            false,
        );
        add(
            "claude-code",
            "claude_projects_root",
            base.join(".claude/projects"),
            "claude-code",
            false,
        );
        let mut cowork = PathBuf::from(std::env::var_os("APPDATA").unwrap_or_default())
            .join("Claude/local-agent-mode-sessions");
        if !cowork.is_dir() {
            for package in entries(
                &PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default())
                    .join("Packages"),
            ) {
                if package
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("Claude_")
                {
                    let p = package.join("LocalCache/Roaming/Claude/local-agent-mode-sessions");
                    if p.is_dir() {
                        cowork = p;
                        break;
                    }
                }
            }
        }
        add(
            "claude-cowork",
            "claude_cowork_root",
            cowork,
            "claude-code",
            false,
        );
        add(
            "opencode",
            "opencode_root",
            home.join("opencode"),
            "claude-code",
            true,
        );
        let copilot = std::env::var_os("COPILOT_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| base.join(".copilot"))
            .join("session-state");
        add("copilot-cli", "copilot_root", copilot, "copilot-cli", false);
        add(
            "cursor",
            "cursor_root",
            base.join(".cursor/projects"),
            "cursor",
            false,
        );
        let hooks = if s(&self.config, "hooks_root").is_empty() {
            home.join("hooks")
        } else {
            PathBuf::from(s(&self.config, "hooks_root"))
        };
        let mut agents = entries(&hooks);
        agents.sort();
        for root in agents {
            if root.is_dir() {
                let name = root.file_name().unwrap().to_string_lossy().into_owned();
                sources.push(Source {
                    client: name.clone(),
                    reader: "claude-code".into(),
                    root: watchers::resolve(&root),
                    cursor: self.state.join(format!("hook-{name}-session-cursor.json")),
                    staging: true,
                    cowork: false,
                    hook: true,
                });
            }
        }
        sources
    }
    fn files(&mut self, source: &Source, clock: f64) -> Vec<PathBuf> {
        if source.cowork {
            let mut root = source.root.clone();
            #[cfg(windows)]
            {
                if !path(&root).starts_with(r"\\?\") {
                    root = PathBuf::from(format!(r"\\?\{}", path(&root)));
                }
            }
            let key = path(&root);
            if let Some((at, files)) = self.listed.get(&key) {
                if clock - at < 60.0 {
                    return files.clone();
                }
            }
            let files = walk(&root)
                .into_iter()
                .filter(|p| {
                    let parts = p
                        .components()
                        .map(|p| p.as_os_str().to_string_lossy().into_owned())
                        .collect::<Vec<_>>();
                    parts.iter().any(|s| s == ".claude")
                        && parts.iter().any(|s| s == "projects")
                        && !parts.iter().any(|s| s == "subagents")
                })
                .collect::<Vec<_>>();
            self.listed.insert(key, (clock, files.clone()));
            return files;
        }
        let mut files = if source.staging {
            entries(&source.root)
                .into_iter()
                .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
                .collect()
        } else if source.reader == "copilot-cli" {
            entries(&source.root)
                .into_iter()
                .map(|p| p.join("events.jsonl"))
                .filter(|p| p.is_file())
                .collect()
        } else if source.reader == "cursor" {
            entries(&source.root)
                .into_iter()
                .flat_map(|p| walk(&p.join("agent-transcripts")))
                .collect()
        } else {
            walk(&source.root)
        };
        files.sort();
        files
    }
    fn cursor(&self, source: &Source, offsets: Value, sessions: Value, cleanup: u64) -> Run<()> {
        capture_cache::atomic(
            &source.cursor,
            &json!({"capture_version":"codex-conversation-capture-v0.1","sessions_root":path(&source.root),"offsets":offsets,"forget_sessions":sessions,"cleanup":cleanup}),
        )
    }
    fn erase(&self, ids: &[String], share: bool, mask: bool) -> Run<()> {
        if ids.is_empty() {
            return Ok(());
        }
        if share {
            return self.sharing.forget(&json!({"turn_ids":ids,"memory_ids":[]}))
                .map(|_| ());
        }
        let marks = vec!["?"; ids.len()].join(",");
        let mut q=self.db.prepare(&format!("SELECT content_redacted,content_z FROM conversation_turns WHERE turn_id IN ({marks})")).map_err(err)?;
        let contents = q
            .query_map(params_from_iter(ids), |r| {
                Ok(crate::meaning::unpack(r.get(0)?, r.get(1)?))
            })
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        crate::writes::forget(&self.db, &json!({"ids":ids,"capture":true}))?;
        scrub_staging(&contents, mask);
        Ok(())
    }
    fn shared(&self) -> bool {
        self.sharing.enabled()
    }
    fn publish(&self, turn: &Value) {
        if self.shared() {
            let _ = self.sharing.publish("turn", turn, &now());
        }
    }
    fn conversation(
        &mut self,
        source: &Source,
        now: &str,
        clock: f64,
        epoch: f64,
        mask: bool,
    ) -> Run<Value> {
        let files = self.files(source, clock);
        if !source.cursor.is_file() {
            let mut offsets = json!({});
            if !source.staging {
                for file in &files {
                    offsets[path(file)] = json!(complete_size(file)?);
                }
            }
            self.cursor(source, offsets, json!({}), 2)?;
            return Ok(
                json!({"status":"BASELINE_CREATED","file_count":if source.staging{0}else{files.len()},"state_path":path(&source.cursor)}),
            );
        }
        let state = json_file(&source.cursor);
        if state["capture_version"] != "codex-conversation-capture-v0.1" {
            return Err("CONVERSATION_CAPTURE_VERSION_MISMATCH".into());
        }
        let mut offsets = state.get("offsets").cloned().unwrap_or(json!({}));
        let mut sessions = state.get("forget_sessions").cloned().unwrap_or(json!({}));
        let cleanup = state["cleanup"].as_u64().unwrap_or(0) >= 2;
        if !cleanup {
            let mut ids = vec![];
            for file in &files {
                let request = json!({"path":path(file),"reader":source.reader,"client":source.client,"mask":mask});
                let data = capture::cleanup(&request)
                    .ok_or("unsupported_cleanup")?;
                ids.extend(
                    data["ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string),
                );
                for hash in data["hashes"].as_array().unwrap() {
                    let mut q=self.db.prepare("SELECT turn_id FROM conversation_turns WHERE client=?1 AND role='user' AND raw_sha256=?2").map_err(err)?;
                    ids.extend(
                        q.query_map(params![source.client, hash.as_str()], |r| {
                            r.get::<_, String>(0)
                        })
                        .map_err(err)?
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(err)?,
                    );
                }
            }
            ids.sort();
            ids.dedup();
            if !ids.is_empty() {
                crate::writes::forget(&self.db, &json!({"ids":ids,"capture":true}))?;
            }
        }
        let (mut recorded, mut scanned, mut redactions) = (vec![], 0u64, 0i64);
        let mut unknown = json!({});
        // Cursor's timestamp map is per capture object. AutomaticCaptureService
        // constructs a fresh one for every source/pass; only a file's current pass inherits it.
        for file in &files {
            let key = path(file);
            let mut quiet = json!({});
            for (sid, state) in sessions.as_object().ok_or("forget sessions")? {
                quiet[sid] = json!(state["quiet"] == true);
            }
            let request = json!({"internal":true,"path":key,"client":source.client,"reader":source.reader,"offset":offsets[&key].as_u64().unwrap_or(0),"now":now,"epoch_now":epoch,"settle":120.0,"quiet":quiet,"mask":mask});
            let plan = capture::prepare(&request)
                .ok_or("unsupported_capture")?;
            if plan["missing"] == true {
                continue;
            }
            scanned += plan["scanned_rows"].as_u64().unwrap();
            redactions += plan["redactions"].as_i64().unwrap();
            for (tag, count) in plan["unknown_blocks"].as_object().unwrap() {
                unknown[tag] = json!(unknown[tag].as_u64().unwrap_or(0) + count.as_u64().unwrap());
            }
            let sid = plan["session"].as_str().unwrap_or("");
            for event in plan["events"].as_array().unwrap() {
                if event["kind"] == "forget" {
                    let at =
                        temporal::normalize(s(event, "at"), true).ok_or("INVALID_TIMESTAMP")?;
                    let previous = s(&sessions[sid], "signal_at");
                    let recent = temporal::parse(previous, true)
                        .zip(temporal::parse(&at, true))
                        .map_or(false, |((p, pu), (t, tu))| {
                            (t - p) * 1_000_000 + tu - pu <= 1_800_000_000
                        });
                    let since = if !previous.is_empty() && recent {
                        Some(previous.to_string())
                    } else {
                        self.db.query_row("SELECT max(happened_at) FROM conversation_turns WHERE client=?1 AND client_session_id=?2 AND role='user' AND happened_at<=?3",params![source.client,sid,at],|r|r.get::<_,Option<String>>(0)).map_err(err)?
                    };
                    if let Some(since) = since {
                        let mut q=self.db.prepare("SELECT turn_id FROM conversation_turns WHERE client=?1 AND client_session_id=?2 AND happened_at>=?3").map_err(err)?;
                        let ids = q
                            .query_map(params![source.client, sid, since], |r| {
                                r.get::<_, String>(0)
                            })
                            .map_err(err)?
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(err)?;
                        self.erase(&ids, self.shared(), mask)?;
                    }
                    sessions[sid] = json!({"signal_at":at,"quiet":true});
                } else if event["kind"] == "resume" {
                    sessions[sid]["quiet"] = json!(false);
                } else {
                    let mut turn = event["turn"].clone();
                    let cwd = s(&turn, "cwd");
                    turn["scope"] = if cwd.is_empty() {
                        json!("global")
                    } else {
                        self.config["workspace_scopes"]
                            .get(path(&watchers::resolve(Path::new(cwd))))
                            .cloned()
                            .unwrap_or(json!("global"))
                    };
                    let result = capture_writer::record_turn(&self.db, &turn)?;
                    if result["disposition"] == "RECORDED" {
                        self.publish(&turn);
                    }
                    recorded.push(result);
                }
            }
            if plan["error"].is_object(){return Err(format!("PYTHON_CAPTURE_ERROR:{}",plan["error"]));}
            offsets[&key] = plan["offset"].clone();
        }
        if offsets != state["offsets"]
            || sessions != state.get("forget_sessions").cloned().unwrap_or(json!({}))
            || !cleanup
        {
            self.cursor(source, offsets.clone(), sessions.clone(), 2)?;
        }
        if source.staging {
            let mut removed = false;
            for file in &files {
                if let Ok(info) = file.metadata() {
                    let mtime = info
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|t| t.as_secs_f64())
                        .unwrap_or(epoch);
                    if offsets[path(file)] == info.len()
                        && epoch - mtime > 3600.0
                        && std::fs::remove_file(file).is_ok()
                    {
                        offsets.as_object_mut().unwrap().remove(&path(file));
                        removed = true;
                    }
                }
            }
            if removed {
                self.cursor(source, offsets, sessions, 2)?;
            }
        }
        let mut result = json!({"status":if recorded.is_empty(){"NO_NEW_TURNS"}else{"TURNS_RECORDED"},"recorded_turns":recorded.len(),"scanned_rows":scanned,"redactions":redactions,"record_results":recorded});
        if !unknown.as_object().unwrap().is_empty() {
            result["unknown_blocks"] = unknown;
        }
        Ok(result)
    }
    fn documents(&mut self, roots: &Value, now: &str, clock: f64, mask: bool) -> Run<Value> {
        if self.last_docs.map_or(false, |at| clock - at < 60.0) {
            return Ok(
                json!({"status":"NO_NEW_TURNS","recorded_turns":0,"redactions":0,"record_results":[]}),
            );
        }
        self.last_docs = Some(clock);
        let state_path = self.state.join("documents-state.json");
        self.db.execute_batch("CREATE TABLE IF NOT EXISTS document_replaced(turn_id TEXT PRIMARY KEY,replaced_at TEXT NOT NULL)").map_err(err)?;
        let plan = watchers::documents(
            &json!({"roots":roots,"state_path":path(&state_path),"now":now,"mask":mask,"workspace_scopes":self.config["workspace_scopes"],"utc_offset":temporal::offset(),"encoding":self.config["document_encoding"].as_str().unwrap_or("utf-8")}),
        )?;
        let (mut recorded, mut count) = (vec![], 0);
        for turn in plan["turns"].as_array().unwrap() {
            let r = capture_writer::record_turn(&self.db, turn)?;
            if r["disposition"] == "RECORDED" {
                count += turn["redaction_count"].as_i64().unwrap();
                self.publish(turn);
                recorded.push(r);
            }
        }
        let mut out = json!({"status":if recorded.is_empty(){"NO_NEW_TURNS"}else{"TURNS_RECORDED"},"recorded_turns":recorded.len(),"files":plan["files"],"redactions":count,"record_results":recorded});
        if plan["changed"] == true {
            let at = temporal::normalize(now, true).ok_or("INVALID_TIMESTAMP")?;
            for id in plan["replaced"].as_array().unwrap() {
                self.db
                    .execute(
                        "INSERT OR IGNORE INTO document_replaced VALUES(?1,?2)",
                        params![id.as_str(), at],
                    )
                    .map_err(err)?;
            }
            for entry in plan["state"].as_object().unwrap().values() {
                for id in entry["ids"].as_array().unwrap() {
                    self.db
                        .execute(
                            "DELETE FROM document_replaced WHERE turn_id=?1",
                            [id.as_str()],
                        )
                        .map_err(err)?;
                }
            }
            capture_cache::atomic(&state_path, &plan["state"])?;
            out["replaced_sections"] = json!(plan["replaced"].as_array().unwrap().len());
        }
        Ok(out)
    }
    pub fn pass(&mut self, capture_code: bool, now: &str, clock: f64, epoch: f64) -> Run<Value> {
        self.pass_at(capture_code, now, clock, epoch, None)
    }
    fn pass_at(
        &mut self,
        capture_code: bool,
        now: &str,
        clock: f64,
        epoch: f64,
        completed: Option<fn() -> String>,
    ) -> Run<Value> {
        let mut step = std::time::Instant::now();
        let mask = crate::writes::config()["mask_secrets"] != false;
        let (mut coding, mut errors) = (vec![], vec![]);
        if self
            .db
            .query_row("SELECT count(*) FROM forget_jobs", [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap_or(0)
            > 0
        {
            if self.sharing.retry(true).is_err() {
                errors.push(json!({"source":"forget_retry","error":"RuntimeError"}));
            }
        }
        if capture_code {
            for entry in self.config["code_workspaces"]
                .as_array()
                .ok_or("workspaces")?
                .clone()
            {
                let state_dir = entry["state_dir"]
                    .as_str()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| {
                        crate::writes::home()
                            .join("coding")
                            .join(&watchers::hash(s(&entry, "project_id"))[..16])
                    });
                let baseline = !state_dir.join("coding-manifest.json").is_file();
                let mut args = json!({"workspace":entry["workspace"],"state_dir":path(&state_dir),"project_id":entry["project_id"],"session_id":entry["session_id"],"baseline":baseline,"now":now,"mask":mask,"reason":"Automatically observed workspace change; intent pending","related_tests":[],"suffixes":[".c",".cc",".cpp",".cs",".go",".h",".hpp",".java",".js",".jsx",".kt",".py",".rs",".sql",".swift",".toml",".ts",".tsx",".yaml",".yml"],"excluded_parts":[".git",".hg",".svn",".venv","__pycache__","external","node_modules","runs","venv"]});
                let outcome = (|| {
                    if !baseline && !self.checked_deletions {
                        self.drop_false_deletions(&entry, &state_dir)?;
                    }
                    watchers::coding(&args)
                        .or_else(|e| {
                            if e == "CODING_MANIFEST_SCOPE_OR_VERSION_MISMATCH" {
                                args["baseline"] = json!(true);
                                watchers::coding(&args)
                            } else {
                                Err(e)
                            }
                        })
                        .and_then(|plan| capture_writer::apply_code(&self.db, &args, &plan))
                })();
                match outcome{Ok(mut v)=>{v["project_id"]=entry["project_id"].clone();coding.push(v);},Err(e)=>errors.push(json!({"source":"code","project_id":entry["project_id"],"error":"ValueError","detail":e}))}
            }
            self.checked_deletions = true;
        } else {
            coding.push(json!({"status":"SKIPPED_NOT_DUE"}));
        }
        let code_seconds = (step.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        step = std::time::Instant::now();
        let mut conversation = json!({});
        let sources = self.sources();
        for source in sources.iter().filter(|s| !s.hook) {
            match self.conversation(source,now,clock,epoch,mask){Ok(v)=>conversation[&source.client]=v,Err(e)=>errors.push(conversation_error(&source.client,e))}
        }
        let roots = json_file(&crate::writes::home().join("documents.json"));
        if roots.as_array().map_or(false, |a| !a.is_empty()) {
            match self.documents(&roots, now, clock, mask) {
                Ok(v) => conversation["documents"] = v,
                Err(e) => errors.push(
                    json!({"source":"conversation:documents","error":"ValueError","detail":e}),
                ),
            }
        }
        for source in sources.iter().filter(|s| s.hook) {
            match self.conversation(source,now,clock,epoch,mask){Ok(v)=>conversation[&source.client]=v,Err(e)=>errors.push(conversation_error(&source.client,e))}
        }
        let conversation_seconds = (step.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        step = std::time::Instant::now();
        let db_path = s(&self.config, "db_path");
        let version = json!(["", "-wal"].map(|suffix| std::fs::metadata(format!(
            "{db_path}{suffix}"
        ))
        .ok()
        .map(|i| (
            i.modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|t| t.as_nanos().to_string()),
            i.len()
        ))));
        let unchanged = self.idle_version.as_ref() == Some(&version);
        let associative = if unchanged {
            self.idle_index.clone().unwrap()
        } else {
            match capture_index::sync(&self.db, now, 1000) {
                Ok(v) => v,
                Err(e) => {
                    errors.push(json!({"source":"associative","error":"ValueError","detail":e}));
                    Value::Null
                }
            }
        };
        if errors.is_empty() && associative["indexed_total"] == 0 {
            self.idle_version = Some(version);
            self.idle_index = Some(associative.clone());
        }
        let warnings = self.health(&conversation, now)?;
        let index_seconds = (step.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        let result = json!({"status":if errors.is_empty(){"CAPTURE_OK"}else{"CAPTURE_ERRORS"},"service_version":"automatic-capture-v0.2","started_at":now,"completed_at":completed.map_or_else(||now.to_string(),|f|f()),"coding":coding,"conversation":conversation["codex"],"conversation_sources":conversation,"associative":associative,"errors":errors,"seconds":{"code":code_seconds,"conversations":conversation_seconds,"indexes":index_seconds,"indexes_skipped":unchanged},"warnings":warnings});
        let mut same = result.clone();
        for k in ["started_at", "completed_at", "seconds"] {
            same.as_object_mut().unwrap().remove(k);
        }
        if self.last_status.as_ref() != Some(&same) || clock - self.status_at >= 60.0 {
            let mut status = result.clone();
            status["pid"] = json!(std::process::id());
            status["config_db"] = self.config["db_path"].clone();
            let _ = capture_cache::atomic(&self.state.join("status.json"), &status);
            self.last_status = Some(same);
            self.status_at = clock;
        }
        Ok(result)
    }
    fn health(&self, outcomes: &Value, now: &str) -> Run<Vec<String>> {
        let p = self.state.join("capture-health.json");
        let mut health = json_file(&p);
        let before = health.clone();
        let mut warnings = vec![];
        for (name, outcome) in outcomes.as_object().ok_or("outcomes")? {
            let Some(rows) = outcome["scanned_rows"].as_u64() else {
                continue;
            };
            if health.get(name).is_none() {
                health[name] = json!({"rows_without_turns":0,"last_turn_at":null});
            }
            if outcome["recorded_turns"].as_u64().unwrap_or(0) > 0 {
                health[name] = json!({"rows_without_turns":0,"last_turn_at":now});
            } else {
                health[name]["rows_without_turns"] =
                    json!(health[name]["rows_without_turns"].as_u64().unwrap_or(0) + rows);
            }
            let entry = &health[name];
            let total = entry["rows_without_turns"].as_u64().unwrap_or(0);
            if total >= 2000 {
                warnings.push(format!("{name}: {total} new transcript lines and no conversation found in them since {} - the app may have changed its format; update Turnbook or report it",entry["last_turn_at"].as_str().unwrap_or("capture began")));
            }
        }
        if health != before {
            capture_cache::atomic(&p, &health)?;
        }
        Ok(warnings)
    }
    fn drop_false_deletions(&self, entry: &Value, state: &Path) -> Run<()> {
        let mut q=self.db.prepare("SELECT c.change_id,c.file_path,c.diff_ref FROM coding_changes c WHERE c.workspace=?1 AND c.project_id=?2 AND c.change_kind='DELETED' AND NOT EXISTS(SELECT 1 FROM coding_changes l WHERE l.workspace=c.workspace AND l.file_path=c.file_path AND l.revision>c.revision)").map_err(err)?;
        let rows = q
            .query_map(
                params![s(entry, "workspace"), s(entry, "project_id")],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        for (id, file, diff) in rows {
            if Path::new(s(entry, "workspace")).join(file).is_file() {
                self.db
                    .execute(
                        "DELETE FROM coding_change_symbols WHERE change_id=?1",
                        [&id],
                    )
                    .map_err(err)?;
                self.db
                    .execute("DELETE FROM coding_changes WHERE change_id=?1", [&id])
                    .map_err(err)?;
                if Path::new(&diff).parent() == Some(state.join("diffs").as_path()) {
                    let _ = std::fs::remove_file(diff);
                }
            }
        }
        Ok(())
    }

    fn cleanup_startup(&self) -> Run<()> {
        if self
            .db
            .query_row(
                "SELECT 1 FROM store_flags WHERE name='deduplicated'",
                [],
                |_| Ok(()),
            )
            .is_err()
        {
            let mut q=self.db.prepare("SELECT turn_id FROM (SELECT turn_id,ROW_NUMBER() OVER(PARTITION BY client,client_session_id,role,happened_at,raw_sha256 ORDER BY revision) AS copy FROM conversation_turns) WHERE copy>1").map_err(err)?;
            let mut ids = q
                .query_map([], |r| r.get::<_, String>(0))
                .map_err(err)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(err)?;
            ids.retain(|id|self.db.query_row("SELECT 1 FROM semantic_ingestion_audit WHERE turn_id=?1 AND memory_id IS NOT NULL",[id],|_|Ok(())).is_err());
            if !ids.is_empty() {
                crate::writes::forget(&self.db, &json!({"ids":ids,"capture":true}))?;
            }
            self.db
                .execute(
                    "INSERT OR REPLACE INTO store_flags VALUES('deduplicated','1')",
                    [],
                )
                .map_err(err)?;
        }
        if self
            .db
            .query_row(
                "SELECT 1 FROM store_flags WHERE name='keyword_memories'",
                [],
                |_| Ok(()),
            )
            .is_err()
        {
            if let Ok(mut q)=self.db.prepare("SELECT memory_id FROM local_brain_memories WHERE memory_type!='FACT' AND tags_json LIKE '%\"automatic-semantic-memory\"%'"){
                let ids=q.query_map([],|r|r.get::<_,String>(0)).map_err(err)?.collect::<Result<Vec<_>,_>>().map_err(err)?;
                if !ids.is_empty(){crate::writes::forget(&self.db,&json!({"ids":ids}))?;}
            }
            self.db
                .execute(
                    "INSERT OR REPLACE INTO store_flags VALUES('keyword_memories','dropped')",
                    [],
                )
                .map_err(err)?;
        }
        Ok(())
    }
    fn compress(&self, after: i64, clock: f64, checked: &mut f64) -> Run<(bool, i64, bool)> {
        let packing = self
            .db
            .query_row(
                "SELECT value FROM store_flags WHERE name='packing'",
                [],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .as_deref()
            == Some("on");
        if !packing {
            if clock - *checked < 600.0 {
                return Ok((false, after, false));
            }
            *checked = clock;
            let allowed = crate::packing::allowed();
            if !allowed {
                return Ok((false, after, false));
            }
            self.db
                .execute(
                    "INSERT OR REPLACE INTO store_flags VALUES('packing','on')",
                    [],
                )
                .map_err(err)?;
        }
        let mut q=self.db.prepare("SELECT revision,content_redacted,content_z IS NULL FROM conversation_turns WHERE revision>?1 ORDER BY revision LIMIT 2000").map_err(err)?;
        let rows = q
            .query_map([after], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, bool>(2)?,
                ))
            })
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        let last = rows.last().map_or(after, |r| r.0);
        for (rev, text, plain) in rows {
            if plain && text.len() >= 200 {
                let packed = capture_writer::compress(text.as_bytes())?;
                self.db.execute("UPDATE conversation_turns SET content_redacted='',content_z=?1 WHERE revision=?2 AND content_z IS NULL",params![packed,rev]).map_err(err)?;
            }
        }
        Ok((last != after, last, last == after))
    }
}

/// The sole capture scheduling loop. A batch yields the model mutex after four
/// texts, so a hook or MCP request can run while the backlog is warming.
pub fn run(
    mut engine: Engine,
    brain: std::sync::Arc<std::sync::Mutex<crate::packet::Brain>>,
    max: Option<usize>,
) -> Run<bool> {
    lower_priority();
    let began = std::time::Instant::now();
    let poll = engine.config["poll_seconds"]
        .as_f64()
        .unwrap_or(5.0)
        .max(0.0);
    let (mut iteration, mut pending, mut last_embed, mut last_pull) = (0, true, 0.0, -1e9);
    let (mut packing, mut packed_all, mut packed_upto, mut older_checked) =
        (max.is_none(), false, 0, -1e9);
    let mut warm = capture_cache::Warm::default();
    let mut migration_warm = capture_cache::Warm::default();
    let mut migration_model: Option<crate::embed::Embedder> = None;
    if max.is_none() {
        let _ = engine.cleanup_startup();
    }
    while max.map_or(true, |n| iteration < n) {
        let clock = began.elapsed().as_secs_f64();
        let code_due = engine.code_due(clock);
        let result = match engine.pass_at(code_due, &now(), clock, epoch(), Some(now)) {
            Ok(v) => v,
            Err(e) => {
                if max.is_some() {
                    return Err(e);
                }
                std::thread::sleep(std::time::Duration::from_secs_f64(poll * 6.0));
                continue;
            }
        };
        let recorded = result["conversation_sources"]
            .as_object()
            .unwrap()
            .values()
            .any(|v| v["recorded_turns"].as_u64().unwrap_or(0) > 0);
        if pending || recorded || clock - last_embed >= 600.0 {
            let model = brain
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .model
                .clone();
            let db = Path::new(s(&engine.config, "db_path"));
            let embedded = warm
                .pass(&engine.db, db, &model, 512, max.is_none(), |texts| {
                    brain
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .embedder
                        .encode(texts, false)
                })
                .unwrap_or(0);
            pending = embedded >= 512;
            last_embed = began.elapsed().as_secs_f64();
            packing = packing || (max.is_none() && !packed_all);
        }
        if packing {
            if let Ok((more, last, all)) = engine.compress(packed_upto, clock, &mut older_checked) {
                packing = more;
                packed_upto = last;
                packed_all = all;
            } else {
                packing = false;
            }
        } else if !pending && !recorded && engine.config["migration"].is_object() {
            let mut m = engine.config["migration"].clone();
            if migration_model.is_none() {
                if s(&m, "tokenizer").is_empty() {
                    if let Ok((tokenizer,onnx)) = crate::bootstrap::model_paths(crate::bootstrap::GEMMA) {
                        m = json!({"model":crate::bootstrap::GEMMA,"tokenizer":tokenizer,"onnx":onnx});
                        engine.config["migration"] = m.clone();
                    }
                }
                migration_model =
                    crate::embed::Embedder::load(s(&m, "tokenizer"), s(&m, "onnx"), s(&m, "model"))
                        .ok();
            }
            if let Some(model) = migration_model.as_mut() {
                let target = s(&m, "model");
                if migration_warm
                    .pass(
                        &engine.db,
                        Path::new(s(&engine.config, "db_path")),
                        target,
                        64,
                        true,
                        |texts| model.encode(texts, false),
                    )
                    .ok()
                    == Some(0)
                {
                    if std::fs::write(
                        crate::writes::home().join("model.txt"),
                        if cfg!(windows) {
                            "gemma\r\n"
                        } else {
                            "gemma\n"
                        },
                    )
                    .is_ok()
                    {
                        return Ok(true);
                    }
                }
            }
        }
        if code_due {
            engine.code_done(began.elapsed().as_secs_f64());
        }
        if began.elapsed().as_secs_f64() - last_pull >= 60.0 {
            if engine.shared() {
                let _ = engine.sharing.pull();
            }
            last_pull = began.elapsed().as_secs_f64();
        }
        iteration += 1;
        if max.map_or(true, |n| iteration < n) {
            std::thread::sleep(std::time::Duration::from_secs_f64(poll));
        }
    }
    Ok(false)
}

fn lower_priority() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetPriorityClass(process: *mut std::ffi::c_void, priority: u32) -> i32;
        }
        SetPriorityClass(GetCurrentProcess(), 0x4000);
    }
    #[cfg(unix)]
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
}

/// The authenticated endpoint starts the native scheduler once. The Python
/// launcher may retain service.lock; otherwise this entry acquires it itself.
pub fn control(
    brain: std::sync::Arc<std::sync::Mutex<crate::packet::Brain>>,
    request: &Value,
) -> Value {
    use std::sync::{Mutex, OnceLock};
    static STATE: OnceLock<Mutex<Value>> = OnceLock::new();
    let state = STATE.get_or_init(|| Mutex::new(json!({"running":false,"finished":false})));
    let mut current = state.lock().unwrap_or_else(|p| p.into_inner());
    if request["op"] == "capture_status" {
        return json!({"ok":true,"capture":*current});
    }
    if current["running"] == true {
        return json!({"ok":false,"error":"CAPTURE_ALREADY_RUNNING"});
    }
    let start = (|| -> Run<_> {
        let path = PathBuf::from(request["state_dir"].as_str().ok_or("state_dir required")?);
        let capture_lock = capture_cache::Lock::acquire(&path.join("capture.lock"), false)?
            .ok_or("CAPTURE_ALREADY_RUNNING")?;
        let service_lock = if request["launcher_pid"].is_u64() {
            None
        } else {
            Some(
                capture_cache::Lock::acquire(&path.join("service.lock"), false)?
                    .ok_or("CAPTURE_ALREADY_RUNNING")?,
            )
        };
        let engine = Engine::new(request["config"].clone(), path.clone())?;
        let max = if request["max_iterations"].is_null() {
            None
        } else {
            Some(
                request["max_iterations"]
                    .as_u64()
                    .ok_or("INVALID_MAX_ITERATIONS")? as usize,
            )
        };
        let pid = request["launcher_pid"]
            .as_u64()
            .unwrap_or(std::process::id() as u64);
        std::fs::write(path.join("service.pid"), format!("{pid}\n")).map_err(err)?;
        Ok((engine, path, max, pid, capture_lock, service_lock))
    })();
    let (engine, path, max, pid, capture_lock, service_lock) = match start {
        Ok(v) => v,
        Err(e) => return json!({"ok":false,"error":e}),
    };
    *current = json!({"running":true,"finished":false,"restart":false,"error":null});
    std::thread::spawn(move || {
        let (_capture_lock, _service_lock) = (capture_lock, service_lock);
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(engine, brain, max)))
                .unwrap_or_else(|_| Err("native capture panic".into()));
        let pid_path = path.join("service.pid");
        if std::fs::read_to_string(&pid_path)
            .ok()
            .map(|s| s.trim() == pid.to_string())
            .unwrap_or(false)
        {
            let _ = std::fs::remove_file(&pid_path);
        }
        *state.lock().unwrap_or_else(|p| p.into_inner()) = match result {
            Ok(restart) => json!({"running":false,"finished":true,"restart":restart,"error":null}),
            Err(error) => json!({"running":false,"finished":true,"restart":false,"error":error}),
        };
    });
    json!({"ok":true,"started":true})
}

fn complete_size(path: &Path) -> Run<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(err)?;
    let size = f.seek(SeekFrom::End(0)).map_err(err)?;
    let start = size.saturating_sub(1 << 16);
    f.seek(SeekFrom::Start(start)).map_err(err)?;
    let mut tail = vec![];
    f.take(size - start).read_to_end(&mut tail).map_err(err)?;
    Ok(tail
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or(if size <= 1 << 16 { 0 } else { size }, |i| {
            start + i as u64 + 1
        }))
}
fn scrub_staging(contents: &[String], mask: bool) {
    use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
    fn wanted(v: &Value, contents: &[String], mask: bool) -> bool {
        match v {
            Value::String(s) => crate::redact::redact(s, mask, false).map_or(false, |(s, _)| {
                !s.trim().is_empty() && contents.iter().any(|c| c.trim() == s.trim())
            }),
            Value::Array(a) => a.iter().any(|v| wanted(v, contents, mask)),
            Value::Object(o) => o.values().any(|v| wanted(v, contents, mask)),
            _ => false,
        }
    }
    let home = crate::writes::home();
    let files = entries(&home.join("hooks"))
        .into_iter()
        .flat_map(|p| entries(&p))
        .chain(entries(&home.join("opencode")));
    for file in files.filter(|p| p.extension().and_then(|v| v.to_str()) == Some("jsonl")) {
        let Ok(f) = std::fs::File::open(&file) else {
            continue;
        };
        let mut r = BufReader::new(f);
        let mut line = vec![];
        let (mut offset, mut spans) = (0, vec![]);
        while let Ok(n) = r.read_until(b'\n', &mut line) {
            if n == 0 {
                break;
            }
            let body = if line.ends_with(b"\n") {
                &line[..line.len() - 1]
            } else {
                &line
            };
            if serde_json::from_slice::<Value>(body)
                .ok()
                .map_or(false, |v| wanted(&v, contents, mask))
            {
                spans.push((offset, body.len()));
            }
            offset += n as u64;
            line.clear();
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&file)
        {
            for (start, len) in spans {
                let _ = f.seek(SeekFrom::Start(start));
                let _ = f.write_all(&vec![b' '; len]);
            }
        }
    }
}
