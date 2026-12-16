//! turnbook-brain: the one copy of the models, for every app (docs/design/rust.md, stage 2).
//!
//!   turnbook-brain --db STORE --model NAME --tokenizer FILE --onnx FILE [--librarian DIR]
//!
//! Started by the capture service with "core": true, which keeps its stdin open: when that
//! closes (the service ended, however it ended) this ends too. Listens on 127.0.0.1, port and
//! token in ~/.turnbook/core.json (this user only), the handshake of brain.json. Ops, one JSON
//! object per line:
//!   {"id", "op": "embed", "texts", "query"}  -> {"vectors"}   unit vectors, unrounded
//!   {"id", "op": "rank", "question", "texts"} -> {"scores"}   the librarian's, or none
//!   {"id", "op": "context", "message", "now"} -> {"text"}     the hook's packet for the store

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use turnbook_core::core_wire::{self, random_hex};
use turnbook_core::{embed::Embedder, librarian_resident::Resident, packet::Brain, session, tools};

fn home() -> PathBuf {
    if let Ok(h) = std::env::var("TURNBOOK_HOME") {
        if !h.is_empty() {
            return PathBuf::from(h);
        }
    }
    let base = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    PathBuf::from(base).join(".turnbook")
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// core.json written whole or not at all, this user only
fn publish(port: u16, token: &str) -> std::io::Result<PathBuf> {
    let path = home().join("core.json");
    std::fs::create_dir_all(path.parent().unwrap())?;
    let temporary = path.with_extension("tmp");
    let _ = std::fs::remove_file(&temporary);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary)?;
    file.write_all(json!({"port": port, "token": token, "pid": std::process::id(),
                          "protocol": 1}).to_string().as_bytes())?;
    drop(file);
    std::fs::rename(&temporary, &path)?;
    Ok(path)
}

/// This machine's local time as the store keeps it (mcp_server._now: naive, microseconds),
/// from the UTC offset the capture service passed at start (--utc-offset seconds).
// ponytail: the offset of the start; a daylight-saving change shows after the next restart
fn now() -> String {
    let offset = turnbook_core::temporal::offset();
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = since.as_secs() as i64 + offset;
    let (days, rest) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468; // days to a civil date (Howard Hinnant's algorithm)
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}", rest / 3600, rest % 3600 / 60,
            rest % 60, since.subsec_micros())
}

/// Whether a request's "db" (none: the default) is the store this core serves
fn same_store(brain: &Brain, db: &Value) -> bool {
    if !db.is_null() && !db.is_string() { return false; }
    let Some(asked) = db.as_str().filter(|d| !d.is_empty()) else { return true };
    let Some((ours, ..)) = brain.seen.as_ref() else { return false };
    let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canonical(Path::new(asked)) == canonical(ours)
}

fn handle(brain: &Arc<Mutex<Brain>>, request: &Value) -> Value {
    let id = request["id"].clone();
    if ["service_stop", "service_restart"].contains(&request["op"].as_str().unwrap_or("")) {
        let code = if request["op"] == "service_stop" {76} else {75};
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            std::process::exit(code);
        });
        return json!({"id":id,"ok":true});
    }
    if request["op"] == "sharing" {
        let locked = brain.lock().unwrap_or_else(|p| p.into_inner());
        if !same_store(&locked, &request["db"]) { return json!({"id":id,"ok":false,"error":"other_store"}); }
        let Some((path, ..)) = locked.seen.as_ref() else { return json!({"id":id,"ok":false,"error":"no_store"}); };
        return match turnbook_core::sharing_service::Sharing::new(path, &json!({})).control(request) {
            Ok(result) => json!({"id":id,"ok":true,"result":result}),
            Err(error) => json!({"id":id,"ok":false,"error":error}),
        };
    }
    if ["capture_start", "capture_status", "capture_support"].contains(&request["op"].as_str().unwrap_or("")) {
        let valid = {
            let locked = brain.lock().unwrap_or_else(|p|p.into_inner());
            same_store(&locked, &request["db"]) &&
                (request["op"] != "capture_start" || same_store(&locked, &request["config"]["db_path"]))
        };
        if !valid { return json!({"id":id,"ok":false,"error":"other_store"}); }
        if request["op"] == "capture_support" {return json!({"id":id,"ok":true,"capture_loop":1});}
        let mut answer = turnbook_core::capture_loop::control(brain.clone(),request);
        answer["id"] = id;
        return answer;
    }
    let mut brain = match brain.lock() {
        Ok(b) => b,
        Err(poisoned) => poisoned.into_inner(), // a panic in one request does not end the rest
    };
    let strings = |key: &str| -> Vec<String> {
        request[key].as_array().map(|a| a.iter().filter_map(|t| t.as_str().map(str::to_string))
            .collect()).unwrap_or_default()
    };
    match request["op"].as_str() {
        Some("embed") => {
            let texts = strings("texts");
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            match brain.embedder.encode(&refs, request["query"].as_bool() == Some(true)) {
                Ok(vectors) => json!({"id": id, "ok": true, "vectors": vectors}),
                Err(e) => json!({"id": id, "ok": false, "error": e}),
            }
        }
        Some("rank") => {
            let texts = strings("texts");
            let question = request["question"].as_str().unwrap_or("");
            match brain.librarian.scores(question, &texts) {
                Ok(scores) => json!({"id": id, "ok": true, "scores": scores}),
                Err(e) => json!({"id": id, "ok": false, "error": e}),
            }
        }
        Some("librarian_status") => json!({"id":id,"ok":true,"resident":brain.librarian.status()}),
        // the store's ops: only for the store this core serves (another: the Python service)
        Some("meta" | "maintenance_status" | "context" | "rules" | "session" | "tool" | "capture" | "documents" | "coding") if !same_store(&brain, &request["db"]) => {
            json!({"id": id, "ok": false, "error": "other_store"})
        }
        Some("meta") => {
            let mut answer=turnbook_core::metadata::snapshot(&brain.db,request["captured"]==true);
            answer["id"]=id;answer["ok"]=json!(true);answer["protocol"]=json!(1);answer
        },
        Some("maintenance_status") => json!({"id":id,"ok":true,"busy":turnbook_core::metadata::busy()}),
        Some("context") => {
            let now = request["now"].as_str().map(str::to_string).unwrap_or_else(now);
            let text = brain.context(request["message"].as_str().unwrap_or(""), &now);
            json!({"id": id, "ok": true, "text": text})
        }
        Some("capture") => match turnbook_core::capture::read(request) {
            Some(plan) => json!({"id": id, "ok": true, "plan": plan}),
            None => json!({"id": id, "ok": false, "error": "unsupported_capture"}),
        },
        Some("documents" | "coding") => {
            let plan = if request["op"] == "documents" {
                turnbook_core::watchers::documents(request)
            } else { turnbook_core::watchers::coding(request) };
            match plan {
                Ok(plan) => json!({"id":id,"ok":true,"plan":plan}),
                Err(error) => json!({"id":id,"ok":false,"error":error}),
            }
        }
        Some("tool") => {
            let name = request["name"].as_str().unwrap_or("");
            let args = request.get("args").cloned().unwrap_or(json!({}));
            if name == "brain_checkpoint" {
                return json!({"id":id,"ok":true,"result":tools::result(turnbook_core::projects::checkpoint_tool(&args,false))});
            }
            if name=="code_activity"{
                return json!({"id":id,"ok":true,"result":tools::result(turnbook_core::code_activity::call(&brain.db,&args))});
            }
            if name=="brain_folder"{
                let path=brain.seen.as_ref().map(|(p,..)|p.clone()).unwrap_or_default();
                let reindex=args["reindex"]==true&&args["share_existing"]!=true&&
                    ["path","export_to","import_from"].iter().all(|k|args[*k].as_str().unwrap_or("").is_empty());
                let found=if reindex {turnbook_core::metadata::reindex(&mut brain,&path).unwrap_or(Value::Null)}
                    else{turnbook_core::metadata::folder(&brain.db,&path,&args)};
                let result=if found.is_null(){json!({"content":[{"type":"text","text":"Error executing tool brain_folder"}],"isError":true})}
                    else{tools::result(found)};
                return json!({"id":id,"ok":true,"result":result});
            }
            let now = now();
            if !id.is_null() {
                if let Some((_, answer)) = brain.write_answers.iter().find(|(key, _)| key == &id) {
                    return answer.clone();
                }
            }
            let write = match turnbook_core::writes::call(&mut brain, name, &args, &now) {
                turnbook_core::writes::Answer::Complete(found) => Some(json!({"id":id,"ok":true,"result":tools::result(found)})),
                turnbook_core::writes::Answer::Failed(_) => Some(json!({"id":id,"ok":true,"result":{"content":[{"type":"text","text":format!("Error executing tool {name}")}],"isError":true}})),
                turnbook_core::writes::Answer::Unsupported => None,
            };
            if let Some(answer) = write {
                if !id.is_null() {
                    brain.write_answers.push_back((id, answer.clone()));
                    if brain.write_answers.len() > 512 { brain.write_answers.pop_front(); }
                }
                return answer;
            }
            let found = tools::call(&brain.db, name, &args)
                .or_else(|| turnbook_core::recall::call(&mut brain, name, &args, &now));
            match found {
                Some(found) => json!({"id": id, "ok": true, "result": tools::result(found)}),
                None => json!({"id": id, "ok": false, "error": "unsupported_tool"}),
            }
        }
        Some("rules") => json!({"id": id, "ok": true, "text": session::user_rules(&brain.db)}),
        Some("session") => {
            json!({"id": id, "ok": true, "text": session::left_off(&brain.db, &request["event"])})
        }
        _ => json!({"id": id, "ok": false, "error": "unknown_op"}),
    }
}

fn serve(stream: TcpStream, token: Arc<Vec<u8>>, brain: Arc<Mutex<Brain>>,
         sharing_scope: Arc<Option<turnbook_core::sharing_folder::Scope>>) {
    core_wire::serve(stream, &token, |request| {
        core_wire::dispatch(sharing_scope.as_ref().as_ref(), request, |normal| handle(&brain, normal))
    });
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(selected)=arg(&args,"--turnbook-home"){
        let absolute=std::path::absolute(selected).unwrap_or_else(|e|{eprintln!("{e}");std::process::exit(2)});
        std::env::set_var("TURNBOOK_HOME",absolute);
    }
    if let Some(selected)=arg(&args,"--folder"){
        let result=(||->Result<Value,String>{
            let path=std::path::absolute(&selected).map_err(|e|e.to_string())?;
            let folder=turnbook_core::sharing_native::Folder::new(&path);
            let supplied=if args.iter().any(|s|s=="--folder-password-stdin"){
                let mut input=String::new();std::io::stdin().read_line(&mut input).map_err(|e|e.to_string())?;
                Some(input.trim_end_matches(['\r','\n']).to_string())
            }else{None};
            let password=folder.lock_folder(supplied.as_deref())?;
            turnbook_core::sharing_native::save(&json!({"memory_folder":path}))?;
            let db=home().join("development.sqlite");turnbook_core::bootstrap::schema(&db)?;
            let imported=turnbook_core::sharing_service::Sharing::new(&db,&json!({})).pull()?;
            let mut out=json!({"folder":path,"imported_from_other_devices":imported["imported"]});
            if let Some(password)=password{out["folder_password"]=json!(password);}
            Ok(out)
        })();
        match result{Ok(v)=>println!("{v}"),Err(e)=>{eprintln!("{e}");std::process::exit(1)}}
        return;
    }
    if let Some(result) = turnbook_core::bootstrap::cli(&args) {
        match result {
            Ok(v) => println!("{v}"),
            Err(e) => { eprintln!("turnbook-brain: {e}"); std::process::exit(1); }
        }
        return;
    }
    if let Some(result) = turnbook_core::service::cli(&args) {
        match result {
            Ok(v) => println!("{v}"),
            Err(e) => { eprintln!("turnbook-brain: {e}"); std::process::exit(1); }
        }
        return;
    }
    let fail = |e: String| -> ! { eprintln!("turnbook-brain: {e}"); std::process::exit(1) };
    let db=arg(&args,"--db").unwrap_or_else(||home().join("development.sqlite").to_string_lossy().into_owned());
    let model=arg(&args,"--model").map(|s|turnbook_core::bootstrap::preset(&s))
        .unwrap_or_else(turnbook_core::bootstrap::chosen_model);
    turnbook_core::bootstrap::schema(Path::new(&db)).unwrap_or_else(|e|fail(e));
    let (tokenizer,onnx)=match(arg(&args,"--tokenizer"),arg(&args,"--onnx")){
        (Some(t),Some(o))=>(t,o),
        (None,None)=>{
            let(t,o)=turnbook_core::bootstrap::model_paths(&model).unwrap_or_else(|e|fail(e));
            (t.to_string_lossy().into_owned(),o.to_string_lossy().into_owned())
        },
        _=>fail("TOKENIZER_AND_ONNX_REQUIRED_TOGETHER".into())
    };
    let runtime=turnbook_core::ort_runtime::locate().unwrap_or_else(|e|fail(e));
    std::env::set_var("ORT_DYLIB_PATH",runtime);
    // Startup authority comes from the trusted supervisor, never from a request's root.
    // Invalid/missing scopes, including Windows's unproven atomic scope, stay disabled.
    let sharing_scope = Arc::new(arg(&args, "--sharing-read-root").and_then(|root| {
        turnbook_core::sharing_folder::Scope::new(Path::new(&db), Path::new(&root)).ok()
    }));
    let embedder = Embedder::load(&tokenizer, &onnx, &model).unwrap_or_else(|e| {
        eprintln!("turnbook-brain: model: {e}");
        std::process::exit(1)
    });
    let folder=arg(&args,"--librarian").map(PathBuf::from)
        .unwrap_or_else(turnbook_core::librarian_assets::folder);
    let mut brain = Brain::open(Path::new(&db), &model, embedder, None).unwrap_or_else(|e| {
        eprintln!("turnbook-brain: store: {e}");
        std::process::exit(1)
    });
    brain.librarian=Resident::new(folder.clone(),2);
    // A ready endpoint must answer the first hook within its deadline too: the model is
    // loaded above, but uncached passages can still take longer than three seconds.
    brain.warm_turns();
    let brain = Arc::new(Mutex::new(brain));
    turnbook_core::metadata::start(brain.clone(),PathBuf::from(&db));
    turnbook_core::librarian_units::start(brain.clone(),PathBuf::from(&db),folder);
    let listener = TcpListener::bind("127.0.0.1:0").expect("a local port");
    let token = random_hex(32);
    let port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
    let published = publish(port, &token).expect("core.json");
    // the parent's pipe: closed means the capture service is gone, and so is this
    std::thread::spawn(move || {
        let mut sink = [0u8; 64];
        let mut stdin = std::io::stdin();
        while matches!(stdin.read(&mut sink), Ok(n) if n > 0) {}
        let _ = std::fs::remove_file(&published);
        std::process::exit(0);
    });
    let token = Arc::new(hex::decode(&token).unwrap());
    for stream in listener.incoming().flatten() {
        let (token, brain, sharing_scope) = (token.clone(), brain.clone(), sharing_scope.clone());
        std::thread::spawn(move || serve(stream, token, brain, sharing_scope));
    }
}
