//! Live schemas/rules and coalesced background indexing for native writes.
use rusqlite::Connection;
use serde_json::{json,Value};
use std::path::Path;
use std::sync::{atomic::{AtomicBool,Ordering},Arc,Mutex};
static DUE:AtomicBool=AtomicBool::new(true);
static ACTIVE:AtomicBool=AtomicBool::new(false);
pub fn changed(){DUE.store(true,Ordering::Release);}
pub fn busy()->bool{ACTIVE.load(Ordering::Acquire)||DUE.load(Ordering::Acquire)}
pub fn snapshot(db:&Connection,captured:bool)->Value {
    let all:Value=serde_json::from_str(include_str!("../../tools.json")).unwrap();
    let mut result=all[if captured{"captured"}else{"proactive"}].clone();
    let commands:Value=serde_json::from_str(include_str!("../assets/agent-commands.json")).unwrap();
    let found=commands.as_object().unwrap().iter().filter(|(name,_)|crate::installer::which(name).is_some())
        .map(|(_,v)|v.as_str().unwrap()).collect::<Vec<_>>();
    if !found.is_empty(){
        let note=include_str!("../assets/other-agents.txt").replace("\r\n","\n").trim_end_matches('\n').replace("__COMMANDS__",&found.join("; "));
        result["instructions"]=json!(format!("{}{note}",result["instructions"].as_str().unwrap_or("")));
    }
    let rules=crate::session::user_rules(db);
    if !rules.is_empty(){
        result["instructions"]=json!(format!("{rules}\n\n{}",result["instructions"].as_str().unwrap_or("")));
        for tool in result["tools"].as_array_mut().unwrap(){
            if ["brain_context","brain_work_status"].contains(&tool["name"].as_str().unwrap_or("")){
                tool["description"]=json!(format!("{}\n{rules}",tool["description"].as_str().unwrap_or("").trim_end()));
            }
        }
    }
    result
}
pub fn publish(db:&Connection,path:&Path)->Result<(),String>{
    let both=json!({"captured":snapshot(db,true),"proactive":snapshot(db,false)});
    let file=crate::writes::home().join("brain-meta.json");
    let _lock=crate::sharing_native::lock(&file.with_extension("lock"))?;
    let mut old=std::fs::read(&file).ok().and_then(|v|serde_json::from_slice::<Value>(&v).ok()).filter(Value::is_object).unwrap_or(json!({}));
    old.as_object_mut().unwrap().retain(|k,_|k.starts_with("db:"));
    let absolute=std::fs::canonicalize(path).unwrap_or_else(|_|path.into());
    // std::path::absolute matches pathlib.resolve's spelling on Windows (no \\?\ prefix).
    let absolute=absolute.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    old[format!("db:{absolute}")]=both.clone();old["db:"]=both;
    crate::sharing_native::atomic(&file,&serde_json::to_vec(&old).map_err(|e|e.to_string())?)
}
fn work(brain:&Arc<Mutex<crate::packet::Brain>>,path:&Path)->Result<(),String>{
    let db=Connection::open(path).map_err(|e|e.to_string())?;
    db.busy_timeout(std::time::Duration::from_secs(30)).map_err(|e|e.to_string())?;
    db.execute_batch("PRAGMA foreign_keys=ON;PRAGMA secure_delete=ON;").map_err(|e|e.to_string())?;
    let synced=crate::capture_index::sync(&db,&crate::capture_loop::now(),200)?;
    if synced["indexed_total"].as_u64().unwrap_or(0)>=200 {changed();}
    let model=brain.lock().unwrap_or_else(|p|p.into_inner()).model.clone();
    let dir=crate::meaning::cache_dir(path,&model);
    let cache=crate::meaning::Cache::load(&dir).ok();
    let generation=std::fs::read(dir.join("index.json")).ok().and_then(|v|serde_json::from_slice::<Value>(&v).ok())
        .and_then(|v|v["generation"].as_u64()).unwrap_or(0);
    let mut q=db.prepare("SELECT f.text FROM associative_engrams_fts f JOIN associative_engrams e ON e.engram_id=f.engram_id ORDER BY e.revision DESC LIMIT 200").map_err(|e|e.to_string())?;
    let texts=q.query_map([],|r|r.get::<_,String>(0)).map_err(|e|e.to_string())?
        .filter_map(Result::ok).map(|s|crate::meaning::py_strip(&s.chars().take(500).collect::<String>()).to_string())
        .filter(|s|!s.is_empty()&&cache.as_ref().and_then(|c|c.get(&crate::meaning::key(&model,s))).is_none())
        .collect::<Vec<_>>();
    let mut seen=std::collections::HashSet::new();
    let texts=texts.into_iter().filter(|s|seen.insert(s.clone())).collect::<Vec<_>>();
    for batch in texts.chunks(4){
        let refs=batch.iter().map(String::as_str).collect::<Vec<_>>();
        let vectors=brain.lock().unwrap_or_else(|p|p.into_inner()).embedder.encode(&refs,false)?;
        let rows=batch.iter().zip(vectors).map(|(t,v)|(crate::meaning::key(&model,t),v)).collect::<Vec<_>>();
        crate::capture_cache::save(&dir,&model,generation,&rows)?;
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    publish(&db,path)
}
pub fn reindex(brain:&mut crate::packet::Brain,path:&Path)->Result<Value,String>{
    let db=Connection::open(path).map_err(|e|e.to_string())?;
    db.busy_timeout(std::time::Duration::from_secs(30)).map_err(|e|e.to_string())?;
    let synced=crate::capture_index::sync(&db,&crate::capture_loop::now(),1000)?;
    let model=brain.model.clone();let dir=crate::meaning::cache_dir(path,&model);
    let cache=crate::meaning::Cache::load(&dir).ok();
    let generation=std::fs::read(dir.join("index.json")).ok().and_then(|v|serde_json::from_slice::<Value>(&v).ok())
        .and_then(|v|v["generation"].as_u64()).unwrap_or(0);
    let mut q=db.prepare("SELECT f.text FROM associative_engrams_fts f JOIN associative_engrams e ON e.engram_id=f.engram_id ORDER BY e.revision DESC LIMIT 1000").map_err(|e|e.to_string())?;
    let mut seen=std::collections::HashSet::new();
    let texts=q.query_map([],|r|r.get::<_,String>(0)).map_err(|e|e.to_string())?
        .filter_map(Result::ok).map(|s|crate::meaning::py_strip(&s.chars().take(500).collect::<String>()).to_string())
        .filter(|s|!s.is_empty()&&seen.insert(s.clone())&&cache.as_ref().and_then(|c|c.get(&crate::meaning::key(&model,s))).is_none())
        .collect::<Vec<_>>();
    for batch in texts.chunks(4){
        let refs=batch.iter().map(String::as_str).collect::<Vec<_>>();
        let vectors=brain.embedder.encode(&refs,false)?;
        let rows=batch.iter().zip(vectors).map(|(t,v)|(crate::meaning::key(&model,t),v)).collect::<Vec<_>>();
        crate::capture_cache::save(&dir,&model,generation,&rows)?;
    }
    Ok(json!({"synced":synced,"vectors_warmed":texts.len(),"store":path}))
}
pub fn start(brain:Arc<Mutex<crate::packet::Brain>>,path:std::path::PathBuf){
    std::thread::spawn(move||{
        let mut last=std::time::Instant::now();
        loop {
            if DUE.load(Ordering::Acquire){
                ACTIVE.store(true,Ordering::Release);
                if DUE.swap(false,Ordering::AcqRel){let _=work(&brain,&path);last=std::time::Instant::now();}
                ACTIVE.store(false,Ordering::Release);
            }
            if last.elapsed().as_secs()>=60 {changed();}
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });
}
pub fn folder(_db:&Connection,path:&Path,args:&Value)->Value{
    let s=|key:&str|args[key].as_str().unwrap_or("");
    if s("path").starts_with("gmt1."){return crate::projects::checkpoint_tool(&json!({"action":"join_team","code":s("path").trim()}),false);}
    if ["path","export_to","import_from"].iter().any(|k|!s(k).is_empty())||args["share_existing"]==true{
        if ["path","export_to","import_from","project"].iter().any(|k|s(k).chars().any(|c|"\"'`$;&|<>%^!\r\n\0".contains(c))){
            return json!({"status":"REFUSED","reason":"UNSAFE_PATH_CHARACTERS","note":"The path holds characters a terminal would treat as commands. Ask the user for the folder or file name again."});
        }
        let mut commands=vec![];
        if !s("path").is_empty()||args["share_existing"]==true{
            commands.push(format!("turnbook folder{}{}",if s("path").is_empty(){String::new()}else{format!(" \"{}\"",s("path").trim())},if args["share_existing"]==true{" --share-existing"}else{""}));
        }
        if !s("export_to").is_empty(){commands.push(format!("turnbook export \"{}\"{}",s("export_to"),if s("project").is_empty(){String::new()}else{format!(" --project \"{}\"",s("project"))}));}
        if !s("import_from").is_empty(){commands.push(format!("turnbook import \"{}\"",s("import_from")));}
        return json!({"status":"RUN_IN_TERMINAL","command":commands.join("\n"),"note":"For the user's safety this is not done from a chat: show them this command to run in a terminal (PowerShell or Terminal). It prints the result there."});
    }
    if args["reindex"]==true{
        let writer=Connection::open(path).ok();
        let synced=writer.and_then(|db|crate::capture_index::sync(&db,&crate::capture_loop::now(),1000).ok()).unwrap_or(Value::Null);changed();
        return json!({"synced":synced,"vectors_warmed":0,"store":path});
    }
    let shared=std::env::var("TURNBOOK_FOLDER").ok().filter(|s|!s.is_empty()).or_else(||crate::sharing_native::config()["memory_folder"].as_str().map(str::to_string));
    let Some(shared)=shared else{return json!({"folder":null,"this_device":crate::sharing_native::device_name(),"note":"No brain folder yet: memory stays on this PC. Ask the user which folder to use (a synced one shares it across PCs)."});};
    let sharing=crate::sharing_service::Sharing::new(path,&json!({}));
    let folder=crate::sharing_native::Folder::new(Path::new(&shared));
    let database=shared=="local"||shared.starts_with("gm1.")||shared.starts_with("postgres://")||shared.starts_with("postgresql://");
    if !database&&Path::new(&shared).join("sealed.json").exists()&&folder.key().is_none(){
        return json!({"folder":shared,"this_device":crate::sharing_native::device_name(),"status":"FOLDER_PASSWORD_NEEDED","note":format!("The folder is sealed and this PC has no password for it, so it neither reads nor writes there (turns wait on this PC). Ask the user to run `turnbook folder \"{shared}\"` in a terminal.")});
    }
    let pulled=match sharing.pull(){Ok(v)=>v,Err(_)=>return Value::Null};
    let mut devices=std::fs::read_dir(Path::new(&shared).join("log")).into_iter().flatten().flatten()
        .filter(|e|e.path().extension().map_or(false,|s|s=="jsonl"))
        .filter_map(|e|e.path().file_stem().map(|s|s.to_string_lossy().into_owned())).collect::<Vec<_>>();devices.sort();
    let mut displayed=shared.clone();
    if database{
        let uri=if shared=="local"{crate::sharing_pg::local()}else if shared.starts_with("gm1."){crate::sharing_pg::joined(&shared)}else{Ok(shared)};
        let Ok(uri)=uri else{return Value::Null};
        displayed=if uri.contains("@127.0.0.1:"){"this PC's Postgres".into()}else{format!("Postgres on {}",uri.rsplit('@').next().unwrap_or("").split('/').next().unwrap_or(""))};
        let rows=crate::sharing_pg::Hub::configured(&uri).and_then(|mut h|h.execute("SELECT DISTINCT device FROM sharing ORDER BY device",&[]));
        devices=match rows{Ok(rows)=>rows.into_iter().filter_map(|r|r.first().cloned().flatten()).collect(),Err(_)=>return Value::Null};
    }
    json!({"folder":displayed,"this_device":crate::sharing_native::device_name(),"devices":devices,
        "imported_from_other_devices":pulled["imported"],"existing_memories_shared":"not shared; ask the user before setting share_existing=true"})
}
