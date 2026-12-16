//! Store and model preparation without importing an interpreter or its packages.
use serde_json::{json, Value};
use sha2::{Digest,Sha256};
use std::path::{Path,PathBuf};
type Run<T> = Result<T,String>;
pub const GEMMA: &str = "onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx";
pub const MULTILINGUAL: &str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2@onnx/model_quint8_avx2.onnx";
fn err(e:impl std::fmt::Display)->String{e.to_string()}
fn beside(tokenizer:PathBuf,graph:PathBuf,split:bool)->Run<(PathBuf,PathBuf)>{
    if !split || !std::fs::symlink_metadata(&graph).map_err(err)?.file_type().is_symlink(){return Ok((tokenizer,graph));}
    // ORT resolves the graph symlink before finding external tensors. Match Python's
    // _beside: put real links/copies of the graph and weights next to each other.
    let folder=crate::writes::home().join("models").join(format!("split-{}",&hex::encode(Sha256::digest(graph.to_string_lossy().as_bytes()))[..16]));
    std::fs::create_dir_all(&folder).map_err(err)?;
    let _lock=crate::sharing_native::lock(&folder.join("prepare.lock"))?;
    let name=graph.file_name().ok_or("MODEL_FILENAME")?.to_string_lossy().into_owned();
    for (source,target) in [(graph.clone(),folder.join(&name)),(PathBuf::from(format!("{}_data",graph.display())),folder.join(format!("{name}_data")))]{
        let source=std::fs::canonicalize(source).map_err(err)?;
        let size=source.metadata().map_err(err)?.len();
        if target.metadata().map_or(true,|m|m.len()!=size){
            if target.exists(){std::fs::remove_file(&target).map_err(err)?;}
            if std::fs::hard_link(&source,&target).is_err(){std::fs::copy(&source,&target).map_err(err)?;}
        }
    }
    Ok((tokenizer,folder.join(name)))
}
pub fn preset(s:&str)->String{match s{"gemma"|"english"=>GEMMA,"multilingual"=>MULTILINGUAL,_=>s}.into()}
pub fn existing_memory()->bool{
    let home=crate::writes::home();
    std::fs::read_dir(&home).into_iter().flatten().flatten().any(|p|p.file_name().to_string_lossy().contains(".semantic-embed-mpnet8."))
        ||home.join("development.sqlite").metadata().map_or(false,|m|m.len()>1_000_000)
}
pub fn chosen_model()->String{
    let selected=std::env::var("TURNBOOK_MODEL").ok().filter(|s|!s.trim().is_empty())
        .or_else(||std::fs::read_to_string(crate::writes::home().join("model.txt")).ok());
    preset(selected.as_deref().map(str::trim).unwrap_or(if existing_memory(){"multilingual"}else{"gemma"}))
}
pub fn migrating()->bool{
    std::env::var("TURNBOOK_MODEL").unwrap_or_default().trim().is_empty()
        &&!crate::writes::home().join("model.txt").exists()&&existing_memory()
}
pub fn schema(path:&Path)->Run<()> {
    let db=crate::capture_writer::open(path)?;
    drop(db);
    let db=crate::sharing_native::open_store(path)?;
    db.execute_batch("CREATE TABLE IF NOT EXISTS forgotten_ids(id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS work_items(workspace TEXT NOT NULL,task_id TEXT NOT NULL,
        revision INTEGER NOT NULL,packet TEXT NOT NULL,is_open INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL DEFAULT '',PRIMARY KEY(workspace,task_id));").map_err(err)?;
    db.execute_batch("BEGIN IMMEDIATE;").map_err(err)?;
    let mut upgraded=false;
    for (name,definition) in [("is_open","INTEGER NOT NULL DEFAULT 0"),("updated_at","TEXT NOT NULL DEFAULT ''")] {
        let mut q=db.prepare("PRAGMA table_info(work_items)").map_err(err)?;
        let names=q.query_map([],|r|r.get::<_,String>(1)).map_err(err)?.collect::<Result<Vec<_>,_>>().map_err(err)?;
        if !names.iter().any(|n|n==name){
            db.execute_batch(&format!("ALTER TABLE work_items ADD COLUMN {name} {definition};")).map_err(err)?;
            upgraded=true;
        }
    }
    if upgraded {db.execute_batch("UPDATE work_items SET is_open=json_extract(packet,'$.state') IN ('ACTIVE','READY','PAUSED'),updated_at=COALESCE(json_extract(packet,'$.updated_at'),'');").map_err(err)?;}
    db.execute_batch("CREATE INDEX IF NOT EXISTS work_items_queue ON work_items(workspace,is_open DESC,updated_at DESC,task_id);").map_err(err)?;
    db.execute_batch("COMMIT;").map_err(err)?;
    Ok(())
}
pub fn download(url:&str,path:&Path)->Run<()> {
    std::fs::create_dir_all(path.parent().ok_or("DOWNLOAD_PARENT")?).map_err(err)?;
    let temporary=path.with_extension(format!("partial-{}",crate::core_wire::random_hex(8)));
    let result=(||{
        let mut c=std::process::Command::new(if cfg!(windows){"curl.exe"}else{"curl"});
        c.args(["--fail","--location","--silent","--show-error","--retry","2","--max-time","1800","--output"])
            .arg(&temporary).arg(url).stdin(std::process::Stdio::null());
        #[cfg(windows)]{use std::os::windows::process::CommandExt;c.creation_flags(0x08000000|0x00004000);}
        if !c.status().map_err(err)?.success(){return Err("MODEL_DOWNLOAD_FAILED".into());}
        if temporary.metadata().map_err(err)?.len()==0{return Err("EMPTY_DOWNLOAD".into());}
        std::fs::rename(&temporary,path).map_err(err)
    })();
    let _=std::fs::remove_file(temporary);result
}
pub fn model_paths(model:&str)->Run<(PathBuf,PathBuf)> {
    let (repo,file)=model.split_once('@').unwrap_or((model,"onnx/model.onnx"));
    let file=if file.is_empty(){"onnx/model.onnx"}else{file};
    if file.is_empty()||repo.split('/').count()!=2||repo.split('/').any(|s|s.is_empty()||s==".."||!s.chars().all(|c|c.is_ascii_alphanumeric()||"-_.".contains(c)))
        ||Path::new(file).components().any(|c|!matches!(c,std::path::Component::Normal(_)))||file.contains('\\') {
        return Err("INVALID_MODEL_NAME".into());
    }
    let own=crate::writes::home().join("huggingface");
    let hf=std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(||if own.is_dir(){own}else{
        PathBuf::from(std::env::var_os("USERPROFILE").or_else(||std::env::var_os("HOME")).unwrap_or_default()).join(".cache/huggingface")});
    let cache=std::env::var_os("HUGGINGFACE_HUB_CACHE").map(PathBuf::from).unwrap_or_else(||hf.join("hub"));
    let snapshots=cache.join(format!("models--{}",repo.replace('/',"--"))).join("snapshots");
    let root=crate::writes::home().join("models").join(&hex::encode(Sha256::digest(model.as_bytes()))[..16]);
    let mut roots=vec![root.clone()];
    if let Some(p)=std::env::var_os("TURNBOOK_MODEL_DIR"){roots.insert(0,PathBuf::from(p));}
    let mut cached=std::fs::read_dir(snapshots).into_iter().flatten().flatten().map(|e|e.path()).collect::<Vec<_>>();cached.sort();roots.extend(cached);
    let split=repo=="onnx-community/embeddinggemma-300m-ONNX";
    for root in roots {
        let tokenizer=root.join("tokenizer.json");let graph=root.join(file);
        if tokenizer.is_file()&&graph.is_file()&&(!split||root.join(format!("{file}_data")).is_file()){
            return beside(tokenizer,graph,split);
        }
    }
    std::fs::create_dir_all(&root).map_err(err)?;
    let _lock=crate::sharing_native::lock(&root.join("download.lock"))?;
    let base=std::env::var("TURNBOOK_MODEL_BASE_URL").ok().filter(|s|!s.trim().is_empty()).unwrap_or("https://huggingface.co".into());
    for name in ["tokenizer.json".to_string(),file.into()].into_iter().chain(split.then(||format!("{file}_data"))) {
        let path=root.join(&name);
        if !path.is_file(){download(&format!("{}/{repo}/resolve/main/{name}",base.trim_end_matches('/')),&path)?;}
    }
    Ok((root.join("tokenizer.json"),root.join(file)))
}
pub fn cli(args:&[String])->Option<Run<Value>> {
    if args.iter().any(|s|s=="--librarian-path") {
        return Some(crate::librarian_assets::prepare().map(|p| json!({"folder":p})));
    }
    if args.iter().any(|s|s=="--model-choice") {return Some(Ok(json!({"model":chosen_model(),"migrating":migrating()})));}
    if args.iter().any(|s|s=="--ort-path") {return Some(crate::ort_runtime::locate().map(|p|json!({"runtime":p})));}
    if let Some(i)=args.iter().position(|s|s=="--model-paths"){
        return Some(args.get(i+1).ok_or("MODEL_REQUIRED".into()).and_then(|name|{
            let model=preset(name);let(tokenizer,onnx)=model_paths(&model)?;Ok(json!({"model":model,"tokenizer":tokenizer,"onnx":onnx}))
        }));
    }
    let i=args.iter().position(|s|s=="--bootstrap-schema")?;
    Some(args.get(i+1).ok_or("DATABASE_REQUIRED".into()).and_then(|p|{schema(Path::new(p))?;Ok(json!({"status":"READY"}))}))
}
