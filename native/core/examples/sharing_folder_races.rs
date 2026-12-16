//! DRAFT deterministic OS interleavings, using the actual planner's Probe seam.
//! Emits one JSON status per case; skip != tested. No models, polling, sleeps or Cargo invocation.
use serde_json::{json, Value};
use sha2::{Digest,Sha256};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc,Mutex};
use turnbook_core::{core_wire,sharing_folder::{self,Probe,Scope,Stage}};

struct Fixture { parent: PathBuf, root: PathBuf, db: PathBuf }
impl Fixture {
    fn new() -> Self {
        let parent=std::env::temp_dir().join(format!("turnbook-folder-race-{}",core_wire::random_hex(8)));
        let root=parent.join("shared");
        fs::create_dir_all(root.join("log")).unwrap();
        let db=parent.join("fixture.sqlite");
        fs::write(&db,b"fixture-only").unwrap();
        Self{parent,root,db}
    }
    fn leaf(&self)->PathBuf {self.root.join("log/a.jsonl")}
    fn request(&self)->Value {json!({"id":"race","op":"sharing_folder_plan",
        "db":self.db,"root":self.root,"batch_bytes":8<<20,"mark_bytes":4096,
        "files":[{"source":"a.jsonl","offset":0,"mark":null}]})}
}
impl Drop for Fixture {
    fn drop(&mut self) {
        assert!(self.parent.parent()==Some(std::env::temp_dir().as_path()));
        assert!(self.parent.file_name().unwrap().to_string_lossy().starts_with("turnbook-folder-race-"));
        let _=fs::remove_dir_all(&self.parent);
    }
}
struct Once { stage: Stage, action: Mutex<Option<Box<dyn FnOnce()+Send>>> }
impl Probe for Once {
    fn hit(&self,stage:Stage,_:&str) {
        if stage==self.stage {
            let action=self.action.lock().unwrap().take();
            if let Some(action)=action {action();}
        }
    }
}
fn probe(stage:Stage,action:impl FnOnce()+Send+'static)->Arc<dyn Probe> {
    Arc::new(Once{stage,action:Mutex::new(Some(Box::new(action)))})
}
fn assert_chunk(reply:Value,raw:&[u8],mark_raw:&[u8],end:u64,more:bool) {
    assert_eq!(reply["ok"],true,"{reply}");
    assert_eq!(reply["plan"],json!({"chunks":[{"source":"a.jsonl","raw_hex":hex::encode(raw),
        "end":end,"mark":hex::encode(Sha256::digest(mark_raw))}],"more":more}));
}
fn emit(name:&str,status:&str,reason:Option<String>) {
    println!("{}",json!({"case":name,"status":status,"platform":std::env::consts::OS,"reason":reason,
        "windows_production_disabled":cfg!(windows),"route":"trusted_direct_fixture_not_network_capability"}));
}
fn run(name:&str,case:impl FnOnce()->Option<String>) {
    let skipped=case();
    emit(name,if skipped.is_some(){"skipped"}else{"tested"},skipped);
}
fn mutate_bytes(stage:Stage,initial:&[u8],replacement:&[u8],expected:&[u8],mark:&[u8],more:bool) {
    let f=Fixture::new();
    fs::write(f.leaf(),initial).unwrap();
    let leaf=f.leaf(); let bytes=replacement.to_vec();
    let scope=Scope::with_probe(&f.db,&f.root,probe(stage,move||fs::write(leaf,bytes).unwrap())).unwrap();
    assert_chunk(sharing_folder::answer(Some(&scope),&f.request()),expected,mark,expected.len() as u64,more);
}
fn rejected(reply:Value) {assert_eq!(reply["ok"],false,"{reply}");assert!(reply.get("plan").is_none());}
fn mutation_skip(error:std::io::Error)->Option<String> {
    if cfg!(windows)&&matches!(error.raw_os_error(),Some(5|32)) {
        Some(format!("OS refused fixture rename (5=access/ACL/OS restriction, 32=sharing violation): \
            {error}; mutation did NOT occur, so this is NOT object-identity or race evidence"))
    } else {panic!("fixture mutation failed: {error}")}
}

#[cfg(windows)]
fn windows_named_identity_cases() {
    use sharing_folder::windows_identity::{identity,open_metadata,same_named_object};
    // Actual Scope::new is deliberately fail-closed, independent of OS/FS/ACL success.
    run("windows-production-authority-disabled",||{
        let f=Fixture::new();fs::write(f.leaf(),b"synthetic\n").unwrap();
        match Scope::new(&f.db,&f.root) {
            Err(sharing_folder::Failure::Unsupported("windows_atomic_scope_unproven"))=>{},
            _=>panic!("production Windows authority unexpectedly enabled"),
        }
        // Even nonexistent inputs must return policy refusal, not perform a pathname lookup.
        match Scope::new(&f.parent.join("missing.sqlite"),&f.parent.join("missing-root")) {
            Err(sharing_folder::Failure::Unsupported("windows_atomic_scope_unproven"))=>{},
            _=>panic!("Windows disabled constructor performed scope filesystem work"),
        }
        let reply=sharing_folder::answer(None,&f.request());
        assert_eq!(reply["error"],"sharing_read_scope_unavailable");rejected(reply);None
    });
    for kind in ["root","log","leaf"] {
        run(&format!("windows-volume-file-id-rename-recreate-retain-{kind}"),||{
            let f=Fixture::new();fs::write(f.leaf(),b"original\n").unwrap();
            let path=match kind {"root"=>f.root.clone(),"log"=>f.root.join("log"),_=>f.leaf()};
            let directory=kind!="leaf";
            let held=match open_metadata(&path,directory) {
                Ok(file)=>file,
                Err(error)=>return Some(format!("Windows identity precondition unavailable (not an identity proof): {error:?}")),
            };
            let startup=identity(&held,directory).unwrap();
            same_named_object(&path,&held,directory).unwrap();
            let moved=f.parent.join(format!("retained-{kind}"));
            if let Err(error)=fs::rename(&path,&moved) {return mutation_skip(error);}
            if directory {
                fs::create_dir(&path).unwrap();
                let leaf=if kind=="root" {
                    fs::create_dir(path.join("log")).unwrap();path.join("log/a.jsonl")
                }else{path.join("a.jsonl")};
                fs::write(leaf,b"replaced\n").unwrap();
            } else {fs::write(&path,b"replaced\n").unwrap();}
            // Both objects exist simultaneously: no delete/reuse assumption can hide a mismatch.
            assert_eq!(identity(&held,directory).unwrap(),startup,"original handle identity changed");
            same_named_object(&moved,&held,directory).unwrap();
            let recreated=open_metadata(&path,directory).unwrap();
            assert_ne!(identity(&recreated,directory).unwrap(),startup,"recreated name reused live object identity");
            assert!(same_named_object(&path,&held,directory).is_err(),"string equality accepted a different object");
            None
        });
    }
    run("windows-leaf-open-reparse-point-rejects-link",||{
        let f=Fixture::new();let outside=f.parent.join("outside.jsonl");
        fs::write(&outside,b"synthetic-only\n").unwrap();
        if let Err(error)=std::os::windows::fs::symlink_file(&outside,f.leaf()) {
            if error.kind()==std::io::ErrorKind::PermissionDenied || error.raw_os_error()==Some(1314) {
                return Some(format!("Windows refused symlink setup; interleaving NOT tested: {error}"));
            }
            panic!("symlink setup failed: {error}");
        }
        assert!(open_metadata(&f.leaf(),false).is_err(),"reparse leaf accepted");None
    });
}

fn main() {
    #[cfg(windows)]
    {
        windows_named_identity_cases();
        // Candidate checks have no network production capability. These direct fixtures can
        // inspect them without weakening the production constructor or adding a runtime knob.
        let f=Fixture::new();
        if let Err(error)=Scope::with_probe(&f.db,&f.root,probe(Stage::AfterPlan,||{})) {
            emit("windows-candidate-planner-probes","skipped",Some(format!(
                "required API/filesystem/attribute access unavailable: {error:?}; no native parity claim")));
            return;
        }
    }
    run("append-between-stat-open",||{
        mutate_bytes(Stage::AfterStat,b"a\n",b"a\nb\n",b"a\nb\n",b"a\nb\n",false);None
    });
    run("truncate-between-stat-open",||{
        mutate_bytes(Stage::AfterStat,b"a\nb\n",b"x\n",b"x\n",b"x\n",true);None
    });
    run("truncate-before-read",||{
        mutate_bytes(Stage::BeforeRead,b"a\nb\n",b"x\n",b"x\n",b"x\n",true);None
    });
    run("truncate-between-read-mark",||{
        mutate_bytes(Stage::AfterRead,b"a\nb\n",b"x\n",b"a\nb\n",b"x\n",false);None
    });
    run("replace-between-stat-open",||{
        let f=Fixture::new();fs::write(f.leaf(),b"a\n").unwrap();
        let leaf=f.leaf();let old=f.parent.join("old.jsonl");
        let scope=Scope::with_probe(&f.db,&f.root,probe(Stage::AfterStat,move||{
            fs::rename(&leaf,old).unwrap();fs::write(leaf,b"b\n").unwrap();
        })).unwrap();
        assert_chunk(sharing_folder::answer(Some(&scope),&f.request()),b"b\n",b"b\n",2,false);None
    });
    run("replace-after-open-retains-file-handle",||{
        let f=Fixture::new();fs::write(f.leaf(),b"a\n").unwrap();
        let leaf=f.leaf();let old=f.parent.join("old.jsonl");
        let error=Arc::new(Mutex::new(None));let capture=error.clone();
        let scope=Scope::with_probe(&f.db,&f.root,probe(Stage::AfterOpen,move||{
            if let Err(e)=fs::rename(&leaf,old) {*capture.lock().unwrap()=Some(e);return;}
            fs::write(leaf,b"b\n").unwrap();
        })).unwrap();
        let reply=sharing_folder::answer(Some(&scope),&f.request());
        if let Some(error)=error.lock().unwrap().take() {
            if cfg!(windows)&&matches!(error.raw_os_error(),Some(5|32)) {
                return Some(format!("Windows fixture cannot rename this open handle: {error}"));
            }
            panic!("fixture mutation failed: {error}");
        }
        assert_chunk(reply,b"a\n",b"a\n",2,false);None
    });
    run("remove-between-stat-open",||{
        let f=Fixture::new();fs::write(f.leaf(),b"a\n").unwrap();let leaf=f.leaf();
        let scope=Scope::with_probe(&f.db,&f.root,probe(Stage::AfterStat,move||fs::remove_file(leaf).unwrap())).unwrap();
        let reply=sharing_folder::answer(Some(&scope),&f.request());
        assert_eq!(reply["error"],"reference_io_required");rejected(reply);None
    });
    for stage in [Stage::RootCanonical,Stage::BeforeLogOpen,Stage::AfterLogOpen] {
        run(&format!("startup-scope-{stage:?}"),||{
            let f=Fixture::new();let old=f.parent.join("moved");let root=f.root.clone();
            let error=Arc::new(Mutex::new(None));let capture=error.clone();
            let result=Scope::with_probe(&f.db,&f.root,probe(stage,move||{
                if let Err(e)=fs::rename(&root,old) {*capture.lock().unwrap()=Some(e);return;}
                fs::create_dir_all(root.join("log")).unwrap();
            }));
            if let Some(error)=error.lock().unwrap().take() {return mutation_skip(error);}
            assert!(result.is_err(),"changed startup authority unexpectedly accepted");None
        });
    }
    for stage in [Stage::AfterStat,Stage::AfterRead,Stage::AfterPlan] {
        run(&format!("renamed-log-anchor-{stage:?}"),||{
            let f=Fixture::new();fs::write(f.leaf(),b"a\n").unwrap();
            let log=f.root.join("log");let old=f.parent.join("moved-log");
            let error=Arc::new(Mutex::new(None));let capture=error.clone();
            let scope=Scope::with_probe(&f.db,&f.root,probe(stage,move||{
                if let Err(e)=fs::rename(&log,old) {*capture.lock().unwrap()=Some(e);return;}
                fs::create_dir(&log).unwrap();
                fs::write(log.join("a.jsonl"),b"foreign\n").unwrap();
            })).unwrap();
            let reply=sharing_folder::answer(Some(&scope),&f.request());
            if let Some(error)=error.lock().unwrap().take() {return mutation_skip(error);}
            rejected(reply);None
        });
    }
    run("symlink-leaf-outside-authorized-log",||{
        let f=Fixture::new();let outside=f.parent.join("outside.jsonl");
        fs::write(&outside,b"synthetic-private\n").unwrap();
        #[cfg(unix)] let result=std::os::unix::fs::symlink(&outside,f.leaf());
        #[cfg(windows)] let result=std::os::windows::fs::symlink_file(&outside,f.leaf());
        #[cfg(not(any(unix,windows)))] return Some("symlink API unavailable on this OS".into());
        #[cfg(any(unix,windows))] {
            if let Err(error)=result {
                if error.kind()==std::io::ErrorKind::PermissionDenied || error.raw_os_error()==Some(1314) {
                    return Some(format!("OS refused fixture symlink creation: {error}"));
                }
                panic!("symlink setup failed: {error}");
            }
            let scope=Scope::with_probe(&f.db,&f.root,probe(Stage::AfterPlan,||{})).unwrap();
            rejected(sharing_folder::answer(Some(&scope),&f.request()));None
        }
    });
    run("read-only-plan",||{
        let f=Fixture::new();fs::write(f.leaf(),b"a\n").unwrap();
        let scope=Scope::with_probe(&f.db,&f.root,probe(Stage::AfterPlan,||{})).unwrap();
        let before=(fs::read(&f.db).unwrap(),fs::read(f.leaf()).unwrap());
        assert_chunk(sharing_folder::answer(Some(&scope),&f.request()),b"a\n",b"a\n",2,false);
        assert_eq!(before,(fs::read(&f.db).unwrap(),fs::read(f.leaf()).unwrap()));None
    });
}
