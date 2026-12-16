//! Model-free runtime layout/archive fixture; not an IPC endpoint.
use serde_json::{json,Value};
use std::{io::{self,BufRead},path::Path};
fn main(){for line in io::stdin().lock().lines(){let r:Value=serde_json::from_str(&line.unwrap()).unwrap();let answer=match r["op"].as_str().unwrap(){
    "programs"=>turnbook_core::runtime::postgres_bin().map(|p|json!(p.to_string_lossy())),
    "library"=>Ok(json!(turnbook_core::sharing_pg::library().to_string_lossy())),
    "extract"=>turnbook_core::runtime::extract_zip(Path::new(r["archive"].as_str().unwrap()),Path::new(r["out"].as_str().unwrap())).map(|_|json!({})),
    _=>Err("unsupported fixture".into()),
};println!("{}",match answer{Ok(v)=>json!({"ok":true,"result":v}),Err(e)=>json!({"ok":false,"error":e})});}}
