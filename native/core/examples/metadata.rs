use serde_json::{json,Value};
use std::io::{BufRead,Write};
fn main(){
    for line in std::io::stdin().lock().lines().map_while(Result::ok){
        let request:Value=serde_json::from_str(&line).unwrap();
        let path=std::path::Path::new(request["db"].as_str().unwrap());
        turnbook_core::bootstrap::schema(path).unwrap();
        let db=rusqlite::Connection::open(path).unwrap();
        let result=match request["op"].as_str().unwrap_or(""){
            "meta"=>turnbook_core::metadata::snapshot(&db,request["captured"]==true),
            "publish"=>{turnbook_core::metadata::publish(&db,path).unwrap();json!({"ok":true})},
            "index"=>turnbook_core::capture_index::sync(&db,request["now"].as_str().unwrap(),200).unwrap(),
            "folder"=>turnbook_core::metadata::folder(&db,path,&request["args"]),
            "code_activity"=>turnbook_core::code_activity::call(&db,&request["args"]),
            _=>panic!("unknown operation")
        };
        println!("{result}");std::io::stdout().flush().unwrap();
    }
}
