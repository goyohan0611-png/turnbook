use serde_json::{json,Value};
use std::io::{BufRead,Write};
fn main(){
    for line in std::io::stdin().lock().lines().map_while(Result::ok){
        let request:Value=serde_json::from_str(&line).unwrap();
        let result=match request["op"].as_str().unwrap_or(""){
            "redact"=>match turnbook_core::redact::redact(request["text"].as_str().unwrap(),request["mask"]!=false,request["preserve_source"]==true){Some((text,count))=>json!({"text":text,"redaction_count":count}),None=>Value::Null},
            "packing"=>json!(turnbook_core::packing::older_from(&request["records"],request["me"].as_u64().unwrap() as u32,request["me"].as_u64().unwrap() as u32,request["since"].as_f64().unwrap())),
            "prepare"=>turnbook_core::capture::prepare(&request).unwrap_or(Value::Null),
            "cleanup"=>turnbook_core::capture::cleanup(&request).unwrap_or(Value::Null),
            _=>panic!("unknown operation")
        };
        println!("{result}");std::io::stdout().flush().unwrap();
    }
}
