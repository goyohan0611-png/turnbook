//! Model-free driver of the same startup-bound sharing control used by turnbook-brain.
use serde_json::{json, Value};
use std::{io::{self, BufRead}, path::Path};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let service = turnbook_core::sharing_service::Sharing::new(Path::new(config["db_path"].as_str().unwrap()), &config);
    for line in io::stdin().lock().lines() {
        let result = serde_json::from_str::<Value>(&line.unwrap()).map_err(|e| e.to_string())
            .and_then(|r| service.control(&r));
        println!("{}", match result { Ok(v) => json!({"ok":true,"result":v}), Err(e) => json!({"ok":false,"error":e}) });
    }
}
