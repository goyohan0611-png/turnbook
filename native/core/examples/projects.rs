//! Trusted, model-free ledger fixture. Clock/key seams are never accepted by MCP.
use serde_json::{json, Value};
use std::{
    io::{self, BufRead},
    path::Path,
};
use turnbook_core::projects::{self, Ledger};
fn main() {
    let config: Value =
        serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let mut book = if let Some(uri) = config["uri"].as_str() {
        Ledger::postgres(
            uri,
            config["by"].as_str().unwrap_or("a"),
            "fixture",
            "fixture",
        )
        .unwrap()
    } else {
        Ledger::local(
            Path::new(config["db"].as_str().unwrap()),
            config["by"].as_str().unwrap_or("a"),
        )
        .unwrap()
    };
    book.clock = config["now"].as_str().map(str::to_string);
    book.stamps = config["stamps"]
        .as_array()
        .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect());
    book.ids = config["ids"]
        .as_array()
        .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect());
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let result = match request["action"].as_str().unwrap_or("") {
            "scan" => projects::scan(request["text"].as_str().unwrap()).map(|v| json!(v)),
            "context" => projects::clean_context(&request["context"]),
            "prepare" => projects::prepare_hub(
                request["admin"].as_str().unwrap(),
                request["by"].as_str().unwrap(),
            )
            .map(|_| json!({})),
            "tool" => Ok(projects::checkpoint_tool(&request["args"], false)),
            "host" => projects::host(false),
            "account" => projects::add_account(
                request["name"].as_str().unwrap(),
                request["reset"] == true,
                false,
            ),
            "admin" => {
                projects::admin_action(request["command"].as_str().unwrap(), &request["args"])
            }
            "certificate" => {
                turnbook_core::hub_tls::certificate(Path::new(request["path"].as_str().unwrap()))
                    .map(|v| json!(v))
            }
            _ => book.control(&request),
        };
        println!(
            "{}",
            match result {
                Ok(v) => json!({"ok":true,"result":v}),
                Err(e) => json!({"ok":false,"error":e}),
            }
        );
    }
}
