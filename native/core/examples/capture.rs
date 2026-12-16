//! JSON-lines parity driver. No store, model, endpoint, or user home is opened.
use serde_json::{json, Value};
use std::io::{self, BufRead};
use std::path::Path;

fn main() {
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if request["op"] == "capture_record" || request["op"] == "capture_forget" {
            let result = (|| {
                let db = turnbook_core::capture_writer::open(Path::new(request["db"].as_str().unwrap()))?;
                if request["op"] == "capture_forget" {
                    turnbook_core::capture_writer::forget_turns(&db, &request["ids"])
                } else {
                    turnbook_core::capture_writer::record_turn(&db, &request["turn"])
                }
            })();
            println!("{}", match result { Ok(plan) => json!({"plan": plan}),
                Err(error) => json!({"error": error}) });
            continue;
        }
        if request["op"] == "mtimes" {
            let rows: Vec<_> = request["times"].as_array().unwrap().iter().map(|v| {
                let (seconds, micros) = turnbook_core::watchers::python_mtime(
                    v[0].as_i64().unwrap(), v[1].as_u64().unwrap() as u32);
                json!([seconds, micros])
            }).collect();
            println!("{}", json!({"plan": rows}));
            continue;
        }
        if request["op"] == "documents" || request["op"] == "coding" {
            let answer = if request["op"] == "documents" {turnbook_core::watchers::documents(&request)}else{turnbook_core::watchers::coding(&request)};
            println!("{}",match answer {Ok(plan)=>json!({"plan":plan}),Err(error)=>json!({"error":error})});
            continue;
        }
        if request["op"] == "capture" {
            println!(
                "{}",
                turnbook_core::capture::read(&request)
                    .unwrap_or_else(|| json!({"unsupported": true}))
            );
            continue;
        }
        if request["op"] == "private" {
            println!(
                "{}",
                json!({"text": turnbook_core::redact::strip_private(
                request["text"].as_str().unwrap())})
            );
            continue;
        }
        let answer = turnbook_core::redact::redact(
            request["text"].as_str().unwrap(),
            request["mask"].as_bool().unwrap_or(true),
            request["preserve_source"].as_bool().unwrap_or(false),
        );
        println!(
            "{}",
            match answer {
                Some((text, count)) => json!({"text": text, "redaction_count": count}),
                None => json!({"unsupported": true}),
            }
        );
    }
}
