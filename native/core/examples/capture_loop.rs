//! Disposable, clock-injected capture parity driver. No default home or model is opened.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead};
use std::path::{Path, PathBuf};
use turnbook_core::{
    capture_cache::{Lock, Warm},
    capture_loop::Engine,
    embed::Embedder,
};

type Run = Result<Value, String>;
fn handle(
    a: &Value,
    engines: &mut HashMap<String, Engine>,
    warms: &mut HashMap<String, Warm>,
    models: &mut HashMap<String, Embedder>,
    locks: &mut HashMap<String, Lock>,
) -> Run {
    let name = |key: &str| a[key].as_str().unwrap_or("").to_string();
    match a["op"].as_str().unwrap_or("") {
        "loop_pass" => {
            let key = name("state_dir");
            if !engines.contains_key(&key) {
                engines.insert(
                    key.clone(),
                    Engine::new(a["config"].clone(), PathBuf::from(&key))?,
                );
            }
            let engine = engines.get_mut(&key).unwrap();
            engine.config = a["config"].clone();
            let clock = a["clock"].as_f64().unwrap();
            let due = engine.code_due(clock);
            let result = engine.pass(due, &name("now"), clock, a["epoch_now"].as_f64().unwrap())?;
            if due {
                engine.code_done(clock);
            }
            Ok(json!({"result":result,"capture_code":due}))
        }
        "warm" | "embed" => {
            let model = name("model");
            if !models.contains_key(&model) {
                models.insert(
                    model.clone(),
                    Embedder::load(&name("tokenizer"), &name("onnx"), &model)?,
                );
            }
            let embedder = models.get_mut(&model).unwrap();
            if a["op"] == "embed" {
                let texts = a["texts"]
                    .as_array()
                    .ok_or("texts")?
                    .iter()
                    .map(|t| t.as_str().unwrap())
                    .collect::<Vec<_>>();
                return embedder
                    .encode(&texts, false)
                    .map(|vectors| json!({"vectors":vectors}));
            }
            let db = name("db");
            let state = warms.entry(db.clone()).or_default();
            let connection = rusqlite::Connection::open(&db).map_err(|e| e.to_string())?;
            let count = state.pass(
                &connection,
                Path::new(&db),
                &model,
                a["limit"].as_u64().unwrap_or(512) as usize,
                a["pace"] == true,
                |texts| embedder.encode(texts, false),
            )?;
            Ok(json!({"count":count}))
        }
        "hold_lock" => {
            let path = name("path");
            match Lock::acquire(Path::new(&path), false)? {
                Some(lock) => {
                    locks.insert(path, lock);
                    Ok(json!({"acquired":true}))
                }
                None => Ok(json!({"acquired":false})),
            }
        }
        "release_lock" => {
            locks.remove(&name("path"));
            Ok(json!({}))
        }
        _ => Err("unknown op".into()),
    }
}
fn main() {
    let (mut engines, mut warms, mut models, mut locks) = (
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    for line in io::stdin().lock().lines() {
        let answer = serde_json::from_str::<Value>(&line.unwrap())
            .map_err(|e| e.to_string())
            .and_then(|a| handle(&a, &mut engines, &mut warms, &mut models, &mut locks));
        println!(
            "{}",
            match answer {
                Ok(plan) => json!({"plan":plan}),
                Err(error) => json!({"error":error}),
            }
        );
    }
}
