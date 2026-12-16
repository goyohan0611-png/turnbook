use serde_json::{json, Value};
use std::io::{Read, Write};
use turnbook_core::{librarian_tokenizer::CompactTokenizer, librarian_units as units};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tok = CompactTokenizer::load(std::path::Path::new(&args[1])).unwrap();
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let case: Value = serde_json::from_str(&input).unwrap();
    let mut result = json!({});
    if case.get("history").is_some() {
        result["units"] =
            json!(
                units::prepared_units(&case["history"], case["id"].as_str().unwrap(), &tok)
                    .unwrap()
            );
    }
    if let Some(pairs) = case["pairs"].as_array() {
        let ids: Vec<_> = pairs
            .iter()
            .map(|p| {
                tok.pair(
                    p[0].as_str().unwrap(),
                    p[1].as_str().unwrap(),
                    case["maximum"].as_u64().unwrap_or(128) as usize,
                )
                .unwrap()
            })
            .collect();
        result["ids"] = json!(ids);
    }
    if let Some(path) = case["db"].as_str() {
        let db = turnbook_core::capture_writer::open(std::path::Path::new(path)).unwrap();
        let count = units::backfill(&db, &tok, "fixture", "fixture", false, |texts| {
            Ok(texts
                .iter()
                .map(|t| vec![t.chars().count() as f32, 0.5])
                .collect())
        })
        .unwrap();
        result["count"] = json!(count);
    }
    writeln!(std::io::stdout(), "{result}").unwrap();
}
