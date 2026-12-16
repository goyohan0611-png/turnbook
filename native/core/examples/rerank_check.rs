//! rerank_check: stdin JSON [{query, meaning, words, limit, model}, ...] -> per case
//! {"terms": search_terms(query), "order": [turn ids after rerank]}
use serde_json::{json, Value};
use std::io::Read;
use turnbook_core::{rerank, text};

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&input).unwrap();
    let out: Vec<Value> = cases.iter().map(|c| {
        let query = c["query"].as_str().unwrap_or("");
        let weights = rerank::weights(c["model"].as_str().unwrap_or(""));
        let ordered = rerank::rerank(query, c["meaning"].as_array().unwrap(),
                                     c["words"].as_array().unwrap(),
                                     c["limit"].as_u64().unwrap_or(10) as usize, &weights);
        json!({"terms": text::search_terms(query),
               "order": ordered.iter().map(|t| t["turn_id"].clone()).collect::<Vec<_>>()})
    }).collect();
    println!("{}", serde_json::to_string(&out).unwrap());
}
