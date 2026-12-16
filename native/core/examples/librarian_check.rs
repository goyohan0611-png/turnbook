//! librarian_check <folder>: stdin JSON {question, turns} -> {"texts", "scores"}
use serde_json::{json, Value};
use std::io::Read;
use turnbook_core::librarian::{text_of, Librarian};

fn main() {
    let folder = std::env::args().nth(1).unwrap();
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let case: Value = serde_json::from_str(&input).unwrap();
    let texts: Vec<String> = case["turns"].as_array().unwrap().iter().map(text_of).collect();
    let mut librarian = Librarian::load(std::path::Path::new(&folder)).expect("files").expect("load");
    let scores = librarian.scores(case["question"].as_str().unwrap(), &texts).expect("score");
    println!("{}", json!({"texts": texts, "scores": scores}));
}
