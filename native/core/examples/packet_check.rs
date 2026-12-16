//! packet_check <brain.sqlite> <tokenizer.json> <model.onnx> <model name> <librarian folder|-> <now>
//! stdin JSON [questions] -> JSON [packet text per question]
use std::io::Read;
use std::path::Path;
use turnbook_core::{embed::Embedder, librarian::Librarian, packet::Brain};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let embedder = Embedder::load(&a[1], &a[2], &a[3]).expect("model");
    let librarian = if a[4] == "-" { None } else { Librarian::load(Path::new(&a[4])).map(|l| l.expect("librarian")) };
    let mut brain = Brain::open(Path::new(&a[0]), &a[3], embedder, librarian).expect("open");
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let questions: Vec<String> = serde_json::from_str(&input).unwrap();
    let out: Vec<String> = questions.iter().map(|q| brain.context(q, &a[5])).collect();
    println!("{}", serde_json::to_string(&out).unwrap());
}
