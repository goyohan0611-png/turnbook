//! meaning_check <brain.sqlite> <tokenizer.json> <model.onnx> <model name> <question>
//! the turns by meaning as JSON: [[turn id, similarity, start], ...]
use turnbook_core::{embed::Embedder, meaning, store};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let db = store::open(&a[0]).expect("open");
    let cache = meaning::Cache::load(&meaning::cache_dir(std::path::Path::new(&a[0]), &a[3]))
        .expect("cache");
    let pieces = meaning::pieces(&db, &a[3]).expect("pieces");
    let mut embedder = Embedder::load(&a[1], &a[2], &a[3]).expect("model");
    let question: String = meaning::py_strip(&a[4]).chars().take(2000).collect();
    let q = embedder.encode(&[&question], true).expect("encode").remove(0);
    let filter = meaning::Filter { about_assistant: false, scopes: &[], since: None, until: None };
    let found = meaning::search(&pieces, &cache, &q, &filter, 50);
    println!("{}", serde_json::to_string(&found).unwrap());
}
