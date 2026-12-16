//! embed_check <tokenizer.json> <model.onnx> <model name> <query|passage> <text>...
//! prints the vectors as JSON (compared with Python by research/rust_embed_check.py)
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut e = turnbook_core::embed::Embedder::load(&a[0], &a[1], &a[2]).expect("load");
    let texts: Vec<&str> = a[4..].iter().map(String::as_str).collect();
    let v = e.encode(&texts, a[3] == "query").expect("encode");
    println!("{}", serde_json::to_string(&v).unwrap());
}
