use serde_json::{json,Value};
use std::io::Read;
use turnbook_core::{librarian::Librarian, librarian_shelving as shelves};
fn main() {
    let mut input=String::new(); std::io::stdin().read_to_string(&mut input).unwrap();
    let case:Value=serde_json::from_str(&input).unwrap();
    if let Some(db)=case["db"].as_str() {
        let db=turnbook_core::capture_writer::open(std::path::Path::new(db)).unwrap();
        println!("{}",json!({"turns":shelves::prefer_newer(&db,case["turns"].as_array().unwrap().clone())}));
        return;
    }
    let logits:Vec<Vec<f32>> = if let Some(folder)=case["model_folder"].as_str() {
        let mut net=Librarian::load_threads(std::path::Path::new(folder),1).unwrap().unwrap();
        case["pairs"].as_array().unwrap().iter().map(|p|
            net.save_scores(p[0].as_str().unwrap(),p[1].as_str().unwrap()).unwrap()).collect()
    } else {
        case["logits"].as_array().unwrap().iter().map(|row|
            row.as_array().unwrap().iter().map(|v|v.as_f64().unwrap() as f32).collect()).collect()
    };
    let selected:Vec<bool>=logits.iter().map(|r|shelves::selected(r).unwrap()).collect();
    println!("{}",json!({"selected":selected,"logits":logits,"threshold":shelves::THRESHOLD}));
}
