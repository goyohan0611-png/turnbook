use serde_json::{json, Value};
use std::io::Read;
use turnbook_core::{librarian::Librarian, librarian_shelving as shelving};
fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let case: Value = serde_json::from_str(&input).unwrap();
    let db =
        turnbook_core::capture_writer::open(std::path::Path::new(case["db"].as_str().unwrap()))
            .unwrap();
    let active = case["active"] == true;
    let mut count = 0;
    if let Some(folder) = case["model_folder"].as_str().filter(|_| active) {
        let mut librarian = Librarian::load_threads(std::path::Path::new(folder), 1)
            .unwrap()
            .unwrap();
        for _ in 0..5 {
            count += shelving::shelve(
                &db,
                active,
                case["model_sha256"].as_str().unwrap(),
                false,
                |a, b| librarian.save_scores(a, b),
            )
            .unwrap();
        }
    } else {
        for _ in 0..5 {
            count += shelving::shelve(&db, active, "fixture", false, |a, _| {
                let index = (a.chars().last().unwrap().to_digit(10).unwrap() as usize + 3) % 4;
                Ok((0..4).map(|i| if i == index { 10. } else { -0.5 }).collect())
            })
            .unwrap();
        }
    }
    let labels: Vec<_> = (0..4)
        .map(|i| {
            let mut v = vec![-1.; 4];
            v[i] = 2.;
            shelving::relation(&v).unwrap()
        })
        .collect();
    println!("{}", json!({"count":count,"labels":labels}));
}
