//! fts_check <brain.sqlite> <fts expression>: the word search's SQL on a store Python wrote
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let db = turnbook_core::store::open(&a[0])
        .expect("open");
    let mut q = db.prepare("SELECT t.turn_id, bm25(conversation_turns_fts) AS rank \
        FROM conversation_turns_fts JOIN conversation_turns t \
        ON t.revision=conversation_turns_fts.rowid WHERE conversation_turns_fts MATCH ?1 \
        ORDER BY rank,t.happened_at DESC LIMIT 10").expect("prepare");
    let rows: Vec<(String, f64)> = q.query_map([&a[1]], |r| Ok((r.get(0)?, r.get(1)?)))
        .expect("query").map(|r| r.unwrap()).collect();
    println!("{}", serde_json::to_string(&rows).unwrap());
}
