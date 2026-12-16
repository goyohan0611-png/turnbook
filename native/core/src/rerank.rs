//! mcp_server.rerank: the pool of both searches ordered by the learned score, ties in the
//! pool's order (meaning's list first, then the words' list).

use crate::text::{search_terms, words_of, STOPWORDS};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// The weights shipped for the default model (mcp_server.RERANKS), and the general ones
pub fn weights(model: &str) -> Vec<(&'static str, f64)> {
    if model == "onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx" {
        vec![("meaning", 2.258), ("words", 0.787), ("similarity", 1.007), ("both", -0.368),
             ("overlap", 0.82), ("rare_overlap", 0.989), ("prefix_overlap", 0.883),
             ("session_hits", 0.458), ("session_best", 0.934)]
    } else {
        vec![("meaning", 1.637), ("words", 0.816), ("similarity", 0.536), ("both", -0.225),
             ("overlap", 1.016), ("rare_overlap", 1.092), ("prefix_overlap", 1.171),
             ("session_hits", 0.515), ("session_best", 0.76)]
    }
}

fn text_of(turn: &Value) -> &str {
    turn.get("full").and_then(Value::as_str).or_else(|| turn["content"].as_str()).unwrap_or("")
}

/// Turns are JSON objects as Python's (turn_id, client_session_id, similarity, content, full).
pub fn rerank(query: &str, meaning: &[Value], words: &[Value], limit: usize,
              weights: &[(&str, f64)]) -> Vec<Value> {
    let by_meaning: HashMap<&str, (usize, f64)> = meaning.iter().enumerate()
        .map(|(rank, t)| (t["turn_id"].as_str().unwrap_or(""),
                          (rank, t["similarity"].as_f64().unwrap_or(0.0))))
        .collect();
    let by_words: HashMap<&str, usize> = words.iter().enumerate()
        .map(|(rank, t)| (t["turn_id"].as_str().unwrap_or(""), rank)).collect();
    let mut order: Vec<&str> = Vec::new();
    let mut keep: HashMap<&str, &Value> = HashMap::new();
    for turn in meaning.iter().chain(words) {
        let id = turn["turn_id"].as_str().unwrap_or("");
        if !keep.contains_key(id) {
            keep.insert(id, turn); // the meaning list's version (its excerpt)
            order.push(id);
        }
    }
    let mut asked: Vec<String> = Vec::new();
    for w in search_terms(query) {
        if !STOPWORDS.contains(&w.as_str()) && !asked.contains(&w) {
            asked.push(w);
        }
    }
    let bags: HashMap<&str, HashSet<String>> =
        order.iter().map(|id| (*id, words_of(text_of(keep[id])))).collect();
    let has = |word: &str, bag: &HashSet<String>| {
        bag.contains(word) || (!word.is_ascii() && bag.iter().any(|b| b.starts_with(word)))
    };
    let rare: HashMap<&str, f64> = asked.iter().map(|w| {
        let count = bags.values().filter(|b| has(w, b)).count() as f64;
        (w.as_str(), (((keep.len() + 1) as f64) / (count + 0.5)).ln())
    }).collect();
    let total = { let t: f64 = asked.iter().map(|w| rare[w.as_str()]).sum(); if t == 0.0 { 1.0 } else { t } };
    let session = |id: &str| keep[id].get("client_session_id").map(|s| s.to_string()).unwrap_or_default();
    let mut sessions: HashMap<String, Vec<&str>> = HashMap::new();
    for id in &order {
        sessions.entry(session(id)).or_default().push(id);
    }
    let best: HashMap<&String, f64> = sessions.iter().map(|(s, ids)| {
        (s, ids.iter().map(|i| by_meaning.get(i).map_or(0.0, |m| m.1)).fold(f64::MIN, f64::max))
    }).collect();
    let share = asked.len().max(1) as f64;
    let score = |id: &str| -> f64 {
        let (meaning_hit, word_rank) = (by_meaning.get(id), by_words.get(id));
        let bag = &bags[id];
        let found: Vec<&String> = asked.iter().filter(|w| has(w, bag)).collect();
        let s = session(id);
        let feature = |name: &str| -> f64 {
            match name {
                "meaning" => meaning_hit.map_or(0.0, |m| 60.0 / (60.0 + m.0 as f64)),
                "words" => word_rank.map_or(0.0, |r| 60.0 / (60.0 + *r as f64)),
                "similarity" => meaning_hit.map_or(0.0, |m| m.1),
                "both" => (meaning_hit.is_some() && word_rank.is_some()) as u8 as f64,
                "overlap" => found.len() as f64 / share,
                "rare_overlap" => found.iter().map(|w| rare[w.as_str()]).sum::<f64>() / total,
                "prefix_overlap" => asked.iter()
                    .filter(|w| bag.iter().any(|b| b.starts_with(w.as_str()))).count() as f64 / share,
                "session_hits" => (sessions[&s].len() as f64).ln(),
                "session_best" => best[&s],
                _ => 0.0,
            }
        };
        weights.iter().map(|(name, weight)| weight * feature(name)).sum()
    };
    let mut scored: Vec<(f64, &str)> = order.iter().map(|id| (score(id), *id)).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable: ties keep the pool's order
    scored.into_iter().take(limit).map(|(_, id)| keep[id].clone()).collect()
}
