//! Saved memories (local_brain.py): recall by words, then by meaning when no word matched;
//! newest; one entry per fact (current_facts). Rows become the JSON objects Python's _memory
//! builds, so the packet code reads them the same way.

use rusqlite::{Connection, Row};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

use crate::text::{casefold, words};

const ROWS: &str = "SELECT m.revision,m.memory_id,m.scope,m.memory_type,m.title,m.content,\
    m.effective_at,m.known_at,m.actor,m.tags_json,m.entities_json,m.provenance_json,\
    m.supersedes_memory_id,p.schema_version,p.attributes_json,p.memory_class,\
    p.modality,p.retention,p.importance,p.confidence,p.related_memory_ids_json \
    FROM local_brain_memories m \
    LEFT JOIN local_brain_memory_profiles p ON p.memory_id=m.memory_id";

/// FLOORS / MEANING_FLOOR and MEANING_MARGIN
pub fn meaning_floor(model: &str) -> f64 {
    match model {
        "Snowflake/snowflake-arctic-embed-s@onnx/model_int8.onnx" => 0.57,
        "onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx" => 0.3,
        _ => 0.2,
    }
}
pub const MEANING_MARGIN: f64 = 0.1;

/// _normalized: NFKC, casefold, the words joined by single spaces
pub fn normalized(value: &str) -> String {
    words(&casefold(&value.nfkc().collect::<String>())).join(" ")
}

fn tokens(value: &str) -> Vec<String> {
    normalized(value).split(' ').filter(|t| t.chars().count() > 1).map(str::to_string).collect()
}

fn parse(text: Option<String>) -> Value {
    text.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null)
}

/// context_packet.infer_memory_class: the class a memory saved without a profile has
pub fn infer_memory_class(memory_type: &str) -> &'static str {
    let kind = memory_type.to_uppercase();
    for (token, class) in [("PREFERENCE", "PREFERENCE"), ("DECISION", "DECISION"), ("TASK", "TASK"),
                           ("ACTION", "TASK"), ("FILE", "ARTIFACT"), ("DOCUMENT", "ARTIFACT"),
                           ("CODE", "ARTIFACT"), ("RELATION", "RELATION"), ("STATE", "STATE"),
                           ("SUMMARY", "SUMMARY"), ("FACT", "FACT"), ("PROJECT", "STATE")] {
        if kind.contains(token) {
            return class;
        }
    }
    "EPISODE"
}

fn memory(row: &Row) -> rusqlite::Result<Value> {
    // a profile row (schema_version set) or default_profile: no attributes, the class inferred
    let profiled = row.get::<_, Option<String>>(13)?.filter(|v| !v.is_empty()).is_some();
    let attributes = if profiled { parse(row.get(14)?) } else { json!({}) };
    let memory_type: String = row.get(3)?;
    let class = if profiled { row.get::<_, Option<String>>(15)?.unwrap_or_default() }
                else { infer_memory_class(&memory_type).to_string() };
    let provenance = parse(row.get(11)?);
    let source = provenance["source_type"].as_str().unwrap_or("").to_lowercase();
    let modality = [("conversation", "CONVERSATION"), ("codex", "CONVERSATION"),
        ("document", "DOCUMENT"), ("code", "CODE"), ("git", "CODE"), ("file", "FILE"),
        ("web", "WEB"), ("browser", "WEB"), ("manual", "MANUAL"), ("mcp", "MANUAL"),
        ("system", "SYSTEM")].into_iter().find(|(token, _)| source.contains(token))
        .map_or("OTHER", |(_, m)| m);
    let durable = ["FACT", "PREFERENCE", "DECISION", "STATE", "SUMMARY"].contains(&class.as_str());
    Ok(json!({
        "revision": row.get::<_, i64>(0)?, "memory_id": row.get::<_, String>(1)?,
        "scope": row.get::<_, String>(2)?, "memory_type": row.get::<_, String>(3)?,
        "title": row.get::<_, String>(4)?, "content": row.get::<_, String>(5)?,
        "effective_at": row.get::<_, String>(6)?, "known_at": row.get::<_, String>(7)?,
        "actor": row.get::<_, String>(8)?, "tags": parse(row.get(9)?),
        "entities": parse(row.get(10)?), "provenance": provenance,
        "supersedes_memory_id": row.get::<_, Option<String>>(12)?,
        "schema_version": if profiled { row.get::<_, String>(13)? }
            else { "universal-personal-memory-v0.5".to_string() },
        "memory_class": class,
        "modality": if profiled { row.get::<_, String>(16)? } else { modality.to_string() },
        "retention": if profiled { row.get::<_, String>(17)? } else {
            if durable { "DURABLE" } else { "EPISODIC" }.to_string() },
        "importance": if profiled { row.get::<_, f64>(18)? } else { if durable { 0.7 } else { 0.5 } },
        "confidence": if profiled { row.get::<_, f64>(19)? } else { 1.0 },
        "attributes": if attributes.is_object() { attributes } else { json!({}) },
        "related_memory_ids": if profiled { parse(row.get(20)?) } else { json!([]) },
    }))
}

fn rows(db: &Connection, sql: &str, params: &[&dyn rusqlite::ToSql]) -> rusqlite::Result<Vec<Value>> {
    let mut statement = db.prepare(sql)?;
    let found = statement.query_map(params, memory)?.collect();
    found
}

fn s<'a>(m: &'a Value, key: &str) -> &'a str {
    m[key].as_str().unwrap_or("")
}

/// current_facts: one entry per (scope, fact), the value in effect, `earlier` newest first
pub fn current_facts(memories: Vec<Value>, keep_earlier: usize) -> Vec<Value> {
    let mut groups: Vec<((String, String), Vec<Value>)> = Vec::new();
    let mut index: HashMap<(String, String), usize> = HashMap::new();
    let mut plain = Vec::new();
    for m in memories {
        match m["attributes"]["fact"].as_str().filter(|f| !f.is_empty()) {
            Some(fact) => {
                let key = (s(&m, "scope").to_string(), fact.to_string());
                let at = *index.entry(key.clone()).or_insert_with(|| {
                    groups.push((key, Vec::new()));
                    groups.len() - 1
                });
                groups[at].1.push(m);
            }
            None => plain.push(m),
        }
    }
    for (_, mut group) in groups {
        let told = matches!(group[0]["attributes"]["kind"].as_str(), Some("event") | Some("item"));
        group.sort_by(|a, b| {
            let key = |m: &Value| if told {
                (s(m, "known_at").to_string(), String::new(), s(m, "memory_id").to_string())
            } else {
                (s(m, "effective_at").to_string(), s(m, "known_at").to_string(),
                 s(m, "memory_id").to_string())
            };
            key(b).cmp(&key(a))
        });
        let earlier: Vec<Value> = group.iter().skip(1).take(keep_earlier).map(|m| json!({
            "memory_id": m["memory_id"], "content": m["content"],
            "effective_at": m["effective_at"], "attributes": m["attributes"]})).collect();
        let mut first = group.swap_remove(0);
        first["earlier"] = Value::Array(earlier);
        plain.push(first);
    }
    plain
}

fn current(memories: Vec<Value>) -> Vec<Value> {
    let superseded: HashSet<String> = memories.iter()
        .filter_map(|m| m["supersedes_memory_id"].as_str().map(str::to_string)).collect();
    current_facts(memories.into_iter().filter(|m| !superseded.contains(s(m, "memory_id"))).collect(), 5)
}

/// newest: the current memories, newest first (the "rest" a message is compared with)
pub fn newest(db: &Connection, as_of: &str, limit: usize) -> rusqlite::Result<Vec<Value>> {
    let sql = format!("{ROWS} WHERE m.effective_at<=?1 AND m.known_at<=?1 ORDER BY m.revision DESC LIMIT ?2");
    let mut found = current(rows(db, &sql, &[&as_of, &((limit * 4) as i64)])?);
    found.sort_by(|a, b| b["revision"].as_i64().cmp(&a["revision"].as_i64()));
    found.truncate(limit);
    Ok(found)
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// recall (relevance order, no `recent`, no `since`, every scope): the matches, scored.
/// `meaning(texts)` -> a similarity per text, asked only when no word matched.
pub fn recall(db: &Connection, query: &str, as_of: &str, limit: usize, model: &str,
              meaning: &mut dyn FnMut(&[String]) -> Option<Vec<Option<f64>>>)
    -> rusqlite::Result<Vec<Value>> {
    recall_filtered(db, query, as_of, as_of, limit, model, &[], None, false, meaning)
}

/// LocalBrainStore.recall, including scope, effective/knowledge clocks and recent ordering.
pub fn recall_filtered(db: &Connection, query: &str, as_of: &str, cutoff: &str, limit: usize,
              model: &str, scopes: &[String], since: Option<&str>, recent: bool,
              meaning: &mut dyn FnMut(&[String]) -> Option<Vec<Option<f64>>>)
    -> rusqlite::Result<Vec<Value>> {
    let scope_sql = if scopes.is_empty() { String::new() } else {
        format!(" AND scope IN ({})", vec!["?"; scopes.len()].join(","))
    };
    let sql = format!("{ROWS} WHERE effective_at<=? AND known_at<=?{scope_sql} ORDER BY m.revision DESC");
    let mut params: Vec<&dyn rusqlite::ToSql> = vec![&as_of, &cutoff];
    for scope in scopes { params.push(scope); }
    let memories = current(rows(db, &sql, &params)?);
    let query_normalized = normalized(query);
    let query_tokens = tokens(query);
    let (mut matches, mut everything) = (Vec::new(), Vec::new());
    for m in memories {
        if since.map_or(false, |floor| s(&m, "effective_at") < floor) { continue; }
        let identity: Vec<String> = [vec![s(&m, "title").to_string()], strings(&m["tags"]),
                                     strings(&m["entities"])].concat();
        let body = [s(&m, "scope"), s(&m, "memory_type"), s(&m, "content")].join(" ");
        let (mut score, mut matched, mut named) = (0i64, Vec::<String>::new(), Vec::<String>::new());
        let identity_normalized: Vec<String> = identity.iter().map(|i| normalized(i)).collect();
        for (item, token) in identity.iter().zip(&identity_normalized) {
            if !token.is_empty() && query_normalized.contains(token.as_str()) {
                score += 100;
                named.push(item.clone());
                matched.push(item.clone());
            }
        }
        let body_normalized = normalized(&body);
        for token in &query_tokens {
            if body_normalized.contains(token.as_str()) {
                score += 12;
                matched.push(token.clone());
            } else if identity_normalized.iter()
                .any(|n| !n.is_empty() && (n.contains(token.as_str()) || token.contains(n.as_str()))) {
                score += 20;
                matched.push(token.clone());
            }
        }
        let mut seen = HashSet::new();
        matched.retain(|t| seen.insert(t.clone()));
        let mut scored = Map::new();
        scored.insert("score".into(), json!(score));
        scored.insert("matched_terms".into(), json!(matched));
        scored.insert("named".into(), json!(named));
        if let Value::Object(fields) = m {
            scored.extend(fields);
        }
        let scored = Value::Object(scored);
        if score > 0 {
            matches.push(scored.clone());
        }
        everything.push(scored);
    }
    matches.sort_by(|a, b| (b["score"].as_i64(), b["revision"].as_i64())
        .cmp(&(a["score"].as_i64(), a["revision"].as_i64())));
    let mut selected: Vec<Value> = matches.into_iter().take(limit).collect();
    if recent {
        let named: Vec<Value> = everything.iter().filter(|m| m["named"].as_array()
            .map_or(false, |a| !a.is_empty())).cloned().collect();
        selected = if named.is_empty() { everything.clone() } else { named };
        selected.sort_by(|a, b| (s(b, "effective_at"), b["revision"].as_i64())
            .cmp(&(s(a, "effective_at"), a["revision"].as_i64())));
        selected.truncate(limit);
    } else if selected.is_empty() && !everything.is_empty() {
        let texts: Vec<String> = everything.iter()
            .map(|m| format!("{}\n{}", s(m, "title"), s(m, "content"))).collect();
        if let Some(similar) = meaning(&texts) {
            let floor = meaning_floor(model);
            let mut close: Vec<(f64, usize)> = similar.iter().enumerate()
                .filter_map(|(i, x)| x.filter(|v| *v >= floor).map(|v| (v, i))).collect();
            // sorted((score, i), reverse=True): the higher score, then the later memory
            close.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
            if let Some(&(top, _)) = close.first() {
                selected = close.iter().filter(|(v, _)| *v >= top - MEANING_MARGIN).take(limit)
                    .map(|(v, i)| { let mut m = everything[*i].clone(); m["similarity"] = json!(v); m })
                    .collect();
            }
        }
    }
    Ok(selected)
}
