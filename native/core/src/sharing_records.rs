//! Import the reference log's memory records without reinterpreting them as MCP tool arguments.
use crate::{meaning::py_strip, temporal, writes};
use rusqlite::Connection;
use serde_json::{json, Value};
use std::path::Path;

fn text(v: &Value, error: &str) -> Result<String, String> {
    v.as_str()
        .map(py_strip)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or(error.into())
}
fn strings(v: &Value, error: &str) -> Result<Value, String> {
    if v.is_null() {
        return Ok(json!([]));
    }
    let mut result = vec![];
    for item in v.as_array().ok_or(error)? {
        let s = text(item, error)?;
        if !result.contains(&s) {
            result.push(s);
        }
    }
    Ok(json!(result))
}
fn forgotten(db: &Connection, id: &Value) -> bool {
    db.query_row(
        "SELECT 1 FROM forgotten_ids WHERE id=?1",
        [id.as_str()],
        |_| Ok(()),
    )
    .is_ok()
}
pub fn memory(db: &Connection, record: &Value, path: &Path) -> Result<Value, String> {
    if !record.is_object() {
        return Err("LOCAL_MEMORY_OBJECT_REQUIRED".into());
    }
    if forgotten(db, &record["memory_id"])
        || record["attributes"]["from_turns"]
            .as_array()
            .map_or(false, |a| {
                a.iter()
                    .filter(|v| v.is_string())
                    .any(|id| forgotten(db, id))
            })
    {
        return Ok(json!({"memory_id":record["memory_id"],"disposition":"FORGOTTEN"}));
    }
    let mut memory = json!({});
    for (name, error) in [
        ("memory_id", "MEMORY_ID_REQUIRED"),
        ("scope", "MEMORY_SCOPE_REQUIRED"),
        ("memory_type", "MEMORY_TYPE_REQUIRED"),
        ("title", "MEMORY_TITLE_REQUIRED"),
        ("content", "MEMORY_CONTENT_REQUIRED"),
        ("actor", "MEMORY_ACTOR_REQUIRED"),
    ] {
        memory[name] = json!(text(&record[name], error)?);
    }
    memory["memory_type"] = json!(memory["memory_type"].as_str().unwrap().to_uppercase());
    for name in ["effective_at", "known_at"] {
        memory[name] = json!(temporal::normalize(
            record[name].as_str().ok_or("INVALID_TIMESTAMP")?,
            false
        )
        .ok_or("INVALID_TIMESTAMP")?);
    }
    if memory["effective_at"].as_str() > memory["known_at"].as_str() {
        return Err("LOCAL_MEMORY_AFTER_RECORDING".into());
    }
    memory["tags"] = strings(&record["tags"], "MEMORY_TAGS_LIST_REQUIRED")?;
    memory["entities"] = strings(&record["entities"], "MEMORY_ENTITIES_LIST_REQUIRED")?;
    if !record["provenance"].is_object() {
        return Err("MEMORY_PROVENANCE_REQUIRED".into());
    }
    memory["provenance"] = json!({"source_type":text(&record["provenance"]["source_type"],"SOURCE_TYPE_REQUIRED")?,
        "source_ref":text(&record["provenance"]["source_ref"],"SOURCE_REF_REQUIRED")?});
    memory["supersedes_memory_id"] = if record["supersedes_memory_id"].is_null()
        || record["supersedes_memory_id"] == ""
        || record["supersedes_memory_id"] == false
    {
        Value::Null
    } else {
        json!(text(
            &record["supersedes_memory_id"],
            "INVALID_SUPERSEDES_MEMORY_ID"
        )?)
    };
    let class = crate::memory::infer_memory_class(record["memory_type"].as_str().unwrap_or(""));
    let durable = ["FACT", "PREFERENCE", "DECISION", "STATE", "SUMMARY"].contains(&class);
    let source = crate::text::casefold(record["provenance"]["source_type"].as_str().unwrap_or(""));
    let modality = [
        ("conversation", "CONVERSATION"),
        ("codex", "CONVERSATION"),
        ("document", "DOCUMENT"),
        ("code", "CODE"),
        ("git", "CODE"),
        ("file", "FILE"),
        ("web", "WEB"),
        ("browser", "WEB"),
        ("manual", "MANUAL"),
        ("mcp", "MANUAL"),
        ("system", "SYSTEM"),
    ]
    .iter()
    .find(|(s, _)| source.contains(s))
    .map_or("OTHER", |(_, m)| *m);
    let mut profile = json!({"schema_version":"universal-personal-memory-v0.5","memory_class":class,
        "modality":modality,"retention":if durable{"DURABLE"}else{"EPISODIC"},
        "importance":if durable{0.7}else{0.5},"confidence":1.0,"attributes":{},"related_memory_ids":[]});
    for (key, choices, error) in [
        (
            "memory_class",
            &[
                "EPISODE",
                "FACT",
                "PREFERENCE",
                "DECISION",
                "TASK",
                "ARTIFACT",
                "RELATION",
                "STATE",
                "SUMMARY",
            ][..],
            "INVALID_MEMORY_CLASS",
        ),
        (
            "modality",
            &[
                "CONVERSATION",
                "DOCUMENT",
                "CODE",
                "FILE",
                "WEB",
                "MANUAL",
                "SYSTEM",
                "OTHER",
            ][..],
            "INVALID_MEMORY_MODALITY",
        ),
        (
            "retention",
            &["EPISODIC", "DURABLE", "PINNED"][..],
            "INVALID_MEMORY_RETENTION",
        ),
    ] {
        if record[key].is_null() {
            continue;
        }
        let v = record[key].as_str().ok_or(error)?.to_uppercase();
        if !choices.contains(&v.as_str()) {
            return Err(error.into());
        }
        profile[key] = json!(v);
    }
    for (key, error) in [
        ("importance", "INVALID_MEMORY_IMPORTANCE"),
        ("confidence", "INVALID_MEMORY_CONFIDENCE"),
    ] {
        if record[key].is_null() {
            continue;
        }
        let v = record[key]
            .as_f64()
            .filter(|v| (0.0..=1.0).contains(v))
            .ok_or(error)?;
        profile[key] = json!(v);
    }
    if !record["attributes"].is_null() {
        if !record["attributes"].is_object() {
            return Err("INVALID_MEMORY_ATTRIBUTES".into());
        }
        profile["attributes"] = record["attributes"].clone();
    }
    profile["related_memory_ids"] =
        strings(&record["related_memory_ids"], "INVALID_RELATED_MEMORY_IDS")?;
    let requested = [
        "memory_class",
        "modality",
        "retention",
        "importance",
        "confidence",
        "attributes",
        "related_memory_ids",
    ]
    .iter()
    .any(|k| record.get(*k).is_some());
    let mut result = writes::remember(
        db,
        &json!({"memory":memory,"profile":profile,"requested":requested}),
        path,
    )?;
    for key in ["scope", "store", "indexing"] {
        result.as_object_mut().unwrap().remove(key);
    }
    Ok(result)
}
