//! MCP tools answered by the core (the rest stay with the capture service): the same results
//! as mcp_server's, in the SDK's CallToolResult shape.

use crate::session::{user_rules, workspace_key};
use rusqlite::Connection;
use serde_json::{json, Value};

const OPEN: [&str; 3] = ["ACTIVE", "READY", "PAUSED"];

/// The SDK's result: the structured content, and the same as text (pydantic's to_json,
/// indent 2, UTF-8 as is)
pub fn result(structured: Value) -> Value {
    let text = serde_json::to_string_pretty(&structured).unwrap_or_default();
    json!({"content": [{"type": "text", "text": text}], "structuredContent": structured,
           "isError": false, "resultType": "complete"})
}

/// work_state.task_key
fn task_ok(task: &str) -> bool {
    let mut chars = task.chars();
    task.chars().count() <= 80
        && chars.next().map_or(false, |c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn packets(db: &Connection, sql: &str, params: &[&dyn rusqlite::ToSql]) -> Option<Vec<Value>> {
    let mut q = db.prepare(sql).ok()?;
    let rows = q.query_map(params, |r| r.get::<_, String>(0)).ok()?;
    rows.map(|row| serde_json::from_str(&row.ok()?).ok()).collect()
}

/// brain_work_status
pub fn work_status(db: &Connection, args: &Value) -> Option<Value> {
    let invalid = |reason: &str| json!({"status": "INVALID", "reason": reason});
    let Some(workspace) = args["workspace"].as_str() else {
        return Some(invalid("An absolute workspace path is required"));
    };
    let Some(key) = workspace_key(workspace) else {
        return Some(invalid("An absolute workspace path is required"));
    };
    match args.get("task").filter(|t| !t.is_null()) {
        None => {
            let tasks = packets(db, "SELECT packet FROM work_items WHERE workspace=?1 \
                ORDER BY is_open DESC,updated_at DESC,task_id LIMIT 30", &[&key])?;
            let mut out = json!({"status": "KNOWN", "tasks": tasks, "limit": 30});
            let open = out["tasks"].as_array().unwrap().iter()
                .any(|t| t["state"].as_str().map_or(false, |s| OPEN.contains(&s)));
            if !open {
                let elsewhere = packets(db, "SELECT packet FROM work_items WHERE is_open=1 AND \
                    workspace<>?1 ORDER BY updated_at DESC LIMIT 5", &[&key])?;
                if !elsewhere.is_empty() {
                    out["open_elsewhere"] = json!(elsewhere);
                }
            }
            let rules = user_rules(db);
            if !rules.is_empty() {
                out["user_rules"] = json!(rules);
            }
            Some(out)
        }
        Some(task) => {
            let Some(task) = task.as_str().filter(|t| task_ok(t)) else {
                return Some(invalid("task must be 1-80 letters, digits, dots, underscores or hyphens"));
            };
            let found = packets(db, "SELECT packet FROM work_items WHERE workspace=?1 AND task_id=?2",
                                &[&key, &task])?.into_iter().next();
            Some(match found {
                Some(p) => json!({"status": "KNOWN", "revision": p["revision"], "work": p}),
                None => json!({"status": "UNKNOWN", "revision": 0, "work": null}),
            })
        }
    }
}

/// The tool's structured result, or None: not one the core answers
pub fn call(db: &Connection, name: &str, args: &Value) -> Option<Value> {
    match name {
        "brain_work_status" if args.is_object() && args["workspace"].is_string()
            && args.get("task").map_or(true, |v| v.is_null() || v.is_string()) => {
                work_status(db, args)
            }
        _ => None,
    }
}
