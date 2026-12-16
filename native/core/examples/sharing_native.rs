//! Model-free comparison driver; never used as the product's unauthenticated service.
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    path::Path,
};
use turnbook_core::{
    sharing_crypto::{self, LineKey},
    sharing_native::{self, Folder},
};
fn run(r: &Value) -> Result<Value, String> {
    let s = |k: &str| r[k].as_str().unwrap_or("");
    let key = (!r["password"].is_null()).then(|| LineKey::from_password(s("password")));
    if s("op").starts_with("pg_") {
        let mut hub = turnbook_core::sharing_pg::Hub::connect(s("uri"), Path::new(s("libpq")))?;
        return match s("op") {
            "pg_append" => {
                let lines = r["lines"]
                    .as_array()
                    .ok_or("lines")?
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect::<Vec<_>>();
                Ok(json!(hub.append(&lines)?))
            }
            "pg_read" => {
                let (source, rows, more) = hub.read(
                    r["after"].as_i64().unwrap_or(0),
                    r["limit"].as_i64().unwrap_or(2000),
                )?;
                let opened = rows
                    .iter()
                    .filter_map(|(_, l)| hub.opened(l))
                    .collect::<Vec<_>>();
                Ok(json!({"source":source,"rows":rows,"opened":opened,"more":more}))
            }
            "pg_seal_existing" => Ok(json!(hub.seal_existing()?)),
            "pg_scrub" => Ok(json!(hub.scrub(&r["ids"])?)),
            _ => Err("unknown PG op".into()),
        };
    }
    match s("op") {
        "joined" => Ok(json!(turnbook_core::sharing_pg::joined(s("code"))?)),
        "local" => Ok(json!(turnbook_core::sharing_pg::local()?)),
        "seal" => {
            let iv = hex::decode(s("iv")).map_err(|e| e.to_string())?;
            Ok(json!(key.unwrap().seal_with(
                s("plain").as_bytes(),
                r["time"].as_u64().unwrap(),
                iv.as_slice().try_into().map_err(|_| "IV length")?
            )))
        }
        "open" => Ok(json!(sharing_crypto::opened(
            key.as_ref(),
            s("line"),
            r["hub"] == true
        ))),
        "envelope" => Ok(json!(sharing_native::envelope(
            s("kind"),
            &r["record"],
            s("written_at")
        )?)),
        "keys" => Ok(json!(sharing_native::id_keys(&r["ids"]))),
        op => {
            let mut folder = Folder::new(Path::new(s("shared")));
            match op {
                "lock" => Ok(json!(folder.lock_folder(r["password"].as_str())?)),
                "send" | "append" => {
                    let lines = r["lines"]
                        .as_array()
                        .ok_or("lines")?
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect::<Vec<_>>();
                    Ok(json!(if op == "send" {
                        folder.send(&lines)?
                    } else {
                        folder.append(&lines, r["require_delivery"] == true)?
                    }))
                }
                "read" => {
                    let db = sharing_native::cursor_db(Path::new(s("db")))?;
                    let (lines, cursors, more) =
                        folder.read(&db, r["budget"].as_u64().unwrap_or(8 << 20) as usize)?;
                    Ok(json!([lines, cursors, more]))
                }
                "sync" => folder.sync(Path::new(s("db"))),
                "sync_batch" => {
                    let (result, more) = folder.sync_batch(
                        Path::new(s("db")),
                        r["budget"].as_u64().unwrap_or(8 << 20) as usize,
                    )?;
                    Ok(json!([result, more]))
                }
                "scrub" => Ok(json!(folder.scrub(&r["ids"])?)),
                "drop_outbox" => Ok(json!(sharing_native::drop_outbox(&r["ids"])?)),
                "forget" => {
                    sharing_native::forget_ids(Path::new(s("db")), &r["ids"], Some(&folder))
                }
                "retry" => sharing_native::retry_deletions(
                    Path::new(s("db")),
                    Some(&folder.id()),
                    r["wait"] == true,
                ),
                _ => Err("unknown op".into()),
            }
        }
    }
}
fn main() {
    for line in io::stdin().lock().lines() {
        let answer = match line
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string()))
            .and_then(|r| run(&r))
        {
            Ok(v) => json!({"ok":true,"result":v}),
            Err(e) => json!({"ok":false,"error":e}),
        };
        println!("{answer}");
        io::stdout().flush().unwrap();
    }
}
