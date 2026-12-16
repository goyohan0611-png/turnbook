//! Native capture save/delete callbacks and local SQLite/FTS writes.
//! The native sharing service owns publication and durable delivery.
use crate::{
    meaning::py_strip,
    temporal,
    watchers::{hash, path_string},
    writes::canonical,
};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}

pub fn open(path: &Path) -> Run<Connection> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(err)?;
    }
    let db = Connection::open(path).map_err(err)?;
    db.busy_timeout(Duration::from_secs(30)).map_err(err)?;
    db.execute_batch("PRAGMA journal_mode=WAL;PRAGMA foreign_keys=ON;")
        .map_err(err)?;
    // Upgrade before installing a trigger referring to the new column. An old
    // writer may still be connected, so DDL and trigger replacement are atomic.
    db.execute_batch("PRAGMA secure_delete=ON; BEGIN IMMEDIATE;").map_err(err)?;
    let exists = db.query_row("SELECT 1 FROM sqlite_master WHERE name='conversation_turns'",[],|_|Ok(())).is_ok();
    if exists {
        let mut q = db.prepare("PRAGMA table_info(conversation_turns)").map_err(err)?;
        let names = q.query_map([],|r|r.get::<_,String>(1)).map_err(err)?
            .collect::<Result<Vec<_>,_>>().map_err(err)?;
        if !names.iter().any(|s|s=="content_z") {
            db.execute_batch("ALTER TABLE conversation_turns ADD COLUMN content_z BLOB;").map_err(err)?;
        }
    }
    db.execute_batch("DROP TRIGGER IF EXISTS conversation_turns_ai;").map_err(err)?;
    db.execute_batch(include_str!("capture_schema.sql"))
        .map_err(err)?;
    db.execute_batch(include_str!("../../../src/turnbook/librarian_units.sql")).map_err(err)?;
    db.execute_batch(include_str!("../../../src/turnbook/librarian_shelving.sql")).map_err(err)?;
    db.execute_batch("COMMIT;").map_err(err)?;
    Ok(db)
}
fn normalize(v: &Value, keys: &[&str], local: bool) -> Run<Value> {
    let mut n = json!({});
    for k in keys {
        let text = py_strip(
            v[*k]
                .as_str()
                .ok_or_else(|| format!("{}_REQUIRED", k.to_uppercase()))?,
        );
        if text.is_empty() {
            return Err(format!("{}_REQUIRED", k.to_uppercase()));
        }
        n[*k] = json!(text);
    }
    for k in ["happened_at", "known_at"] {
        n[k] = json!(temporal::normalize(s(v, k), local).ok_or("INVALID_TIMESTAMP")?);
    }
    Ok(n)
}

pub(crate) fn compress(raw: &[u8]) -> Run<Vec<u8>> {
    #[cfg(feature = "bundled")]
    {
        use std::io::Write;
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
        enc.write_all(raw).map_err(err)?;
        enc.finish().map_err(err)
    }
    #[cfg(not(feature = "bundled"))]
    {
        // Dev builds already use system SQLite. A C zlib is needed here too:
        // miniz/zlib-rs produce readable streams, but different SQLite BLOB bytes.
        #[cfg(windows)]
        let default = "zlib1.dll";
        #[cfg(target_os = "macos")]
        let default = "/usr/lib/libz.dylib";
        #[cfg(all(unix, not(target_os = "macos")))]
        let default = "libz.so.1";
        let file = std::env::var("TURNBOOK_ZLIB").unwrap_or(default.into());
        unsafe {
            let lib = libloading::Library::new(file).map_err(err)?;
            type Bound = unsafe extern "C" fn(std::ffi::c_ulong) -> std::ffi::c_ulong;
            type Compress = unsafe extern "C" fn(
                *mut u8,
                *mut std::ffi::c_ulong,
                *const u8,
                std::ffi::c_ulong,
                std::ffi::c_int,
            ) -> std::ffi::c_int;
            let bound: libloading::Symbol<Bound> = lib.get(b"compressBound\0").map_err(err)?;
            let encode: libloading::Symbol<Compress> = lib.get(b"compress2\0").map_err(err)?;
            let mut size = bound(raw.len() as _);
            let mut out = vec![0u8; size as usize];
            if encode(out.as_mut_ptr(), &mut size, raw.as_ptr(), raw.len() as _, 6) != 0 {
                return Err("zlib compress2".into());
            }
            out.truncate(size as usize);
            Ok(out)
        }
    }
}
pub fn record_turn(db: &Connection, turn: &Value) -> Run<Value> {
    let mut n = normalize(
        turn,
        &[
            "turn_id",
            "client",
            "client_session_id",
            "scope",
            "role",
            "content_redacted",
            "raw_sha256",
            "source_path",
        ],
        true,
    )?;
    n["cwd"] = turn["cwd"].clone();
    n["source_ordinal"] = turn["source_ordinal"].clone();
    n["redaction_count"] = turn["redaction_count"].as_i64().unwrap_or(0).into();
    let id = s(&n, "turn_id");
    let old = db
        .query_row(
            "SELECT revision,raw_sha256 FROM conversation_turns WHERE turn_id=?1",
            [id],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
        )
        .ok();
    if let Some((revision, raw)) = old {
        if raw != s(&n, "raw_sha256") {
            return Err("CONVERSATION_TURN_ID_COLLISION".into());
        }
        return Ok(json!({"turn_id":id,"revision":revision,"disposition":"ALREADY_RECORDED"}));
    }
    if db
        .query_row("SELECT 1 FROM forgotten_ids WHERE id=?1", [id], |_| Ok(()))
        .is_ok()
    {
        return Ok(json!({"turn_id":id,"revision":null,"disposition":"FORGOTTEN"}));
    }
    let packing = db
        .query_row(
            "SELECT value FROM store_flags WHERE name='packing'",
            [],
            |r| r.get::<_, String>(0),
        )
        .ok()
        .as_deref()
        == Some("on");
    let text = s(&n, "content_redacted");
    let packed = if packing && text.len() >= 200 {
        Some(compress(text.as_bytes())?)
    } else {
        None
    };
    db.execute_batch("BEGIN").map_err(err)?;
    let run = (|| {
        db.execute("INSERT INTO conversation_turns(turn_id,client,client_session_id,scope,cwd,happened_at,known_at,role,content_redacted,raw_sha256,redaction_count,source_path,source_ordinal,fingerprint,content_z) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",params![id,s(&n,"client"),s(&n,"client_session_id"),s(&n,"scope"),n["cwd"].as_str(),s(&n,"happened_at"),s(&n,"known_at"),s(&n,"role"),if packed.is_some(){""}else{text},s(&n,"raw_sha256"),n["redaction_count"].as_i64(),s(&n,"source_path"),n["source_ordinal"].as_i64(),hash(canonical(&n)),packed]).map_err(err)?;
        let revision = db.last_insert_rowid();
        if packed.is_some() {
            db.execute(
                "INSERT INTO conversation_turns_fts(rowid,content_redacted) VALUES(?1,?2)",
                params![revision, text],
            )
            .map_err(err)?;
        }
        Ok(json!({"turn_id":id,"revision":revision,"disposition":"RECORDED"}))
    })();
    db.execute_batch(if run.is_ok() { "COMMIT" } else { "ROLLBACK" })
        .map_err(err)?;
    run
}
pub fn forget_turns(db: &Connection, ids: &Value) -> Run<Value> {
    crate::writes::forget(db, &json!({"ids": ids, "capture": true}))
}
pub fn record_code(db: &Connection, change: &Value) -> Run<Value> {
    let mut n = normalize(
        change,
        &[
            "change_id",
            "project_id",
            "session_id",
            "workspace",
            "change_kind",
            "file_path",
            "language",
            "reason",
            "diff_ref",
        ],
        false,
    )?;
    if s(&n, "happened_at") > s(&n, "known_at") {
        return Err("CODE_CHANGE_AFTER_RECORDING".into());
    }
    for k in [
        "before_sha256",
        "after_sha256",
        "before_ref",
        "after_ref",
        "related_tests",
        "provenance",
    ] {
        n[k] = change[k].clone();
    }
    let mut bound = n.clone();
    bound["symbols"] = change["symbols"].clone();
    let fingerprint = hash(canonical(&bound));
    let id = s(&n, "change_id");
    if let Ok((revision, old)) = db.query_row(
        "SELECT revision,fingerprint FROM coding_changes WHERE change_id=?1",
        [id],
        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
    ) {
        if old != fingerprint {
            return Err("CODE_CHANGE_ID_COLLISION".into());
        }
        return Ok(json!({"change_id":id,"revision":revision,"disposition":"ALREADY_RECORDED"}));
    }
    db.execute_batch("BEGIN").map_err(err)?;
    let run = (|| {
        db.execute("INSERT INTO coding_changes(change_id,project_id,session_id,workspace,happened_at,known_at,change_kind,file_path,language,before_sha256,after_sha256,reason,related_tests_json,diff_ref,before_ref,after_ref,provenance_json,fingerprint) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18)",params![id,s(&n,"project_id"),s(&n,"session_id"),s(&n,"workspace"),s(&n,"happened_at"),s(&n,"known_at"),s(&n,"change_kind"),s(&n,"file_path"),s(&n,"language"),n["before_sha256"].as_str(),n["after_sha256"].as_str(),s(&n,"reason"),canonical(&n["related_tests"]),s(&n,"diff_ref"),n["before_ref"].as_str(),n["after_ref"].as_str(),canonical(&n["provenance"]),fingerprint]).map_err(err)?;
        let revision = db.last_insert_rowid();
        for symbol in change["symbols"].as_array().ok_or("symbols")? {
            db.execute(
                "INSERT INTO coding_change_symbols VALUES(?1,?2,?3,?4,?5,?6)",
                params![
                    id,
                    s(symbol, "name"),
                    s(symbol, "kind"),
                    s(symbol, "side"),
                    symbol["start_line"].as_i64(),
                    symbol["end_line"].as_i64()
                ],
            )
            .map_err(err)?;
        }
        Ok(json!({"change_id":id,"revision":revision,"disposition":"RECORDED"}))
    })();
    db.execute_batch(if run.is_ok() { "COMMIT" } else { "ROLLBACK" })
        .map_err(err)?;
    run
}

pub fn apply_code(db: &Connection, a: &Value, plan: &Value) -> Run<Value> {
    for write in plan["writes"].as_array().ok_or("writes")? {
        let path = Path::new(s(write, "path"));
        std::fs::create_dir_all(path.parent().ok_or("parent")?).map_err(err)?;
        if path.extension().and_then(|v| v.to_str()) == Some("blob") {
            if !path.exists() {
                let temp = path.with_extension(format!("blob.{}.tmp", std::process::id()));
                std::fs::write(&temp, s(write, "text")).map_err(err)?;
                std::fs::rename(temp, path).map_err(err)?;
            }
        } else {
            std::fs::write(
                path,
                s(write, "text").replace('\n', if cfg!(windows) { "\r\n" } else { "\n" }),
            )
            .map_err(err)?;
        }
    }
    let (mut recorded, mut changes) = (vec![], vec![]);
    for change in plan["changes"].as_array().ok_or("changes")? {
        let result = if let Ok(revision) = db.query_row(
            "SELECT revision FROM coding_changes WHERE change_id=?1",
            [s(change, "change_id")],
            |r| r.get::<_, i64>(0),
        ) {
            json!({"change_id":change["change_id"],"revision":revision,"disposition":"ALREADY_RECORDED"})
        } else {
            record_code(db, change)?
        };
        if result["disposition"] == "RECORDED" {
            let mut names = vec![];
            for symbol in change["symbols"].as_array().unwrap() {
                if !names.contains(&symbol["name"]) {
                    names.push(symbol["name"].clone());
                }
            }
            changes.push(json!({"change_id":change["change_id"],"change_kind":change["change_kind"],"file_path":change["file_path"],"symbols":names,"diff_ref":change["diff_ref"]}));
        }
        recorded.push(result);
    }
    let state = Path::new(s(a, "state_dir"));
    let path = state.join("coding-manifest.json");
    if plan["changed"] == true {
        crate::capture_files::atomic(&path, &plan["manifest"])?;
        let keep: Vec<_> = plan["manifest"]["files"]
            .as_object()
            .ok_or("files")?
            .values()
            .filter_map(|v| {
                Path::new(s(v, "blob_ref"))
                    .file_name()
                    .map(|v| v.to_owned())
            })
            .collect();
        for dir in std::fs::read_dir(state.join("blobs"))
            .into_iter()
            .flatten()
            .flatten()
        {
            for file in std::fs::read_dir(dir.path())
                .into_iter()
                .flatten()
                .flatten()
            {
                if !keep.contains(&file.file_name())
                    && file.path().extension().and_then(|v| v.to_str()) == Some("blob")
                {
                    std::fs::remove_file(file.path()).map_err(err)?;
                }
            }
        }
    }
    if plan["baseline"] == true {
        return Ok(
            json!({"status":"BASELINE_CREATED","file_count":plan["manifest"]["files"].as_object().unwrap().len(),"manifest":path_string(&path)}),
        );
    }
    Ok(
        json!({"status":if changes.is_empty(){"NO_CHANGES"}else{"CHANGES_RECORDED"},"change_count":changes.len(),"changes":changes,"record_results":recorded}),
    )
}
