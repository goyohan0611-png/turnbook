//! Atomic state publication, shared by capture callbacks and scheduling.
use serde_json::Value;
use std::path::Path;

pub fn atomic(path: &Path, value: &Value) -> Result<(), String> {
    let parent = path.parent().ok_or("json parent")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let text = format!(
        "{}\n",
        serde_json::to_string_pretty(value).map_err(|e| e.to_string())?
    );
    let text = if cfg!(windows) {
        text.replace('\n', "\r\n")
    } else {
        text
    };
    std::fs::write(&temp, text).map_err(|e| e.to_string())?;
    for attempt in 0..50 {
        match std::fs::rename(&temp, path) {
            Ok(()) => return Ok(()),
            Err(e) if attempt == 49 => return Err(e.to_string()),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(20)),
        }
    }
    unreachable!()
}
