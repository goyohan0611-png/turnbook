//! Immutable release bytes shared with the Python reference.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
fn err(e: impl std::fmt::Display) -> String { e.to_string() }
pub fn manifest() -> Value {
    serde_json::from_str(include_str!("../../../src/turnbook/librarian_manifest.json")).unwrap()
}
pub fn folder() -> PathBuf {
    crate::writes::home().join("models").join(manifest()["id"].as_str().unwrap())
}
pub fn verified(root: &Path) -> bool {
    manifest()["files"].as_array().unwrap().iter().all(|entry| {
        let path = root.join(entry["name"].as_str().unwrap());
        path.metadata().map_or(false, |m| Some(m.len()) == entry["size"].as_u64())
            && std::fs::read(path).map_or(false, |b|
                hex::encode(Sha256::digest(b)) == entry["sha256"].as_str().unwrap())
    })
}
pub fn prepare() -> Result<PathBuf, String> {
    let root = folder();
    let parent = root.parent().unwrap();
    std::fs::create_dir_all(parent).map_err(err)?;
    let _lock = crate::sharing_native::lock(&parent.join("librarian-round3.lock"))?;
    if verified(&root) { return Ok(root); }
    let staging = parent.join(format!("librarian-round3.partial-{}", crate::core_wire::random_hex(8)));
    let result = (|| {
        std::fs::create_dir(&staging).map_err(err)?;
        let spec = manifest();
        for entry in spec["files"].as_array().unwrap() {
            let name = entry["name"].as_str().unwrap();
            let target = staging.join(name);
            if let Some(source) = std::env::var_os("TURNBOOK_LIBRARIAN_SOURCE").filter(|s| !s.is_empty()) {
                std::fs::copy(PathBuf::from(source).join(name), &target).map_err(err)?;
            } else {
                crate::bootstrap::download(&format!("{}/{name}", spec["release_url"].as_str().unwrap()), &target)?;
            }
        }
        if !verified(&staging) { return Err("LIBRARIAN_CHECKSUM_MISMATCH".into()); }
        if root.exists() { std::fs::remove_dir_all(&root).map_err(err)?; }
        std::fs::rename(&staging, &root).map_err(err)?;
        Ok(root)
    })();
    let _ = std::fs::remove_dir_all(&staging);
    result
}
