//! Document and code watcher plans. No database effects; the capture writer applies a
//! prepared plan before advancing the state file. Blob and patch paths are content-bound.
use crate::{capture_diff, meaning::py_strip, redact, temporal, writes::canonical};
use rustpython_parser::{ast, ast::Ranged, Parse};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub fn hash(s: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(s.as_ref()))
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
fn read_json(path: &Path) -> Value {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(json!({}))
}
pub fn path_string(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}
pub fn resolve(p: &Path) -> PathBuf {
    let p = std::fs::canonicalize(p).unwrap_or_else(|_| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap().join(p)
        }
    });
    #[cfg(windows)]
    {
        return PathBuf::from(
            p.to_string_lossy()
                .strip_prefix(r"\\?\")
                .unwrap_or(&p.to_string_lossy()),
        );
    }
    #[cfg(not(windows))]
    {
        p
    }
}
fn stamp(info: &std::fs::Metadata) -> Option<(u64, u64)> {
    Some((
        info.modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_nanos()
            .try_into()
            .ok()?,
        info.len(),
    ))
}
/// CPython's stat float is seconds + nanoseconds * 1e-9, with two roundings.
/// datetime.fromtimestamp splits that float before rounding its fraction half-even.
/// Multiplying the full epoch by 1e6 loses a different bit at modern epochs.
pub fn python_mtime(seconds: i64, nanoseconds: u32) -> (i64, i64) {
    let value = seconds as f64 + nanoseconds as f64 * 1e-9;
    let integral = value.trunc() as i64;
    let micros = ((value - value.trunc()) * 1e6).round_ties_even() as i64;
    (integral + micros.div_euclid(1_000_000), micros.rem_euclid(1_000_000))
}
fn entries(path: &Path) -> Vec<PathBuf> {
    // Windows os.scandir and read_dir both use the filesystem enumeration order.
    std::fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect()
}
fn suffix(p: &Path) -> String {
    p.extension()
        .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
        .unwrap_or_default()
}
fn decode(raw: &[u8], encoding: &str) -> String {
    let bytes = raw.strip_prefix(&[239, 187, 191]).unwrap_or(raw);
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }
    if encoding != "utf-8" {
        let enc = if ["cp949", "ms949", "uhc"].contains(&encoding.to_lowercase().as_str()) {
            Some(encoding_rs::EUC_KR)
        } else {
            encoding_rs::Encoding::for_label(encoding.as_bytes())
        };
        if let Some(enc) = enc {
            if let Some(text) = enc.decode_without_bom_handling_and_without_replacement(raw) {
                return text.into_owned();
            }
        }
    }
    String::from_utf8_lossy(raw).into_owned()
}

pub fn sections(text: &str) -> Vec<(String, String)> {
    fn close(out: &mut Vec<(String, String)>, trail: &[(usize, String)], body: &mut Vec<String>) {
        let joined = body.join("\n");
        let joined = py_strip(&joined);
        if !joined.is_empty() {
            let path = trail
                .iter()
                .map(|(_, s)| s.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            let mut current = String::new();
            let re = regex::Regex::new(r"\n[\s\x1c-\x1f]*\n").unwrap();
            let blocks = if joined.chars().count() <= 4000 {
                vec![joined]
            } else {
                re.split(joined).collect()
            };
            for block in blocks {
                if !current.is_empty() && current.chars().count() + block.chars().count() > 4000 {
                    out.push((path.clone(), std::mem::take(&mut current)));
                }
                if !current.is_empty() {
                    current += "\n\n";
                }
                current += block;
            }
            if !current.is_empty() {
                out.push((path, current));
            }
        }
        body.clear();
    }
    let re =
        fancy_regex::Regex::new(r"^(#{1,6})[\s\x1c-\x1f]+(.+?)[\s\x1c-\x1f]*#*[\s\x1c-\x1f]*$")
            .unwrap();
    let (mut out, mut trail, mut body) = (vec![], vec![], vec![]);
    let mut fenced = false;
    for line in capture_diff::lines(text, false) {
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") {
            fenced = !fenced;
        }
        let m = if fenced {
            None
        } else {
            re.captures(&line).ok().flatten()
        };
        if let Some(m) = m {
            close(&mut out, &trail, &mut body);
            let level = m[1].len();
            trail.retain(|(l, _)| *l < level);
            trail.push((level, m[2].into()));
        } else {
            body.push(line);
        }
    }
    close(&mut out, &trail, &mut body);
    out
}

pub fn documents(a: &Value) -> Result<Value, String> {
    let state_path = Path::new(s(a, "state_path"));
    let mut state = read_json(state_path);
    let mut seen = HashSet::new();
    let mut turns = vec![];
    let mut replaced = vec![];
    let mut changed = false;
    let mut files = vec![];
    fn walk(root: &Path, path: &Path, out: &mut Vec<(PathBuf, PathBuf)>) {
        let paths = entries(path);
        for p in &paths {
            if !p.is_dir() && [".md", ".markdown", ".txt", ".rst"].contains(&suffix(p).as_str()) {
                out.push((root.to_path_buf(), p.clone()));
            }
        }
        for p in paths {
            let n = p.file_name().unwrap().to_string_lossy();
            if p.is_dir()
                && !p.is_symlink()
                && !n.starts_with('.')
                && ![
                    "node_modules",
                    "venv",
                    "__pycache__",
                    "dist",
                    "build",
                    "target",
                    "site-packages",
                ]
                .contains(&n.as_ref())
            {
                walk(root, &p, out);
            }
        }
    }
    for root in a["roots"].as_array().ok_or("roots")? {
        let root = resolve(Path::new(root.as_str().ok_or("root")?));
        walk(&root, &root, &mut files);
    }
    let now = s(a, "now");
    for (root, path) in files {
        let key = path_string(&path);
        seen.insert(key.clone());
        let Ok(info) = path.metadata() else { continue };
        let Some((mtime, size)) = stamp(&info) else {
            continue;
        };
        let mark = json!([mtime, size]);
        if size > 2_000_000 || state[&key]["stamp"] == mark {
            continue;
        }
        let Ok(raw) = std::fs::read(&path) else {
            continue;
        };
        changed = true;
        let text = decode(&raw, a["encoding"].as_str().unwrap_or("utf-8"));
        let name = path
            .strip_prefix(root.parent().unwrap_or(&root))
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let mut ids = vec![];
        for (ordinal, (heading, body)) in sections(&redact::strip_private(&text))
            .into_iter()
            .enumerate()
        {
            let content = if heading.is_empty() {
                format!("{name}\n\n{body}")
            } else {
                format!("{name} > {heading}\n\n{body}")
            };
            let (cleaned, count) = redact::redact(&content, a["mask"] != false, false)
                .ok_or("unsupported_redaction")?;
            if cleaned.is_empty() {
                continue;
            }
            let raw_hash = hash(&content);
            let id = format!("document-{}", hash(format!("{key}\0{raw_hash}")));
            ids.push(id.clone());
            let scope = path
                .ancestors()
                .skip(1)
                .find_map(|p| {
                    a["workspace_scopes"]
                        .get(path_string(p))
                        .and_then(Value::as_str)
                })
                .unwrap_or("global");
            // datetime.fromtimestamp rounds the platform's double seconds to microseconds.
            let (seconds, micros) = python_mtime((mtime / 1_000_000_000) as i64,
                                                (mtime % 1_000_000_000) as u32);
            let at = if state.get(&key).is_some() {
                now.to_string()
            } else {
                temporal::format(
                    seconds + a["utc_offset"].as_i64().unwrap_or(temporal::offset()),
                    micros,
                )
                .ok_or("time")?
            };
            turns.push(json!({"turn_id":id,"client":"document","client_session_id":key,"scope":scope,"cwd":path_string(&root),"happened_at":at,"known_at":now,"role":"document","content_redacted":cleaned,"raw_sha256":raw_hash,"redaction_count":count,"source_path":key,"source_ordinal":ordinal}));
        }
        if let Some(old) = state[&key]["ids"].as_array() {
            replaced.extend(
                old.iter()
                    .filter(|i| !ids.iter().any(|id| *i == id))
                    .cloned(),
            );
        }
        state[&key] = json!({"stamp":mark,"ids":ids});
    }
    let removed: Vec<_> = state
        .as_object()
        .ok_or("state")?
        .keys()
        .filter(|k| !seen.contains(*k))
        .cloned()
        .collect();
    for key in removed {
        replaced.extend(state[&key]["ids"].as_array().ok_or("ids")?.clone());
        state.as_object_mut().unwrap().remove(&key);
        changed = true;
    }
    Ok(
        json!({"state":state,"turns":turns,"replaced":replaced,"changed":changed,"files":seen.len()}),
    )
}

fn symbols(text: &str) -> Vec<Value> {
    fn visit(body: &[ast::Stmt], text: &str, prefix: &str, out: &mut Vec<Value>) {
        for node in body {
            let (name, kind, body) = match node {
                ast::Stmt::FunctionDef(n) => (n.name.as_str(), "FUNCTION", &n.body),
                ast::Stmt::AsyncFunctionDef(n) => (n.name.as_str(), "FUNCTION", &n.body),
                ast::Stmt::ClassDef(n) => (n.name.as_str(), "CLASS", &n.body),
                _ => continue,
            };
            let name = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}.{name}")
            };
            let start = u32::from(node.start()) as usize;
            let end = u32::from(node.end()) as usize;
            let line = |p: usize| text[..p].bytes().filter(|b| *b == b'\n').count() + 1;
            out.push(
                json!({"name":name,"kind":kind,"start_line":line(start),"end_line":line(end)}),
            );
            visit(body, text, &name, out);
        }
    }
    let mut out = vec![];
    if let Ok(tree) = ast::Suite::parse(text, "<capture>") {
        visit(&tree, text, "", &mut out);
    }
    out
}
fn affected(path: &str, before: &str, after: &str) -> Vec<Value> {
    if !path.to_lowercase().ends_with(".py") {
        return vec![];
    }
    let (old, new) = (
        capture_diff::lines(before, false),
        capture_diff::lines(after, false),
    );
    let ops = capture_diff::opcodes(&old, &new);
    let mut out = vec![];
    for (side, text, old_side) in [("BEFORE", before, true), ("AFTER", after, false)] {
        for mut symbol in symbols(text) {
            let lo = symbol["start_line"].as_u64().unwrap() as usize;
            let hi = symbol["end_line"].as_u64().unwrap() as usize;
            if ops.iter().any(|o| {
                o.tag != "equal" && {
                    let (a, b) = if old_side { (o.a, o.b) } else { (o.c, o.d) };
                    a < b && a < hi && b >= lo
                }
            }) {
                symbol["side"] = json!(side);
                if let Some(i) = out.iter().position(|v: &Value| {
                    v["name"] == symbol["name"] && v["side"] == symbol["side"]
                }) {
                    out[i] = symbol;
                } else {
                    out.push(symbol);
                }
            }
        }
    }
    if out.is_empty() && ops.iter().any(|o| o.tag != "equal") {
        out.push(json!({"name":"<module>","kind":"MODULE","start_line":1,"end_line":new.len().max(1),"side":"AFTER"}));
    }
    out
}

pub fn coding(a: &Value) -> Result<Value, String> {
    let workspace = resolve(Path::new(s(a, "workspace")));
    if !workspace.is_dir() {
        return Err("CODING_WORKSPACE_NOT_FOUND".into());
    }
    let state_dir = resolve(Path::new(s(a, "state_dir")));
    let old = read_json(&state_dir.join("coding-manifest.json"));
    let suffixes = a["suffixes"].as_array().ok_or("suffixes")?;
    let excluded = a["excluded_parts"].as_array().ok_or("excluded")?;
    let baseline = a["baseline"] == true;
    if !baseline
        && (old["capture_version"] != "coding-memory-v0.1"
            || old["project_id"] != a["project_id"]
            || old["workspace"] != path_string(&workspace)
            || old["suffixes"] != a["suffixes"]
            || old["excluded_parts"] != a["excluded_parts"]
            || !old["files"].is_object())
    {
        return Err("CODING_MANIFEST_SCOPE_OR_VERSION_MISMATCH".into());
    }
    let mut current = json!({});
    let mut writes = vec![];
    let previous = if baseline {
        json!({})
    } else {
        old["files"].clone()
    };
    fn walk(
        path: &Path,
        state: &Path,
        suffixes: &[Value],
        excluded: &[Value],
        out: &mut Vec<PathBuf>,
    ) {
        let paths = entries(path);
        for p in &paths {
            if !p.is_dir()
                && suffixes.contains(&json!(suffix(p)))
                && !excluded.contains(&json!(p.file_name().unwrap().to_string_lossy()))
            {
                out.push(p.clone());
            }
        }
        for p in paths {
            let Ok(m) = p.symlink_metadata() else {
                continue;
            };
            #[cfg(windows)]
            let reparse = {
                use std::os::windows::fs::MetadataExt;
                m.file_attributes() & 0x400 != 0
            };
            #[cfg(not(windows))]
            let reparse = false;
            if m.is_dir()
                && !m.is_symlink()
                && !reparse
                && p != state
                && !excluded.contains(&json!(p.file_name().unwrap().to_string_lossy()))
                && !p.join("pyvenv.cfg").exists()
            {
                walk(&p, state, suffixes, excluded, out);
            }
        }
    }
    let mut paths = vec![];
    walk(&workspace, &state_dir, suffixes, excluded, &mut paths);
    for path in paths {
        let Ok(info) = path.symlink_metadata() else {
            continue;
        };
        if !info.is_file() || info.len() > 2 * 1024 * 1024 {
            continue;
        }
        let Some((mtime, _)) = stamp(&info) else {
            continue;
        };
        let rel = path
            .strip_prefix(&workspace)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let known = &previous[&rel];
        if known.is_object() && known["size"] == info.len() && known["mtime_ns"] == mtime {
            current[&rel] = known.clone();
            continue;
        }
        let Ok(raw) = std::fs::read(&path) else {
            continue;
        };
        if raw.len() > 2 * 1024 * 1024 || raw.contains(&0) {
            continue;
        }
        let text = decode(&raw, "utf-8");
        let (cleaned, _) =
            redact::redact(&text, a["mask"] != false, true).ok_or("unsupported_redaction")?;
        let digest = hash(&cleaned);
        let target = state_dir
            .join("blobs")
            .join(&digest[..2])
            .join(format!("{digest}.blob"));
        writes.push(json!({"path":path_string(&target),"text":cleaned}));
        current[&rel] = json!({"sha256":hash(&raw),"size":raw.len(),"blob_ref":path_string(&target),"mtime_ns":mtime});
    }
    let now = s(a, "now");
    let since = old["written_at"].as_str().unwrap_or(now);
    let mut changes = vec![];
    let all: BTreeSet<_> = previous
        .as_object()
        .unwrap()
        .keys()
        .chain(current.as_object().unwrap().keys())
        .collect();
    for path in all {
        let (before, after) = (&previous[path], &current[path]);
        if baseline
            || [before, after]
                .iter()
                .any(|v| v["size"].as_u64().unwrap_or(0) > 2 * 1024 * 1024)
            || before.is_object() && after.is_object() && before["sha256"] == after["sha256"]
            || after.is_null() && workspace.join(path).exists()
        {
            continue;
        }
        let text = |v: &Value| -> Result<String, String> {
            if v.is_null() {
                return Ok(String::new());
            }
            let p = s(v, "blob_ref");
            let text = if let Some(w) = writes.iter().find(|w| w["path"] == p) {
                s(w, "text").to_string()
            } else {
                decode(&std::fs::read(p).map_err(|e| e.to_string())?, "utf-8")
            };
            Ok(redact::redact(&text, a["mask"] != false, true)
                .ok_or("unsupported_redaction")?
                .0)
        };
        let (bt, at) = (text(before)?, text(after)?);
        let syms = affected(path, &bt, &at);
        let binding = json!({"project_id":a["project_id"],"session_id":a["session_id"],"file_path":path,"before":before["sha256"],"after":after["sha256"],"reason":a["reason"],"since":since});
        let id = format!("code-change-{}", hash(canonical(&binding)));
        let diff = state_dir.join("diffs").join(format!("{id}.patch"));
        let kind = if before.is_null() {
            "ADDED"
        } else if after.is_null() {
            "DELETED"
        } else {
            "MODIFIED"
        };
        writes.push(json!({"path":path_string(&diff),"text":capture_diff::unified(path,&bt,&at)}));
        changes.push(json!({"change_id":id,"project_id":a["project_id"],"session_id":a["session_id"],"workspace":path_string(&workspace),"happened_at":now,"known_at":now,"change_kind":kind,"file_path":path,"language":suffix(Path::new(path)).trim_start_matches('.'),"before_sha256":before["sha256"],"after_sha256":after["sha256"],"reason":a["reason"],"related_tests":a["related_tests"],"symbols":syms,"diff_ref":path_string(&diff),"before_ref":before["blob_ref"],"after_ref":after["blob_ref"],"provenance":{"source_type":"workspace-snapshot-diff","source_ref":path}}));
    }
    let manifest = json!({"capture_version":"coding-memory-v0.1","project_id":a["project_id"],"workspace":path_string(&workspace),"suffixes":suffixes,"excluded_parts":excluded,"files":current,"written_at":now});
    Ok(
        json!({"manifest":manifest,"writes":writes,"changes":changes,"changed":baseline||current!=previous,"baseline":baseline}),
    )
}
