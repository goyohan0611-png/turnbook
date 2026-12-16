//! Read-only graph/timeline/work export, using the same page and pinned library as Python.
use rusqlite::Connection;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}
fn table(db: &Connection, name: &str) -> bool {
    db.query_row(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
        [name],
        |_| Ok(()),
    )
    .is_ok()
}
fn column(db: &Connection, table: &str, name: &str) -> bool {
    db.prepare(&format!("PRAGMA table_info({table})"))
        .ok()
        .and_then(|mut q| {
            q.query_map([], |r| r.get::<_, String>(1))
                .ok()
                .map(|rows| rows.filter_map(Result::ok).any(|v| v == name))
        })
        .unwrap_or(false)
}
const PALETTE: [&str; 12] = [
    "#ff6b6b", "#ffd93d", "#6bcB77", "#4d96ff", "#c77dff", "#ff9f1c", "#2ec4b6", "#f15bb5",
    "#9ef01a", "#00bbf9", "#fee440", "#e07a5f",
];
fn graph(
    db: &Connection,
    limit: i64,
    text: bool,
) -> Run<(Vec<Value>, Vec<Value>, HashMap<String, Vec<String>>)> {
    if !table(db, "associative_engrams") {
        return Ok((vec![], vec![], HashMap::new()));
    }
    let turns = if table(db, "conversation_turns") {
        "conversation_turns"
    } else {
        "(SELECT '' turn_id,'' content_redacted,'' role WHERE 0)"
    };
    let memories = if table(db, "local_brain_memories") {
        "local_brain_memories"
    } else {
        "(SELECT '' memory_id,'' title,'' content WHERE 0)"
    };
    let packed = if column(db, "conversation_turns", "content_z") {
        "t.content_z"
    } else {
        "NULL"
    };
    let mut query=db.prepare(&format!("SELECT e.engram_id,e.source_kind,e.scope,e.happened_at,COALESCE(t.content_redacted,m.title||': '||m.content,''),COALESCE(t.role,''),{packed} FROM associative_engrams e LEFT JOIN {turns} t ON e.source_kind='CONVERSATION' AND t.turn_id=e.source_id LEFT JOIN {memories} m ON e.source_kind='LOCAL_MEMORY' AND m.memory_id=e.source_id WHERE e.source_kind!='DEVELOPMENT_EVENT' ORDER BY e.happened_at DESC LIMIT ?1")).map_err(err)?;
    let rows = query
        .query_map([limit], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<Vec<u8>>>(6)?,
            ))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    let keep = rows.iter().map(|r| r.0.clone()).collect::<HashSet<_>>();
    let mut nodes = vec![];
    for (id, kind, scope, when, plain, role, compressed) in rows {
        let mut node = json!({"id":id,"kind":kind,"scope":scope,"when":cut(&when,16),"role":role});
        if text {
            let plain = crate::meaning::unpack(Some(plain), compressed);
            node["text"] = json!(cut(
                &plain
                    .split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" "),
                160
            ));
        }
        nodes.push(node);
    }
    let mut query=db.prepare("SELECT source_engram_id,target_engram_id,relation,weight FROM (SELECT *,ROW_NUMBER() OVER(PARTITION BY source_engram_id ORDER BY weight DESC,evidence_count DESC) AS n FROM associative_edges WHERE relation='SHARED_CUE') WHERE n<=?1 UNION ALL SELECT source_engram_id,target_engram_id,relation,weight FROM associative_edges WHERE relation!='SHARED_CUE'").map_err(err)?;
    let edges = query
        .query_map([3], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, f64>(3)?,
            ))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    let mut seen = HashSet::new();
    let mut links = vec![];
    for (source, target, relation, weight) in edges {
        let pair = if source < target {
            (source.clone(), target.clone())
        } else {
            (target.clone(), source.clone())
        };
        if source != target && keep.contains(&source) && keep.contains(&target) && seen.insert(pair)
        {
            let rounded = format!("{weight:.3}").parse::<f64>().map_err(err)?;
            links.push(json!({"source":source,"target":target,"kind":relation,"weight":rounded}));
        }
    }
    let mut terms: HashMap<String, Vec<String>> = HashMap::new();
    let mut query = db
        .prepare("SELECT term,engram_id FROM associative_terms")
        .map_err(err)?;
    for row in query
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(err)?
    {
        let (term, id) = row.map_err(err)?;
        if keep.contains(&id) {
            terms.entry(id).or_default().push(term);
        }
    }
    Ok((nodes, links, terms))
}
fn counts<I: IntoIterator<Item = String>>(items: I) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = vec![];
    for item in items {
        if let Some(v) = out.iter_mut().find(|v| v.0 == item) {
            v.1 += 1
        } else {
            out.push((item, 1));
        }
    }
    out
}
fn digit(c: char) -> bool {
    static RANGES: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    let ranges = RANGES.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/unicode-digit-ranges.json")).unwrap()
    });
    ranges.iter().any(|(a, b)| (*a..=*b).contains(&(c as u32)))
}
fn regions(
    nodes: &mut [Value],
    links: &[Value],
    terms: &HashMap<String, Vec<String>>,
) -> Vec<Value> {
    let mut neighbours: HashMap<String, Vec<(String, f64)>> = HashMap::new();
    for link in links {
        let a = link["source"].as_str().unwrap();
        let b = link["target"].as_str().unwrap();
        let w = link["weight"].as_f64().unwrap();
        neighbours.entry(a.into()).or_default().push((b.into(), w));
        neighbours.entry(b.into()).or_default().push((a.into(), w));
    }
    let mut label = nodes
        .iter()
        .map(|n| {
            let id = n["id"].as_str().unwrap().to_string();
            (id.clone(), id)
        })
        .collect::<HashMap<_, _>>();
    for _ in 0..12 {
        let mut changed = 0;
        for node in nodes.iter() {
            let id = node["id"].as_str().unwrap();
            let mut votes: Vec<(String, f64)> = vec![];
            for (other, w) in neighbours.get(id).into_iter().flatten() {
                let key = &label[other];
                if let Some(v) = votes.iter_mut().find(|v| &v.0 == key) {
                    v.1 += w
                } else {
                    votes.push((key.clone(), *w));
                }
            }
            if let Some(best) = votes
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            {
                if label[id] != best.0 {
                    label.insert(id.into(), best.0.clone());
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    let mut top = counts(
        nodes
            .iter()
            .map(|n| label[n["id"].as_str().unwrap()].clone()),
    );
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let top = top.into_iter().take(12).map(|v| v.0).collect::<Vec<_>>();
    for _ in 0..6 {
        for node in nodes.iter() {
            let id = node["id"].as_str().unwrap();
            if top.contains(&label[id]) {
                continue;
            }
            let mut votes: Vec<(String, f64)> = vec![];
            for (other, w) in neighbours.get(id).into_iter().flatten() {
                let key = &label[other];
                if top.contains(key) {
                    if let Some(v) = votes.iter_mut().find(|v| &v.0 == key) {
                        v.1 += w
                    } else {
                        votes.push((key.clone(), *w));
                    }
                }
            }
            let mut best: Option<&(String, f64)> = None;
            for v in &votes {
                if best.map_or(true, |b| v.1 > b.1) {
                    best = Some(v)
                }
            }
            if let Some(best) = best {
                label.insert(id.into(), best.0.clone());
            }
        }
    }
    let unique = |id: &str| {
        let mut out = vec![];
        for term in terms.get(id).into_iter().flatten() {
            if !out.contains(term) {
                out.push(term.clone());
            }
        }
        out
    };
    let global = counts(nodes.iter().flat_map(|n| unique(n["id"].as_str().unwrap())));
    let mut legend = vec![];
    for (index, region) in top.iter().enumerate() {
        let members = nodes
            .iter()
            .filter(|n| &label[n["id"].as_str().unwrap()] == region)
            .collect::<Vec<_>>();
        let local = counts(
            members
                .iter()
                .flat_map(|n| unique(n["id"].as_str().unwrap())),
        );
        let mut scores = local
            .into_iter()
            .filter(|(term, n)| term.chars().count() > 1 && *n > 1 && !term.chars().any(digit))
            .map(|(term, n)| {
                let g = global.iter().find(|v| v.0 == term).unwrap().1;
                (term, n as f64 * (nodes.len() as f64 / g as f64).ln())
            })
            .collect::<Vec<_>>();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        legend.push(json!({"color":PALETTE[index],"size":members.len(),"words":scores.iter().take(3).map(|v|&v.0).collect::<Vec<_>>() }));
    }
    for node in nodes {
        let id = node["id"].as_str().unwrap().to_string();
        node["region"] = json!(top
            .iter()
            .position(|r| r == &label[&id])
            .map(|n| n as i64)
            .unwrap_or(-1));
        node["degree"] = json!(neighbours.get(&id).map_or(0, Vec::len));
    }
    legend
}
fn timeline(db: &Connection, limit: i64, text: bool) -> Run<Vec<Value>> {
    if !text || !table(db, "conversation_turns") {
        return Ok(vec![]);
    }
    let packed = if column(db, "conversation_turns", "content_z") {
        "content_z"
    } else {
        "NULL"
    };
    let mut q=db.prepare(&format!("SELECT client,client_session_id,scope,happened_at,role,content_redacted,{packed} FROM conversation_turns WHERE role IN('user','assistant') ORDER BY happened_at DESC,revision DESC LIMIT ?1")).map_err(err)?;
    let result = q.query_map([limit],|r|{let plain=crate::meaning::unpack(r.get(5)?,r.get(6)?);Ok(json!({"app":r.get::<_,String>(0)?,"session":r.get::<_,String>(1)?,"scope":r.get::<_,String>(2)?,"when":r.get::<_,String>(3)?,"role":r.get::<_,String>(4)?,"text":cut(&plain,1600),"work":crate::meaning::py_strip(&plain).starts_with("Did:")}))}).map_err(err)?.collect::<Result<Vec<_>,_>>().map_err(err);
    result
}
fn work(db: &Connection, text: bool) -> Run<Vec<Value>> {
    if !text || !table(db, "work_items") {
        return Ok(vec![]);
    }
    let mut q = db.prepare("SELECT packet FROM work_items").map_err(err)?;
    let mut packets = vec![];
    for row in q.query_map([], |r| r.get::<_, String>(0)).map_err(err)? {
        let p: Value = serde_json::from_str(&row.map_err(err)?).map_err(err)?;
        if ["ACTIVE", "READY", "PAUSED"].contains(&p["state"].as_str().unwrap_or("")) {
            packets.push(p);
        }
    }
    packets.sort_by(|a, b| {
        b["updated_at"]
            .as_str()
            .unwrap_or("")
            .cmp(a["updated_at"].as_str().unwrap_or(""))
    });
    Ok(packets
        .into_iter()
        .take(20)
        .map(|p| {
            let mut out = json!({});
            for (k, v) in p.as_object().unwrap() {
                if [
                    "workspace",
                    "task",
                    "state",
                    "owner",
                    "assigned_to",
                    "objective",
                    "next_action",
                    "summary",
                    "depends_on",
                    "updated_at",
                    "taken_over",
                ]
                .contains(&k.as_str())
                {
                    out[k] = v.clone();
                }
            }
            out
        })
        .collect())
}
pub fn data(path: &Path, limit: i64, text: bool) -> Run<Value> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    let db = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(err)?;
    let (mut nodes, links, terms) = graph(&db, limit, text)?;
    let mut legend = regions(&mut nodes, &links, &terms);
    if !text {
        for region in &mut legend {
            region["words"] = json!([]);
        }
    }
    let since = cut(
        nodes
            .iter()
            .filter_map(|n| n["when"].as_str().filter(|s| !s.is_empty()))
            .min()
            .unwrap_or(""),
        10,
    );
    Ok(
        json!({"nodes":nodes,"links":links,"regions":legend,"since":since,"timeline":timeline(&db,limit,text)?,"work":work(&db,text)?,"textIncluded":text}),
    )
}
fn library(inline: bool) -> String {
    let constants: Value =
        serde_json::from_str(include_str!("../assets/view-library.json")).unwrap();
    let url = constants["LIBRARY"].as_str().unwrap();
    let fallback = format!(
        "<script src=\"{url}\" integrity=\"{}\" crossorigin=\"anonymous\"></script>",
        constants["LIBRARY_SRI"].as_str().unwrap()
    );
    if !inline {
        return fallback;
    }
    let path = crate::writes::home().join("vendor").join(
        url.rsplit('/')
            .next()
            .unwrap()
            .replace(".min.js", "-1.73.3.min.js"),
    );
    let valid = |bytes: &[u8]| {
        hex::encode(Sha256::digest(bytes)) == constants["LIBRARY_SHA256"].as_str().unwrap()
    };
    if let Ok(bytes) = std::fs::read(&path) {
        if valid(&bytes) {
            return format!(
                "<script>{}</script>",
                String::from_utf8_lossy(&bytes).replace("</script", "<\\/script")
            );
        }
        let _ = std::fs::remove_file(&path);
    }
    let mut c = std::process::Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
    c.args(["--fail", "--location", "--silent", "--max-time", "60", url])
        .stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000 | 0x00004000);
    }
    if let Ok(out) = c.output() {
        if out.status.success() && valid(&out.stdout) {
            let _ = std::fs::create_dir_all(path.parent().unwrap());
            let _ = std::fs::write(&path, &out.stdout);
            return format!(
                "<script>{}</script>",
                String::from_utf8_lossy(&out.stdout).replace("</script", "<\\/script")
            );
        }
    }
    fallback
}
pub fn build(db: &Path, out: &Path, limit: i64, text: bool, inline: bool) -> Run<Value> {
    let data = data(db, limit, text)?;
    let serialized = crate::projects::py_json(&data).replace('<', "\\u003c");
    let page = include_str!("../assets/brain.html")
        .replace("\r\n", "\n")
        .replace("__DATA__", &serialized)
        .replace("__LIBRARY__", &library(inline));
    std::fs::create_dir_all(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )
    .map_err(err)?;
    std::fs::write(out, crate::sharing_native::text_newlines(&page)).map_err(err)?;
    Ok(
        json!({"file":out.to_string_lossy(),"nodes":data["nodes"].as_array().unwrap().len(),"links":data["links"].as_array().unwrap().len(),"regions":data["regions"].as_array().unwrap().len()}),
    )
}
pub fn main() -> i32 {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let option = |key: &str| {
        args.iter()
            .position(|a| a == key)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "turnbook-view [--limit N] [--no-text] [--out FILE] [--no-open] [--cdn] [--db FILE]"
        );
        return 0;
    }
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" | "--out" | "--limit" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for {}", args[i]);
                    return 2;
                }
                if args[i] == "--limit" && args[i + 1].parse::<i64>().is_err() {
                    eprintln!("invalid integer for --limit");
                    return 2;
                }
                i += 2
            }
            "--no-text" | "--no-open" | "--cdn" | "--json" => i += 1,
            _ => {
                eprintln!("unknown argument: {}", args[i]);
                return 2;
            }
        }
    }
    let db = option("--db")
        .or_else(|| std::env::var("TURNBOOK_DB").ok())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::writes::home().join("development.sqlite"));
    let out = option("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::writes::home().join("brain.html"));
    let limit = option("--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4000);
    let text = !args.iter().any(|a| a == "--no-text");
    match build(&db, &out, limit, text, !args.iter().any(|a| a == "--cdn")) {
        Ok(v) => {
            if args.iter().any(|a| a == "--json") {
                println!("{}", v)
            } else {
                println!(
                    "{} memories, {} links, {} regions -> {}",
                    v["nodes"],
                    v["links"],
                    v["regions"],
                    out.display()
                );
            }
            if !args.iter().any(|a| a == "--no-open") {
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    let _ = std::process::Command::new("explorer.exe")
                        .arg(&out)
                        .creation_flags(0x08000000)
                        .spawn();
                }
                #[cfg(not(windows))]
                {
                    let _ = std::process::Command::new(if cfg!(target_os = "macos") {
                        "open"
                    } else {
                        "xdg-open"
                    })
                    .arg(&out)
                    .spawn();
                }
            }
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}
