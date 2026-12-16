//! MCP gather/recall/context. Reads only: sharing and unsupported inputs stay with Python.
use crate::{librarian, meaning, memory, packet, rerank, temporal, text};
use crate::packet::Brain;
use rusqlite::{params, params_from_iter, Connection};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

fn home() -> PathBuf {
    if let Some(h) = std::env::var_os("TURNBOOK_HOME").filter(|s| !s.is_empty()) { return h.into(); }
    let base = PathBuf::from(std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME")).unwrap_or_default());
    let (new, old) = (base.join(".turnbook"), base.join(".graph-mind"));
    if old.is_dir() && !new.exists() { old } else { new }
}

pub fn shared() -> bool {
    if std::env::var_os("TURNBOOK_FOLDER").map_or(false, |v| !v.is_empty()) { return true; }
    let path = std::env::var_os("TURNBOOK_CONFIG").filter(|s| !s.is_empty())
        .map(PathBuf::from).unwrap_or_else(|| home().join("config.json"));
    std::fs::read_to_string(path).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .map_or(false, |v| match &v["memory_folder"] {
            Value::Null | Value::Bool(false) => false,
            Value::String(s) => !s.is_empty(),
            _ => true,
        })
}

fn string<'a>(a: &'a Value, key: &str, default: &'a str) -> &'a str {
    a[key].as_str().unwrap_or(default)
}
fn cut(s: &str, n: usize) -> String { s.chars().take(n).collect() }
fn scopes(a: &Value) -> Option<Vec<String>> {
    match a.get("scopes") {
        None | Some(Value::Null) => Some(vec![]),
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().map(str::to_string)).collect(),
        _ => None,
    }
}

/// SDK validation stays in Python when types/coercions or value constraints need its errors.
fn valid(a: &Value, context: bool) -> bool {
    if !a.is_object() { return false; }
    for k in ["query", "entity", "since", "around", "as_of", "knowledge_cutoff", "source", "policy"] {
        if let Some(v) = a.get(k) {
            if !v.is_string() && (!v.is_null() || k == "query" || k == "policy") { return false; }
        }
    }
    for k in ["recent", "about_assistant"] {
        if let Some(v) = a.get(k) { if !v.is_boolean() { return false; } }
    }
    if let Some(v) = a.get("limit") { if !v.as_u64().map_or(false, |n| (1..=500).contains(&n)) { return false; } }
    if context {
        if a["query"].as_str().map_or(true, |s| meaning::py_strip(s).is_empty()) { return false; }
        if !["auto", "always", "never"].contains(&string(a, "policy", "always")) { return false; }
        if let Some(v) = a.get("max_chars") { if !v.as_u64().map_or(false, |n| (256..=200000).contains(&n)) { return false; } }
    }
    scopes(a).is_some()
}

fn route(query: &str, policy: &str) -> Value {
    use regex::Regex;
    use std::sync::OnceLock;
    static EXEC: OnceLock<Regex> = OnceLock::new();
    static SEARCH: OnceLock<Regex> = OnceLock::new();
    let exec = EXEC.get_or_init(|| Regex::new(concat!(
        r"(?i)(?:몇\s*(?:개|번|명)|한\s*번도|없(?:었|는|나)|당시|그때|현재\s*상태|",
        r"언제부터|언제까지|기준으로|count|how many|as of|at that time|never|none)")).unwrap());
    let search = SEARCH.get_or_init(|| Regex::new(concat!(
        r"(?i)(?:기억|전에|예전에|어제|지난|이전|아까|저번|우리|내가|내\s|나의|",
        r"했던|하던|수정|작성|결정|취향|약속|대화|세션|프로젝트|문서|파일|작업|",
        r"remember|previous|earlier|yesterday|last\s|my\s|we\s|our\s|resume)")).unwrap());
    // Python's Unicode IGNORECASE includes dotted/dotless I; \s includes these four C0s.
    let query = query.replace(['İ', 'ı'], "i").replace(['\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}'], " ");
    let (mode, reason) = match policy {
        "never" => ("SKIP", "RECALL_DISABLED_BY_CALLER"),
        "always" => ("SEARCH", "RECALL_REQUIRED_BY_CALLER"),
        _ if exec.is_match(&query) => ("EXECUTE", "TEMPORAL_OR_COMPLETE_SCOPE_CUE"),
        _ if search.is_match(&query) => ("SEARCH", "PERSONAL_HISTORY_CUE"),
        _ => ("SKIP", "NO_PERSONAL_MEMORY_CUE"),
    };
    json!({"mode": mode, "reason": reason})
}

fn warnings(now: &str) -> Option<Vec<Value>> {
    let status = std::fs::read_to_string(home().join("automatic-capture/status.json")).ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());
    let Some(status) = status else { return Some(vec![]); };
    let mut warnings = match &status["warnings"] {
        Value::Null | Value::Bool(false) => vec![],
        Value::Array(a) => a.clone(),
        _ => return None,
    };
    if let Some(last) = status["completed_at"].as_str() {
        // datetime.fromisoformat accepts a bare date here; aware timestamps raise when
        // Python subtracts them from its naive clock. Let Python handle unfamiliar forms.
        let parsed = temporal::parse(last, false).or_else(|| {
            if !last.contains('T') && last == last.trim() { temporal::parse(last, true) } else { None }
        });
        if parsed.is_none() && last.chars().any(|c| c.is_ascii_digit()) { return None; }
        if let Some((t, micros)) = parsed {
            let (n, us) = temporal::parse(now, false)?;
            if (n - t) * 1000000 + us - micros > 900000000 {
                let stamp = temporal::format(t, micros)?;
                warnings.push(json!(format!("automatic capture has not run since {} {}: new conversations are not being saved. Restart the PC or run turnbook-install again", &stamp[..10], &stamp[11..16])));
            }
        }
    }
    Some(warnings)
}

fn read_turns(db: &Connection, sql: &str, args: Vec<String>) -> Option<Vec<Value>> {
    let mut q = db.prepare(sql).ok()?;
    let rows = q.query_map(params_from_iter(args), packet::turn).ok()?;
    rows.collect::<Result<Vec<_>, _>>().ok()
}

fn word_turns(db: &Connection, query: &str, scopes: &[String], until: Option<&str>,
              limit: usize, excerpt: bool) -> Option<Vec<Value>> {
    let terms = text::search_terms(query);
    if terms.is_empty() { return Some(vec![]); }
    let expression = terms.iter().map(|t| format!("\"{}\"*", t.replace('"', "\"\"")))
        .collect::<Vec<_>>().join(" OR ");
    let mut sql = "SELECT t.* FROM conversation_turns_fts JOIN conversation_turns t ON t.revision=conversation_turns_fts.rowid WHERE conversation_turns_fts MATCH ?".to_string();
    let mut args = vec![expression];
    if !scopes.is_empty() {
        sql += &format!(" AND t.scope IN ({})", vec!["?"; scopes.len()].join(","));
        args.extend_from_slice(scopes);
    }
    if let Some(t) = until { sql += " AND t.happened_at<=?"; args.push(t.to_string()); }
    sql += " ORDER BY bm25(conversation_turns_fts),t.happened_at DESC LIMIT ?";
    args.push(limit.to_string());
    let mut turns = read_turns(db, &sql, args)?;
    if excerpt {
        for t in &mut turns {
            let content = t["content"].as_str()?;
            if content.chars().count() > 500 {
                let full = content.to_string();
                t["content"] = json!(cut(&full, 500));
                t["span"] = json!([0, 500]);
                t["full"] = json!(full);
            }
        }
    }
    Some(turns)
}

fn latest(db: &Connection, scopes: &[String], since: Option<&str>, until: Option<&str>,
          limit: usize) -> Option<Vec<Value>> {
    let mut sql = "SELECT * FROM conversation_turns WHERE 1=1".to_string();
    let mut args = vec![];
    if !scopes.is_empty() {
        sql += &format!(" AND scope IN ({})", vec!["?"; scopes.len()].join(","));
        args.extend_from_slice(scopes);
    }
    for (op, bound) in [(">=", since), ("<=", until)] {
        if let Some(t) = bound { sql += &format!(" AND happened_at{op}?"); args.push(t.to_string()); }
    }
    sql += " ORDER BY happened_at DESC,revision DESC LIMIT ?";
    args.push(limit.min(50).to_string());
    read_turns(db, &sql, args)
}

fn semantic(brain: &mut Brain, query: &str, filter: &meaning::Filter, limit: usize) -> Vec<Value> {
    let waiting: Vec<String> = brain.pieces.iter().filter(|p| filter.wants(p) && !brain.cache.contains(&p.key))
        .map(|p| p.key.clone()).collect();
    if !waiting.is_empty() && waiting.len() <= 64 {
        let texts = brain.piece_texts(&waiting);
        brain.embed_missing(&texts);
    }
    brain.question(query).ok().and_then(|q| {
        packet::meaning_turns(&brain.db, &meaning::search(&brain.pieces, &brain.cache, &q, filter, limit)).ok()
    }).unwrap_or_default()
}

fn fuse(rankings: &[Vec<Value>], limit: usize) -> Vec<Value> {
    let mut scores: HashMap<String, f64> = HashMap::new();
    let mut keep = vec![];
    for ranking in rankings {
        for (rank, t) in ranking.iter().enumerate() {
            let id = t["turn_id"].as_str().unwrap_or("").to_string();
            if !scores.contains_key(&id) { keep.push(t.clone()); }
            *scores.entry(id).or_default() += 1.0 / (60 + rank) as f64;
        }
    }
    keep.sort_by(|a, b| scores[b["turn_id"].as_str().unwrap()].total_cmp(&scores[a["turn_id"].as_str().unwrap()]));
    keep.truncate(limit);
    keep
}

fn gather(brain: &mut Brain, a: &Value, now: &str, context: bool) -> Option<Value> {
    let query = meaning::py_strip(string(a, "query", ""));
    if query.is_empty() { return None; }
    let scopes = scopes(a)?;
    let mut memory_scopes = vec![];
    for s in &scopes {
        let s = meaning::py_strip(s);
        if s.is_empty() { return None; }
        if !memory_scopes.iter().any(|v| v == s) { memory_scopes.push(s.to_string()); }
    }
    let as_of = temporal::normalize(string(a, "as_of", now), false)?;
    let cutoff = temporal::normalize(string(a, "knowledge_cutoff", &as_of), false)?;
    let until = a["knowledge_cutoff"].as_str().filter(|s| !s.is_empty())
        .or_else(|| a["as_of"].as_str().filter(|s| !s.is_empty()))
        .map(|s| temporal::normalize(s, true)).transpose_option()?;
    let since = a["since"].as_str().filter(|s| !s.is_empty())
        .map(|s| temporal::normalize(s, true)).transpose_option()?;
    let recent = a["recent"] == true;
    let assistant = a["about_assistant"] == true;
    let limit = a["limit"].as_u64().unwrap_or(if context { 60 } else { 8 }) as usize;
    brain.refresh();
    let db = std::mem::replace(&mut brain.db, Connection::open_in_memory().ok()?);
    let model = brain.model.clone();
    let matches = memory::recall_filtered(&db, query, &as_of, &cutoff, limit.min(50), &model,
        &memory_scopes, since.as_deref(), recent, &mut |texts| brain.memory_meaning(query, texts));
    brain.db = db;
    let matches = matches.ok()?;
    let found = !matches.is_empty();
    let mut result = json!({"status": if found { "KNOWN" } else { "UNKNOWN" },
        "reason": if found { "MEMORY_MATCHES_FOUND" } else { "NO_MATCHING_MEMORY" },
        "query": query, "scopes": if memory_scopes.is_empty() { json!("ALL_REQUESTED_SCOPES") } else { json!(memory_scopes) },
        "scope_completeness": "UNATTESTED"});
    if found { result["warnings"] = json!(["MEMORY_HISTORY_COMPLETENESS_NOT_ATTESTED"]); }
    result["matches"] = json!(matches);
    let mut turns;
    if recent {
        let names: std::collections::BTreeSet<&str> = matches.iter().filter_map(|m| m["named"].as_array())
            .flatten().filter_map(Value::as_str).collect();
        if names.is_empty() {
            turns = latest(&brain.db, &scopes, since.as_deref(), until.as_deref(), limit)?;
        } else {
            turns = word_turns(&brain.db, &names.into_iter().collect::<Vec<_>>().join(" "),
                &scopes, until.as_deref(), 50, false)?;
            turns.retain(|t| since.as_deref().map_or(true, |s| t["happened_at"].as_str().unwrap_or("") >= s));
            turns.sort_by(|a, b| b["happened_at"].as_str().cmp(&a["happened_at"].as_str()));
            turns.truncate(limit);
        }
    } else {
        let mut words = word_turns(&brain.db, query, &scopes, until.as_deref(), limit.max(100), true)?;
        words.retain(|t| since.as_deref().map_or(true, |s| t["happened_at"].as_str().unwrap_or("") >= s));
        let filter = meaning::Filter { about_assistant: assistant, scopes: &scopes,
            since: since.as_deref(), until: until.as_deref() };
        let meaning = semantic(brain, query, &filter, limit.max(100));
        let around = string(a, "around", "");
        let span = temporal::window(around);
        // Python also accepts compact/week ISO dates. An unresolved verbal hint is ignored;
        // numeric spellings we cannot parse must go to Python, never silently lose the boost.
        if span.is_none() && around.chars().any(|c| c.is_ascii_digit()) { return None; }
        if let Some((start, end)) = span {
            let upper = until.as_deref().map_or(end.as_str(), |u| u.min(&end));
            let inside = semantic(brain, query, &meaning::Filter { since: Some(&start),
                until: Some(upper), ..filter }, limit.max(20));
            let window_words = words.iter().filter(|t| {
                let time = t["happened_at"].as_str().unwrap_or("");
                start.as_str() <= time && time < end.as_str()
            }).cloned().collect();
            turns = fuse(&[inside, window_words, meaning, words], limit);
        } else {
            let pool = rerank::rerank(query, &meaning, &words, limit.max(librarian::TOP), &rerank::weights(&brain.model));
            let scores = packet::librarian_enabled().then(|| ()).and_then(|_| {
                let head = crate::librarian_units::prepared_texts(&brain.db, &pool[..pool.len().min(librarian::TOP)])?;
                if head.len() < 2 { return None; }
                let began = std::time::Instant::now();
                brain.librarian.scores(query, &head).ok().filter(|_| began.elapsed().as_millis() <= 1500)
            });
            let ranked = if scores.is_some() {
                crate::librarian_shelving::prefer_newer(&brain.db, librarian::reorder(pool, scores))
            } else { pool };
            turns = ranked.into_iter().take(limit).collect();
        }
        if assistant {
            for t in &mut turns {
                if t["role"] == "assistant" {
                    let full = t.get("full").unwrap_or(&t["content"]).as_str()?;
                    let content = cut(full, 3000);
                    t["span"] = json!([0, content.chars().count()]);
                    t["content"] = json!(content);
                }
            }
        }
    }
    turns.retain(|t| until.as_deref().map_or(true, |u| t["happened_at"].as_str().unwrap_or("") <= u));
    for t in &mut turns { t.as_object_mut()?.remove("full"); }
    brain.replaced(&mut turns);
    if !found && !turns.is_empty() {
        result["status"] = json!("KNOWN"); result["reason"] = json!("CONVERSATION_TURNS_FOUND");
    }
    result["conversation_turns"] = json!(turns);
    Some(result)
}

trait TransposeOption<T> { fn transpose_option(self) -> Option<Option<T>>; }
impl<T> TransposeOption<T> for Option<Option<T>> {
    fn transpose_option(self) -> Option<Option<T>> { match self { None => Some(None), Some(v) => v.map(Some) } }
}

fn source(db: &Connection, a: &Value) -> Option<Value> {
    let source = a["source"].as_str()?;
    let trimmed = meaning::py_strip(source);
    let (path, ordinal) = trimmed.rsplit_once(':').unwrap_or(("", ""));
    // Python's isdigit/int accept Unicode digits; preserve its exact validation via fallback.
    if !ordinal.is_ascii() { return None; }
    if path.is_empty() || ordinal.is_empty() || !ordinal.chars().all(|c| c.is_ascii_digit()) {
        return Some(json!({"status": "REFUSED", "reason": "SOURCE_FORMAT: <path>:<turn number>, as after 'Source: <app> / ' in a packet"}));
    }
    let ordinal = ordinal.parse::<i64>().ok()?;
    let after = a["limit"].as_u64().unwrap_or(8).clamp(1, 10) + 1;
    let mut earlier = read_turns(db, "SELECT * FROM conversation_turns WHERE source_path=? AND source_ordinal<? ORDER BY source_ordinal DESC,revision DESC LIMIT 2", vec![path.to_string(), ordinal.to_string()])?;
    earlier.reverse();
    earlier.extend(read_turns(db, "SELECT * FROM conversation_turns WHERE source_path=? AND source_ordinal>=? ORDER BY source_ordinal,revision LIMIT ?", vec![path.to_string(), ordinal.to_string(), after.to_string()])?);
    let scopes = scopes(a)?;
    let turns: Vec<Value> = earlier.iter().filter(|t| scopes.is_empty() || scopes.iter().any(|s| t["scope"] == *s))
        .map(|t| { let content = t["content"].as_str().unwrap_or(""); json!({
            "turn_id": t["turn_id"], "role": t["role"], "happened_at": t["happened_at"],
            "here": t["source_ordinal"] == ordinal, "content": cut(content, 4000),
            "cut": content.chars().count() > 4000 }) }).collect();
    Some(json!({"source": source, "turns": turns}))
}

fn entity_key(value: &str) -> String {
    text::casefold(value).split(|c: char| !text::word_char(c) && c != '_')
        .filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Read the same projection as entity_timeline.rebuild without writing an index in the core.
fn entities(db: &Connection, a: &Value) -> Option<Value> {
    let entity = string(a, "entity", "");
    let limit = a["limit"].as_u64().unwrap_or(8).clamp(50, 500) as usize;
    let mut q = db.prepare("SELECT memory_id,effective_at,title,content,memory_type,entities_json, supersedes_memory_id FROM local_brain_memories ORDER BY effective_at,revision").ok()?;
    let rows: Vec<[Value; 7]> = q.query_map([], |r| Ok([
        json!(r.get::<_, String>(0)?), json!(r.get::<_, String>(1)?), json!(r.get::<_, String>(2)?),
        json!(r.get::<_, String>(3)?), json!(r.get::<_, String>(4)?),
        serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or(Value::Null),
        json!(r.get::<_, Option<String>>(6)?)])).ok()?.collect::<Result<_, _>>().ok()?;
    let superseded: HashSet<&str> = rows.iter().filter_map(|r| r[6].as_str()).collect();
    let mut groups: BTreeMap<String, (String, usize, String)> = BTreeMap::new();
    let mut entries = vec![];
    let key = entity_key(entity);
    for row in &rows {
        let mut labels = BTreeMap::new();
        for label in row[5].as_array().into_iter().flatten().filter_map(Value::as_str) {
            let normalized = entity_key(label);
            if !normalized.is_empty() { labels.insert(normalized, label.to_string()); }
        }
        let mut hit = false;
        for (k, label) in labels {
            if !entity.is_empty() {
                hit |= db.query_row("SELECT ?1=?2 OR ?1 LIKE ?3", params![k, key, format!("%{key}%")], |r| r.get::<_, bool>(0)).ok()?;
            }
            let group = groups.entry(k).or_insert((label.clone(), 0, String::new()));
            group.0 = group.0.clone().min(label);
            group.1 += 1;
            group.2 = group.2.clone().max(row[1].as_str()?.to_string());
        }
        if hit { entries.push(json!({"memory_id": row[0], "effective_at": row[1], "title": row[2],
            "content": row[3], "memory_type": row[4], "superseded": superseded.contains(row[0].as_str()?)})); }
    }
    if entity.is_empty() {
        let mut groups: Vec<_> = groups.into_values().collect();
        groups.sort_by(|a, b| b.1.cmp(&a.1));
        let entities: Vec<_> = groups.into_iter().take(limit).map(|(label, count, last)|
            json!({"entity": label, "entries": count, "last_seen": last})).collect();
        Some(json!({"entities": entities}))
    } else {
        entries.truncate(limit);
        let current = entries.iter().rev().find(|e| e["superseded"] == false).cloned();
        Some(json!({"entity": entity, "entries": entries, "count": entries.len(), "current": current}))
    }
}

pub fn call(brain: &mut Brain, name: &str, a: &Value, now: &str) -> Option<Value> {
    let context = name == "brain_context";
    if !["brain_context", "brain_recall"].contains(&name) || !valid(a, context) { return None; }
    if let Some((path, ..)) = brain.seen.clone() {
        let _ = crate::sharing_service::Sharing::new(&path, &json!({})).pull();
        brain.refresh();
    }
    if !context {
        if !string(a, "source", "").is_empty() { return source(&brain.db, a); }
        if !string(a, "entity", "").is_empty() || string(a, "query", "").is_empty() { return entities(&brain.db, a); }
        return gather(brain, a, now, false);
    }
    let mut route = route(string(a, "query", ""), string(a, "policy", "always"));
    let recent = a["recent"] == true;
    let budget = a["max_chars"].as_u64().unwrap_or(30000) as usize;
    if recent && route["mode"] == "SKIP" {
        route["mode"] = json!("SEARCH"); route["reason"] = json!("RECENT_REQUESTED");
    }
    if route["mode"] == "SKIP" {
        return Some(json!({"status": "SKIPPED", "route": route, "scope_completeness": "NOT_APPLICABLE",
            "char_budget": budget, "used_chars": 0, "estimated_tokens": 0, "selected_items": 0,
            "omitted_items": 0, "ids": [], "context": ""}));
    }
    let recalled = gather(brain, a, now, true)?;
    let mut packet = packet::build_pack(recalled["matches"].as_array()?,
        recalled["conversation_turns"].as_array()?, budget, false, recent);
    packet["route"] = route.clone();
    let warnings = warnings(now)?;
    if !warnings.is_empty() { packet["capture_warnings"] = json!(warnings); }
    if route["mode"] == "EXECUTE" { packet["warnings"] = json!(["STRUCTURED_EXECUTION_REQUIRED_FOR_COMPLETE_SCOPE_CLAIMS"]); }
    Some(packet)
}
