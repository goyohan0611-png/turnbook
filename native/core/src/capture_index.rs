//! associative_memory.sync_sources: the capture pass indexes exactly its source rows.
use crate::{
    meaning::{py_strip, unpack},
    text,
    watchers::hash,
    writes::canonical,
};
use rusqlite::{params, params_from_iter, Connection};
use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
fn table(db: &Connection, n: &str) -> bool {
    db.query_row("SELECT 1 FROM sqlite_master WHERE name=?1", [n], |_| Ok(()))
        .is_ok()
}
fn terms(value: &str) -> Vec<String> {
    let stop: Vec<String> = serde_json::from_str(include_str!("capture_stop_terms.json")).unwrap();
    let normalized = text::casefold(&value.nfkc().collect::<String>());
    let mut out = vec![];
    for word in normalized.split(|c| c == '_' || !text::word_char(c)) {
        if word.chars().count() >= 2
            && !stop.iter().any(|s| s == word)
            && !out.iter().any(|s| s == word)
        {
            out.push(word.to_string());
        }
    }
    out
}
fn link(
    db: &Connection,
    source: &str,
    target: &str,
    relation: &str,
    weight: f64,
    now: &str,
) -> Run<()> {
    if source == target {
        return Ok(());
    }
    db.execute("INSERT INTO associative_edges(source_engram_id,target_engram_id,relation,weight,evidence_count,reinforced_at) VALUES(?1,?2,?3,?4,1,?5) ON CONFLICT(source_engram_id,target_engram_id,relation) DO UPDATE SET weight=MAX(weight,excluded.weight),evidence_count=evidence_count+1,reinforced_at=excluded.reinforced_at",params![source,target,relation,weight,now]).map_err(err)?;
    Ok(())
}
fn pair(
    db: &Connection,
    source: &str,
    target: &str,
    relation: &str,
    weight: f64,
    now: &str,
) -> Run<()> {
    link(db, source, target, relation, weight, now)?;
    link(db, target, source, relation, weight, now)
}
fn add(db: &Connection, mut n: Value, cues: &[String], related: &[String], now: &str) -> Run<bool> {
    for k in [
        "engram_id",
        "source_kind",
        "source_id",
        "scope",
        "happened_at",
        "text",
    ] {
        let value = py_strip(s(&n, k)).to_string();
        if value.is_empty() {
            return Err(format!("{}_REQUIRED", k.to_uppercase()));
        }
        n[k] = json!(value);
    }
    let signature = terms(
        &([vec![s(&n, "text").to_string()], cues.to_vec()]
            .concat()
            .join(" ")),
    );
    if signature.is_empty() {
        return Err("ENGRAM_HAS_NO_SEARCHABLE_SIGNATURE".into());
    }
    let mut bound = n.clone();
    bound["signature"] = json!(signature);
    bound["related_engram_ids"] = json!(related);
    let fingerprint = hash(canonical(&bound));
    let id = s(&n, "engram_id");
    if let Ok(old) = db.query_row(
        "SELECT fingerprint FROM associative_engrams WHERE engram_id=?1",
        [id],
        |r| r.get::<_, String>(0),
    ) {
        if old != fingerprint {
            return Err("ENGRAM_ID_COLLISION".into());
        }
        return Ok(false);
    }
    let marks = vec!["?"; signature.len()].join(",");
    let mut args = signature.clone();
    args.push(s(&n, "scope").into());
    let mut q=db.prepare(&format!("SELECT e.engram_id,COUNT(*) AS overlap FROM associative_terms t JOIN associative_engrams e ON e.engram_id=t.engram_id WHERE t.term IN ({marks}) AND e.scope=? GROUP BY e.engram_id ORDER BY overlap DESC,e.revision DESC LIMIT 12")).map_err(err)?;
    let candidates = q
        .query_map(params_from_iter(&args), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    let previous=db.query_row("SELECT engram_id FROM associative_engrams WHERE scope=?1 ORDER BY happened_at DESC,revision DESC LIMIT 1",[s(&n,"scope")],|r|r.get::<_,String>(0)).ok();
    db.execute_batch("BEGIN").map_err(err)?;
    let run = (|| {
        db.execute("INSERT INTO associative_engrams(engram_id,source_kind,source_id,scope,happened_at,strength,signature_json,fingerprint) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",params![id,s(&n,"source_kind"),s(&n,"source_id"),s(&n,"scope"),s(&n,"happened_at"),n["strength"].as_f64(),canonical(&json!(signature)),fingerprint]).map_err(err)?;
        db.execute(
            "INSERT INTO associative_engrams_fts(engram_id,text) VALUES(?1,?2)",
            params![id, s(&n, "text")],
        )
        .map_err(err)?;
        for term in &signature {
            db.execute(
                "INSERT INTO associative_terms(term,engram_id) VALUES(?1,?2)",
                params![term, id],
            )
            .map_err(err)?;
        }
        for (target, overlap) in candidates {
            pair(
                db,
                id,
                &target,
                "SHARED_CUE",
                (0.2 + 0.1 * overlap as f64).min(0.75),
                now,
            )?;
        }
        if let Some(target) = previous {
            pair(db, id, &target, "TEMPORAL_ADJACENT", 0.3, now)?;
        }
        for target in related {
            if db
                .query_row(
                    "SELECT 1 FROM associative_engrams WHERE engram_id=?1",
                    [target],
                    |_| Ok(()),
                )
                .is_ok()
            {
                pair(db, id, target, "EXPLICIT", 1.0, now)?;
            } else {
                db.execute("INSERT OR IGNORE INTO associative_pending_edges VALUES(?1,?2,'EXPLICIT',1.0,?3)",params![id,target,now]).map_err(err)?;
            }
        }
        let mut q=db.prepare("SELECT p.source_engram_id,p.target_engram_id,p.relation,p.weight,p.reinforced_at FROM associative_pending_edges p JOIN associative_engrams source ON source.engram_id=p.source_engram_id JOIN associative_engrams target ON target.engram_id=p.target_engram_id").map_err(err)?;
        let pending = q
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        for (source, target, relation, weight, at) in pending {
            pair(db, &source, &target, &relation, weight, &at)?;
            db.execute("DELETE FROM associative_pending_edges WHERE source_engram_id=?1 AND target_engram_id=?2 AND relation=?3",params![source,target,relation]).map_err(err)?;
        }
        Ok(true)
    })();
    db.execute_batch(if run.is_ok() { "COMMIT" } else { "ROLLBACK" })
        .map_err(err)?;
    run
}
pub fn sync(db: &Connection, now: &str, limit: usize) -> Run<Value> {
    let (mut memories, mut turns) = (0, 0);
    if table(db, "local_brain_memories") {
        let mut q=db.prepare("SELECT m.memory_id,m.scope,m.effective_at,m.title,m.content,m.tags_json,m.entities_json,m.memory_type,p.importance,p.related_memory_ids_json FROM local_brain_memories m LEFT JOIN local_brain_memory_profiles p ON p.memory_id=m.memory_id WHERE NOT EXISTS(SELECT 1 FROM associative_engrams a WHERE a.engram_id='memory:' || m.memory_id) ORDER BY m.revision LIMIT ?1").map_err(err)?;
        let rows = q
            .query_map([limit as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, Option<f64>>(8)?,
                    r.get::<_, Option<String>>(9)?,
                ))
            })
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        for (id, scope, at, title, content, tags, entities, kind, strength, related) in rows {
            let mut cues: Vec<String> = serde_json::from_str(&tags).map_err(err)?;
            cues.extend(serde_json::from_str::<Vec<String>>(&entities).map_err(err)?);
            cues.push(kind);
            let mut related: Vec<String> =
                serde_json::from_str(related.as_deref().unwrap_or("[]")).map_err(err)?;
            for r in &mut related {
                *r = if let Some(id) = r.strip_prefix("conversation-turn:") {
                    format!("conversation:{id}")
                } else if ["memory:", "conversation:", "development:"]
                    .iter()
                    .any(|p| r.starts_with(p))
                {
                    r.clone()
                } else {
                    format!("memory:{r}")
                };
            }
            related.sort();
            related.dedup();
            if add(
                db,
                json!({"engram_id":format!("memory:{id}"),"source_kind":"LOCAL_MEMORY","source_id":id,"scope":scope,"happened_at":at,"text":format!("{title}\n{content}"),"strength":strength.filter(|s|*s!=0.0).unwrap_or(0.5)}),
                &cues,
                &related,
                now,
            )? {
                memories += 1;
            }
        }
    }
    if memories < limit && table(db, "conversation_turns") {
        let mut q=db.prepare("SELECT turn_id,scope,happened_at,content_redacted,content_z,client,role,client_session_id FROM conversation_turns t WHERE NOT EXISTS(SELECT 1 FROM associative_engrams a WHERE a.engram_id='conversation:' || t.turn_id) ORDER BY t.revision LIMIT ?1").map_err(err)?;
        let rows = q
            .query_map([(limit - memories) as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    unpack(r.get(3)?, r.get(4)?),
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                ))
            })
            .map_err(err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        for (id, scope, at, text, client, role, session) in rows {
            if add(
                db,
                json!({"engram_id":format!("conversation:{id}"),"source_kind":"CONVERSATION","source_id":id,"scope":scope,"happened_at":at,"text":text,"strength":0.4}),
                &[client, role, session],
                &[],
                now,
            )? {
                turns += 1;
            }
        }
    }
    Ok(
        json!({"status":if memories+turns>0{"ENGRAMS_INDEXED"}else{"NO_NEW_ENGRAMS"},"indexed":{"LOCAL_MEMORY":memories,"CONVERSATION":turns},"indexed_total":memories+turns}),
    )
}
