//! Only high-confidence newer_value is enabled; advisory labels never modify originals.
use rusqlite::{params, Connection};
use serde_json::json;
use std::time::{Duration, Instant};
pub const LABELS: [&str; 4] = ["newer_value", "same_task", "throwaway", "unrelated"];
pub const THRESHOLD: f64 = 0.99662099207752;
pub const HEAD_VERSION: &str = "round3-newer-value-v1";
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub fn enabled() -> bool {
    if std::env::var("TURNBOOK_LIBRARIAN").as_deref() == Ok("0") { return false; }
    let config = crate::writes::config();
    config["librarian_save"] != false && config["librarian"] != false
}
pub fn relation(logits: &[f32]) -> Result<&'static str, String> {
    if logits.len() != 4 || logits.iter().any(|v| !v.is_finite()) {
        return Err("LIBRARIAN_SAVE_REQUIRES_FOUR_FINITE_LOGITS".into());
    }
    let mut best = 0;
    for i in 1..4 {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    Ok(LABELS[best])
}
pub fn selected(logits: &[f32]) -> Result<bool, String> {
    let label = relation(logits)?;
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let values: Vec<f64> = logits.iter().map(|&v| (v as f64 - maximum).exp()).collect();
    Ok(label == "newer_value" && values[0] / values.iter().sum::<f64>() > THRESHOLD)
}
pub fn shelve<F>(
    db: &Connection,
    active: bool,
    model: &str,
    paced: bool,
    mut score: F,
) -> Result<usize, String>
where
    F: FnMut(&str, &str) -> Result<Vec<f32>, String>,
{
    if !active {
        return Ok(0);
    }
    let row=db.query_row("SELECT u.id,u.source_sha256,u.prepared_save_text,t.revision FROM librarian_relation_jobs j JOIN librarian_units u ON u.id=j.unit_id JOIN conversation_turns t ON t.turn_id=u.user_turn_id WHERE NOT EXISTS(SELECT 1 FROM librarian_unit_jobs b WHERE b.client=u.client AND b.session_id=u.session_id AND b.source_path=u.source_path) ORDER BY t.revision,u.id LIMIT 1",[],|r|Ok((r.get::<_,String>(0)?,r.get::<_,String>(1)?,r.get::<_,String>(2)?,r.get::<_,i64>(3)?))).ok();
    let Some((uid, source, text, revision)) = row else {
        return Ok(0);
    };
    let mut q=db.prepare("SELECT u.id,u.source_sha256,u.prepared_save_text FROM librarian_units u JOIN conversation_turns t ON t.turn_id=u.user_turn_id WHERE t.revision<?1 AND NOT EXISTS(SELECT 1 FROM librarian_unit_jobs b WHERE b.client=u.client AND b.session_id=u.session_id AND b.source_path=u.source_path) ORDER BY t.revision DESC,u.id LIMIT 10").map_err(err)?;
    let rows = q
        .query_map([revision], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    drop(q);
    let mut count = 0;
    for (old, old_source, old_text) in rows {
        let began = Instant::now();
        let logits = score(&text, &old_text)?;
        let keep = selected(&logits)?;
        let tx = db.unchecked_transaction().map_err(err)?;
        if keep && tx.query_row("SELECT 1 FROM librarian_units a,librarian_units b WHERE a.id=?1 AND a.source_sha256=?2 AND b.id=?3 AND b.source_sha256=?4",params![uid,source,old,old_source],|_|Ok(())).is_ok(){
            let max=logits.iter().copied().fold(f32::NEG_INFINITY,f32::max) as f64;
            // Python widens each float32 before JSON serialization too.
            let raw:Vec<f64>=logits.iter().map(|x|*x as f64).collect();
            tx.execute("INSERT OR REPLACE INTO librarian_relations VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",params![uid,old,source,old_source,"newer_value",max,crate::writes::canonical(&json!(raw)),HEAD_VERSION,model]).map_err(err)?;count+=1;
        }
        tx.commit().map_err(err)?;
        if paced {
            std::thread::sleep((began.elapsed() * 2).max(Duration::from_millis(10)));
        }
    }
    db.execute(
        "DELETE FROM librarian_relation_jobs WHERE unit_id=?1 AND source_sha256=?2",
        params![uid, source],
    )
    .map_err(err)?;
    Ok(count)
}

pub fn prefer_newer(db: &Connection, turns: Vec<serde_json::Value>) -> Vec<serde_json::Value> {
    if !enabled() || turns.len() < 2 { return turns; }
    let apply = || -> Result<Vec<usize>, String> {
        let ids: Vec<&str> = turns.iter().take(crate::librarian::TOP)
            .map(|t|t["turn_id"].as_str().unwrap_or("")).collect();
        let encoded = serde_json::to_string(&ids).map_err(err)?;
        let mut q = db.prepare("SELECT n.user_turn_id,n.assistant_turn_id,o.user_turn_id,o.assistant_turn_id FROM librarian_relations r JOIN librarian_units n ON n.id=r.new_unit_id JOIN librarian_units o ON o.id=r.existing_unit_id WHERE r.label='newer_value' AND r.head_version=?1 AND r.model_sha256=?2 AND n.source_sha256=r.new_source_sha256 AND o.source_sha256=r.existing_source_sha256 AND (n.user_turn_id IN (SELECT value FROM json_each(?3)) OR n.assistant_turn_id IN (SELECT value FROM json_each(?3))) AND NOT EXISTS(SELECT 1 FROM librarian_unit_jobs j WHERE (j.client=n.client AND j.session_id=n.session_id AND j.source_path=n.source_path) OR (j.client=o.client AND j.session_id=o.session_id AND j.source_path=o.source_path))").map_err(err)?;
        let pin = crate::librarian_assets::manifest()["files"][0]["sha256"].as_str().unwrap().to_string();
        let rows = q.query_map(params![HEAD_VERSION,pin,encoded], |r| Ok([
            r.get::<_,Option<String>>(0)?,r.get(1)?,r.get(2)?,r.get(3)?
        ])).map_err(err)?.collect::<Result<Vec<_>,_>>().map_err(err)?;
        let mut edges = vec![];
        for row in rows { for (i,a) in ids.iter().enumerate() { for (j,b) in ids.iter().enumerate() {
            if i!=j && row[..2].iter().any(|v|v.as_deref()==Some(a))
                && row[2..].iter().any(|v|v.as_deref()==Some(b)) { edges.push((i,j)); }
        }}}
        let mut remaining: Vec<usize> = (0..ids.len()).collect();
        let mut order = vec![];
        while !remaining.is_empty() {
            let index = remaining.iter().position(|i|!edges.iter().any(|(a,b)|b==i && remaining.contains(a)))
                .ok_or("CYCLIC_LIBRARIAN_LABELS")?;
            order.push(remaining.remove(index));
        }
        Ok(order)
    };
    match apply() {
        Ok(order) => order.into_iter().map(|i|turns[i].clone())
            .chain(turns.iter().skip(crate::librarian::TOP).cloned()).collect(),
        Err(_) => turns
    }
}
