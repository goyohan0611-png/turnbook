//! Team ledgers. The hub remains the authority for membership, RLS and per-project keys.
use crate::{sharing_crypto::LineKey, sharing_native as settings, sharing_pg::Hub};
use base64::{
    engine::general_purpose::{URL_SAFE, URL_SAFE_NO_PAD},
    Engine,
};
use rusqlite::{params_from_iter, Connection};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
fn vstr(v: &Value) -> String {
    v.as_str().map(str::to_string).unwrap_or_else(|| {
        if v.is_null() {
            String::new()
        } else {
            v.to_string()
        }
    })
}
fn text(v: &Value) -> String {
    vstr(v).trim().to_string()
}
fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}
pub fn py_json(v: &Value) -> String {
    match v {
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), py_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}
pub fn name(value: &str) -> Run<String> {
    let name = value.split_whitespace().collect::<Vec<_>>().join("-");
    if name.is_empty()
        || name.chars().count() > 80
        || name.contains(['/', '\\'])
        || name.starts_with('.')
    {
        return Err("PROJECT_NAME: a short name, e.g. turnbook or 고객사-A-제안".into());
    }
    Ok(name)
}
fn now() -> String {
    let offset = crate::temporal::offset();
    let sign = if offset < 0 { '-' } else { '+' };
    let local = crate::capture_loop::now();
    format!(
        "{}{sign}{:02}:{:02}",
        &local[..19],
        offset.abs() / 3600,
        offset.abs() % 3600 / 60
    )
}
fn stamp() -> String {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let was = LAST
        .try_update(Ordering::SeqCst, Ordering::SeqCst, |last| {
            Some(n.max(last + 1))
        })
        .unwrap();
    format!("{:020}", n.max(was + 1))
}
pub fn actor() -> String {
    settings::config()["user_name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(settings::device_name)
}

enum Db {
    Local(Connection),
    Pg(Hub),
}
pub struct Ledger {
    db: Db,
    key: Option<LineKey>,
    selected: Option<String>,
    keys: HashMap<String, LineKey>,
    pub by: String,
    pub where_: String,
    pub role: String,
    // A trusted clock seam for the model-free comparison driver only.
    pub clock: Option<String>,
    pub stamps: Option<Vec<String>>,
    pub ids: Option<Vec<String>>,
}
impl Ledger {
    pub fn local(path: &Path, by: &str) -> Run<Self> {
        unsafe {
            rusqlite::ffi::sqlite3_initialize();
        }
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).map_err(err)?;
        }
        let db = Connection::open(path).map_err(err)?;
        db.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(err)?;
        db.execute_batch(include_str!("project_sql/schema.sql"))
            .map_err(err)?;
        Ok(Self {
            db: Db::Local(db),
            key: None,
            selected: None,
            keys: HashMap::new(),
            by: by.into(),
            where_: "this PC only (no hub yet: host or join one so others see it)".into(),
            role: String::new(),
            clock: None,
            stamps: None,
            ids: None,
        })
    }
    pub fn postgres(uri: &str, by: &str, where_: &str, role: &str) -> Run<Self> {
        Ok(Self {
            db: Db::Pg(Hub::raw(uri)?),
            key: None,
            selected: None,
            keys: HashMap::new(),
            by: by.into(),
            where_: where_.into(),
            role: role.into(),
            clock: None,
            stamps: None,
            ids: None,
        })
    }
    pub fn postgres_backend(&self) -> bool {
        matches!(self.db, Db::Pg(_))
    }
    fn at(&self) -> String {
        self.clock.clone().unwrap_or_else(now)
    }
    fn stamp(&mut self) -> String {
        if let Some(stamps) = self.stamps.as_mut() {
            if !stamps.is_empty() {
                return stamps.remove(0);
            }
        }
        stamp()
    }
    fn id(&mut self) -> String {
        if let Some(ids) = self.ids.as_mut() {
            if !ids.is_empty() {
                return ids.remove(0);
            }
        }
        format!("cp-{}", crate::core_wire::random_hex(6))
    }
    fn sql(&mut self, query: &str, args: &[Value]) -> Run<Vec<Vec<Option<String>>>> {
        let values = args
            .iter()
            .map(|v| if v.is_null() { None } else { Some(vstr(v)) })
            .collect::<Vec<_>>();
        let result = match &mut self.db {
            Db::Pg(db) => {
                let mut index = 0;
                let query = query
                    .chars()
                    .map(|c| {
                        if c == '?' {
                            index += 1;
                            format!("${index}")
                        } else {
                            c.to_string()
                        }
                    })
                    .collect::<String>();
                db.execute(&query, &values)
            }
            Db::Local(db) => {
                let mut statement = db.prepare(query).map_err(err)?;
                let count = statement.column_count();
                if count == 0 {
                    statement.execute(params_from_iter(values)).map_err(err)?;
                    Ok(vec![])
                } else {
                    statement
                        .query_map(params_from_iter(values), |r| {
                            (0..count)
                                .map(|i| {
                                    Ok(match r.get_ref(i)? {
                                        rusqlite::types::ValueRef::Null => None,
                                        rusqlite::types::ValueRef::Text(t) => {
                                            Some(String::from_utf8_lossy(t).into_owned())
                                        }
                                        rusqlite::types::ValueRef::Integer(n) => {
                                            Some(n.to_string())
                                        }
                                        rusqlite::types::ValueRef::Real(n) => Some(n.to_string()),
                                        rusqlite::types::ValueRef::Blob(b) => {
                                            Some(String::from_utf8_lossy(b).into_owned())
                                        }
                                    })
                                })
                                .collect::<rusqlite::Result<Vec<_>>>()
                        })
                        .map_err(err)?
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(err)
                }
            }
        };
        result.map_err(|e| {
            if e.contains("permission denied") || e.contains("row-level security") {"NOT_ALLOWED: your role in this project does not permit that".into()}
            else if e.contains("LAST_OWNER") {"LAST_OWNER: a project keeps at least one owner; make someone else owner first".into()}
            else if e.contains("NO_ACCOUNT") {"NO_ACCOUNT: they have no account on this hub yet. The hub's operator adds one (turnbook-hub add-user <name>) and gives them the code; then add them again".into()}
            else if e.contains("NAME_TAKEN") {"NAME_TAKEN: someone on this hub already goes by that name; add something to tell you apart".into()}
            else {e}
        })
    }
    fn atomic<T>(&mut self, run: impl FnOnce(&mut Self) -> Run<T>) -> Run<T> {
        self.sql("BEGIN", &[])?;
        let result = run(self);
        self.sql(if result.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
        result
    }
    fn store(&self, value: &Value) -> Run<String> {
        let data = py_json(value);
        match &self.key {
            Some(k) => k.seal(data.as_bytes()),
            None => Ok(data),
        }
    }
    fn payload(&self, raw: &str) -> Run<Value> {
        let data = if raw.starts_with("gAAAAA") && self.key.is_some() {
            self.key
                .as_ref()
                .unwrap()
                .open(raw)
                .ok_or("INVALID_PROJECT_KEY")?
        } else {
            raw.as_bytes().to_vec()
        };
        serde_json::from_slice(&data).map_err(err)
    }
    fn audit_add(&mut self, by: &str, action: &str, target: &str) -> Run<()> {
        let stamp = self.stamp();
        self.sql(
            "INSERT INTO ledger_audit(stamp,at,actor,action,target) VALUES(?,?,?,?,?)",
            &[
                json!(stamp),
                json!(self.at()),
                json!(by),
                json!(action),
                json!(cut(target, 200)),
            ],
        )?;
        Ok(())
    }
    pub fn names(&mut self) -> Run<Vec<String>> {
        Ok(self
            .sql(
                if self.postgres_backend() {
                    "SELECT name FROM public.hub_projects ORDER BY name"
                } else {
                    "SELECT name FROM ledger_projects ORDER BY name"
                },
                &[],
            )?
            .into_iter()
            .map(|r| r[0].clone().unwrap())
            .collect())
    }
    fn require(&mut self, project: &str) -> Run<String> {
        let project = name(project)?;
        if self.postgres_backend() {
            if self.selected.as_ref() == Some(&project) {
                return Ok(project);
            }
            let rows = self.sql(
                "SELECT schema FROM public.hub_projects WHERE name=?",
                &[json!(project)],
            )?;
            if !rows.is_empty() {
                if !self.keys.contains_key(&project) {
                    let key = self.sql("SELECT hub_project_key(?)", &[json!(project)])?[0][0]
                        .clone()
                        .unwrap();
                    self.keys
                        .insert(project.clone(), LineKey::from_fernet(&key)?);
                }
                self.sql(
                    "SELECT set_config('search_path',?,false)",
                    &[json!(format!(
                        "\"{}\", public",
                        rows[0][0].as_deref().unwrap()
                    ))],
                )?;
                // Keys are not cached after a failed membership check: require queries the RLS directory.
                self.key = Some(self.keys[&project].clone());
                self.selected = Some(project.clone());
                return Ok(project);
            }
        } else if !self
            .sql(
                "SELECT 1 FROM ledger_projects WHERE name=?",
                &[json!(project)],
            )?
            .is_empty()
        {
            return Ok(project);
        }
        Err(format!("PROJECT_NOT_FOUND: '{project}' does not exist or is not shared with you (the owner creates projects and grants access)"))
    }
    pub fn create(&mut self, project: &str, by: &str, at: Option<&str>) -> Run<Value> {
        let project = name(project)?;
        let at = at.map(str::to_string).unwrap_or_else(|| self.at());
        let created = if self.postgres_backend() {
            let mut key = [0u8; 32];
            getrandom::getrandom(&mut key).map_err(err)?;
            let row = self.sql(
                "SELECT hub_create_project(?,?,?,?)",
                &[
                    json!(project),
                    json!(by),
                    json!(at),
                    json!(URL_SAFE.encode(key)),
                ],
            )?;
            let made = row[0][0].as_deref() == Some("t");
            if !made && !self.names()?.contains(&project) {
                return Err(format!("PROJECT_NAME_TAKEN: someone on this hub already has a project called '{project}'; choose another name"));
            }
            self.require(&project)?;
            if made {
                self.audit_add(by, "create_project", &project)?;
            }
            made
        } else {
            let made = self
                .sql(
                    "SELECT 1 FROM ledger_projects WHERE name=?",
                    &[json!(project)],
                )?
                .is_empty();
            if made {
                self.atomic(|b| {
                    b.sql(
                        "INSERT INTO ledger_projects(name,created_by,created_at) VALUES(?,?,?)",
                        &[json!(project), json!(by), json!(at)],
                    )?;
                    b.audit_add(by, "create_project", &project)
                })?;
            }
            made
        };
        Ok(json!({"project":project,"created":created,"owner":by}))
    }
    fn checkpoint(&mut self, id: &str, project: Option<&str>) -> Run<(Value, String)> {
        if self.postgres_backend() {
            if let Some(p) = project {
                self.require(p)?;
            } else {
                for p in self.names()? {
                    self.require(&p)?;
                    if !self
                        .sql(
                            "SELECT project FROM ledger_checkpoints WHERE id=?",
                            &[json!(id)],
                        )?
                        .is_empty()
                    {
                        break;
                    }
                }
            }
        }
        let rows = self.sql(
            "SELECT project,status,payload FROM ledger_checkpoints WHERE id=?",
            &[json!(id)],
        )?;
        if rows.is_empty() || project.map_or(false, |p| rows[0][0].as_deref() != Some(p)) {
            return Err(format!("CHECKPOINT_NOT_FOUND: {id}"));
        }
        Ok((
            self.payload(rows[0][2].as_deref().unwrap())?,
            rows[0][1].clone().unwrap(),
        ))
    }
    pub fn publish(&mut self, a: &Value, by: &str) -> Run<Value> {
        let project = self.require(s(a, "project"))?;
        let kind = s(a, "type");
        if ![
            "decision",
            "progress",
            "blocker",
            "next_action",
            "artifact",
            "release",
        ]
        .contains(&kind)
        {
            return Err("CHECKPOINT_TYPE must be one of decision, progress, blocker, next_action, artifact, release".into());
        }
        let summary = text(&a["summary"]);
        if summary.is_empty() {
            return Err("CHECKPOINT_SUMMARY_REQUIRED".into());
        }
        let details = text(&a["details"]);
        if details.chars().count() > 4000 {
            return Err("DETAILS_TOO_LONG: a checkpoint is a handover note (4,000 characters at most), not a transcript".into());
        }
        let refs = a["source_refs"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(vstr)
            .collect::<Vec<_>>();
        if refs.iter().any(|r| r.chars().count() > 200) {
            return Err("SOURCE_REFS_ARE_IDS: give local ids, hashes or links, not text".into());
        }
        let artifacts = a["artifacts"].as_array().cloned().unwrap_or_default();
        let mut check = vec![summary.clone(), details.clone()];
        check.extend(refs.clone());
        check.push(py_json(&json!(artifacts)));
        reject(&check.join("\n"), "SECRET_IN_CHECKPOINT")?;
        if !s(a, "supersedes").is_empty() {
            self.checkpoint(s(a, "supersedes"), Some(&project))?;
        }
        let context = clean_context(&a["context"])?;
        let id = self.id();
        let record = json!({"id":id,"project":project,"type":kind,"summary":summary,"details":details,"actor":by,"created_at":self.at(),"artifacts":artifacts,"source_refs":refs,"supersedes":a.get("supersedes").cloned().unwrap_or(Value::Null),"context":context});
        let stored = self.store(&record)?;
        let stamp = self.stamp();
        self.atomic(|b|{b.sql("INSERT INTO ledger_checkpoints(id,project,stamp,created_at,status,payload) VALUES(?,?,?,?,?,?)",&[json!(id),json!(project),json!(stamp),record["created_at"].clone(),json!("published"),json!(stored)])?;b.audit_add(by,"publish",&format!("{project}/{id}"))})?;
        let mut result = record;
        result["status"] = json!("published");
        Ok(result)
    }
    pub fn timeline(
        &mut self,
        project: &str,
        limit: usize,
        withdrawn: bool,
        by: Option<&str>,
    ) -> Run<Value> {
        let project = self.require(project)?;
        let rows = self.sql(
            "SELECT status,payload FROM ledger_checkpoints WHERE project=? ORDER BY stamp DESC",
            &[json!(project)],
        )?;
        let mut all = vec![];
        for r in rows {
            let mut p = self.payload(r[1].as_deref().unwrap())?;
            p["status"] = json!(r[0]);
            all.push(p);
        }
        let replaced = all
            .iter()
            .filter(|p| p["status"] == "published")
            .filter_map(|p| {
                p["supersedes"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .collect::<HashSet<_>>();
        let mut out = vec![];
        for mut p in all {
            if p["status"] == "published" && replaced.contains(s(&p, "id")) {
                p["status"] = json!("superseded");
            }
            if p["status"] == "retracted" && !withdrawn {
                continue;
            }
            out.push(p);
            if out.len() >= limit {
                break;
            }
        }
        if let Some(by) = by {
            self.audit_add(by, "timeline", &project)?;
        }
        Ok(json!(out))
    }
    pub fn instructions(&mut self, project: &str) -> Run<String> {
        let project = self.require(project)?;
        let row = self.sql(
            "SELECT instructions FROM ledger_projects WHERE name=?",
            &[json!(project)],
        )?;
        match row
            .first()
            .and_then(|r| r[0].as_deref())
            .filter(|v| !v.is_empty())
        {
            Some(raw) => Ok(s(&self.payload(raw)?, "text").into()),
            None => Ok(String::new()),
        }
    }
    pub fn set_instructions(&mut self, project: &str, text_: &str, by: &str) -> Run<Value> {
        let project = self.require(project)?;
        let text = cut(text_.trim(), 4000);
        reject(&text, "SECRET_IN_INSTRUCTIONS")?;
        let stored = if text.is_empty() {
            String::new()
        } else {
            self.store(&json!({"text":text}))?
        };
        self.atomic(|b| {
            if b.sql(
                "UPDATE ledger_projects SET instructions=? WHERE name=? RETURNING name",
                &[json!(stored), json!(project)],
            )?
            .is_empty()
            {
                return Err("NOT_ALLOWED: only the project's owner sets its instructions".into());
            }
            b.audit_add(by, "set_instructions", &project)
        })?;
        Ok(json!({"project":project,"instructions":text}))
    }
    pub fn retract(&mut self, id: &str, by: &str) -> Run<Value> {
        let (mut record, was) = self.checkpoint(id, None)?;
        record["retracted_by"] = json!(by);
        record["retracted_at"] = json!(self.at());
        let stored = self.store(&record)?;
        self.atomic(|b|{
            if b.sql("UPDATE ledger_checkpoints SET status='retracted',payload=? WHERE id=? RETURNING id",&[json!(stored),json!(id)])?.is_empty(){return Err("NOT_ALLOWED: only the person who published it, or the owner, can retract it".into())}
            b.audit_add(by,"retract",&format!("{}/{id}",s(&record,"project")))
        })?;
        Ok(
            json!({"id":id,"status":"retracted","was":was,"note":"Removed from the shared project."}),
        )
    }
    pub fn members(&mut self, project: &str) -> Run<Value> {
        let project = self.require(project)?;
        if !self.postgres_backend() {
            let r = self.sql(
                "SELECT created_by FROM ledger_projects WHERE name=?",
                &[json!(project)],
            )?;
            return Ok(json!([{"member":r[0][0],"role":"owner"}]));
        }
        Ok(json!(self
            .sql(
                "SELECT member,role FROM public.ledger_access WHERE project=? ORDER BY role,member",
                &[json!(project)]
            )?
            .iter()
            .map(|r| json!({"member":r[0],"role":r[1]}))
            .collect::<Vec<_>>()))
    }
    pub fn grant(&mut self, project: &str, member: &str, role: &str, by: &str) -> Run<Value> {
        if !["owner", "editor", "viewer"].contains(&role) {
            return Err("ROLE must be one of owner, editor, viewer".into());
        }
        let project = self.require(project)?;
        self.needs_hub()?;
        let login = self.role_of(member)?;
        let result = self.atomic(|b| {
            let who = b.sql(
                "SELECT hub_grant(?,?,?)",
                &[json!(project), json!(login), json!(role)],
            )?[0][0]
                .clone()
                .unwrap();
            b.audit_add(by, "invite", &format!("{project}/{who} {role}"))?;
            Ok(who)
        })?;
        Ok(json!({"project":project,"member":result,"role":role}))
    }
    fn role_of(&mut self, member: &str) -> Run<String> {
        let r = self.sql("SELECT hub_role_of(?)", &[json!(member.trim())])?;
        Ok(r.first()
            .and_then(|r| r[0].clone())
            .unwrap_or_else(|| member_role(member)))
    }
    pub fn revoke(&mut self, project: &str, member: &str, by: &str) -> Run<Value> {
        let project = self.require(project)?;
        self.needs_hub()?;
        let login = self.role_of(member)?;
        let removed = self.atomic(|b| {
            b.audit_add(by, "remove_member", &format!("{project}/{member}"))?;
            Ok(
                b.sql("SELECT hub_revoke(?,?)", &[json!(project), json!(login)])?[0][0].as_deref()
                    == Some("t"),
            )
        })?;
        Ok(
            json!({"project":project,"member":member,"removed":removed,"note":"Their access to this project ended now."}),
        )
    }
    fn needs_hub(&self) -> Run<()> {
        if self.postgres_backend() {
            Ok(())
        } else {
            Err("NO_HUB: this project is on this PC only; host a hub (or move it to one) before adding people".into())
        }
    }
    pub fn projects(&mut self) -> Run<Value> {
        let mut out = vec![];
        for project in self.names()? {
            self.require(&project)?;
            let r = self.sql(
                "SELECT created_by,created_at FROM ledger_projects WHERE name=?",
                &[json!(project)],
            )?;
            let last=self.sql("SELECT created_at FROM ledger_checkpoints WHERE project=? AND status='published' ORDER BY stamp DESC LIMIT 1",&[json!(project)])?;
            let count = self.sql(
                "SELECT count(*) FROM ledger_checkpoints WHERE project=? AND status='published'",
                &[json!(project)],
            )?[0][0]
                .as_ref()
                .unwrap()
                .parse::<u64>()
                .map_err(err)?;
            out.push(json!({"project":project,"created_by":r[0][0],"created_at":r[0][1],"checkpoints":count,"last_shared_at":last.first().and_then(|r|r[0].clone())}));
        }
        Ok(json!(out))
    }
    pub fn audit(&mut self, limit: usize) -> Run<Value> {
        let mut rows = vec![];
        if self.postgres_backend() {
            for project in self.names()? {
                self.require(&project)?;
                rows.extend(self.sql("SELECT a.at,COALESCE(acc.member,a.actor_role),a.action,a.target,a.stamp FROM ledger_audit a LEFT JOIN public.ledger_accounts acc ON acc.member_role=a.actor_role ORDER BY a.stamp DESC LIMIT ?",&[json!(limit)])?);
            }
        } else {
            rows = self.sql(
                "SELECT at,actor,action,target,stamp FROM ledger_audit ORDER BY stamp DESC LIMIT ?",
                &[json!(limit)],
            )?;
        }
        rows.sort_by(|a, b| b[4].cmp(&a[4]));
        Ok(json!(rows
            .iter()
            .take(limit)
            .map(|r| json!({"at":r[0],"actor":r[1],"action":r[2],"target":r[3]}))
            .collect::<Vec<_>>()))
    }
    pub fn control(&mut self, a: &Value) -> Run<Value> {
        let by = a["by"].as_str().unwrap_or(&self.by).to_string();
        match s(a, "action") {
            "create_project" => self.create(s(a, "project"), &by, a["at"].as_str()),
            "publish" => self.publish(a, &by),
            "timeline" => self.timeline(
                s(a, "project"),
                a["limit"].as_u64().unwrap_or(30) as usize,
                a["include_withdrawn"] == true,
                a["by"].as_str(),
            ),
            "retract" => self.retract(s(a, "checkpoint_id"), &by),
            "instructions" => self.instructions(s(a, "project")).map(|s| json!(s)),
            "set_instructions" => self.set_instructions(s(a, "project"), s(a, "instructions"), &by),
            "members" => self.members(s(a, "project")),
            "invite" => self.grant(
                s(a, "project"),
                s(a, "member"),
                a["role"].as_str().unwrap_or("viewer"),
                &by,
            ),
            "remove_member" => self.revoke(s(a, "project"), s(a, "member"), &by),
            "names" => self.names().map(|n| json!(n)),
            "projects" => self.projects(),
            "audit" => self.audit(a["limit"].as_u64().unwrap_or(50) as usize),
            _ => Err("UNKNOWN_PROJECT_ACTION".into()),
        }
    }
}

pub fn member_role(member: &str) -> String {
    let lower = crate::text::casefold(member);
    let slug = regex::Regex::new("[^a-z0-9]+")
        .unwrap()
        .replace_all(&lower, "_");
    let slug = cut(slug.trim_matches('_'), 20);
    let slug = if slug.is_empty() { "member" } else { &slug };
    format!(
        "gm_m_{slug}_{}",
        &hex::encode(Sha256::digest(member.as_bytes()))[..6]
    )
}
fn reject(text: &str, prefix: &str) -> Run<()> {
    let found = scan(text)?;
    if found.is_empty() {
        Ok(())
    } else {
        Err(format!("{prefix}: {}", found.join(", ")))
    }
}
pub fn scan(text: &str) -> Run<Vec<String>> {
    let raw: Vec<(String, String)> =
        serde_json::from_str(include_str!("secret_patterns.json")).unwrap();
    let mut found = vec![];
    for (pattern, replacement) in raw {
        let re = fancy_regex::Regex::new(&pattern).map_err(err)?;
        if replacement == "LUHN" {
            for m in re.find_iter(text) {
                let m = m.map_err(err)?;
                let digits = m
                    .as_str()
                    .chars()
                    .filter_map(|c| c.to_digit(10))
                    .collect::<Vec<_>>();
                let total = digits
                    .iter()
                    .rev()
                    .enumerate()
                    .map(|(i, d)| {
                        if i % 2 == 0 {
                            *d
                        } else if *d > 4 {
                            2 * d - 9
                        } else {
                            2 * d
                        }
                    })
                    .sum::<u32>();
                if (13..=19).contains(&digits.len()) && total % 10 == 0 {
                    found.push("REDACTED_CARD".to_string());
                    break;
                }
            }
        } else if re.is_match(text).map_err(err)? {
            let kind = replacement
                .chars()
                .filter(|c| !matches!(c, '\\' | '[' | ']') && !c.is_ascii_digit())
                .collect::<String>();
            found.push(kind.trim_matches(['_', ' ']).to_string());
        }
    }
    let random =
        fancy_regex::Regex::new(r"(?<![A-Za-z0-9_\-])[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])")
            .unwrap();
    if random
        .find_iter(text)
        .filter_map(Result::ok)
        .any(|m| crate::redact::random(m.as_str()))
    {
        found.push("random token".into());
    }
    found.sort();
    found.dedup();
    Ok(found)
}
pub fn clean_context(context: &Value) -> Run<Value> {
    if context.is_null() || context == &json!({}) {
        return Ok(json!({}));
    }
    let fields = "what, where, why, verification, remaining, review_focus, addresses, evidence";
    let object = context
        .as_object()
        .ok_or_else(|| format!("CONTEXT: an object with {fields}"))?;
    let mut out = json!({});
    for (k, v) in object {
        if ["addresses", "evidence"].contains(&k.as_str()) {
            let values = if let Some(a) = v.as_array() {
                a.clone()
            } else {
                vec![v.clone()]
            };
            let values = values
                .iter()
                .map(text)
                .filter(|v| !v.is_empty())
                .collect::<Vec<_>>();
            if values.iter().any(|v| v.chars().count() > 300) {
                return Err(format!(
                    "CONTEXT_{}: ids and links only, not text",
                    k.to_uppercase()
                ));
            }
            out[k] = json!(values);
        } else if [
            "what",
            "where",
            "why",
            "verification",
            "remaining",
            "review_focus",
        ]
        .contains(&k.as_str())
        {
            let value = text(v);
            if value.chars().count() > 2000 {
                return Err(format!(
                    "CONTEXT_{}_TOO_LONG: 2,000 characters at most",
                    k.to_uppercase()
                ));
            }
            if !value.is_empty() {
                out[k] = json!(value);
            }
        } else {
            return Err(format!("CONTEXT_FIELD '{k}': use {fields}"));
        }
    }
    reject(&py_json(&out), "SECRET_IN_CONTEXT")?;
    Ok(out)
}

fn database_uri(uri: &str, database: &str) -> Run<String> {
    let (base, query) = uri.split_once('?').map_or((uri, ""), |(b, q)| (b, q));
    let split = base
        .rfind('/')
        .filter(|i| *i > base.find("://").unwrap_or(0) + 2)
        .ok_or("INVALID_HUB_URI")?;
    Ok(format!(
        "{}/{}{}{}",
        &base[..split],
        database,
        if query.is_empty() { "" } else { "?" },
        query
    ))
}
fn literal(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}
fn ident(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
}

/// Executes the reviewed SQL definitions verbatim; all caller names remain SQL parameters.
pub fn prepare_hub(admin_uri: &str, owner: &str) -> Run<()> {
    let mut admin = Hub::raw(&database_uri(admin_uri, "postgres")?)?;
    if admin
        .execute("SELECT 1 FROM pg_database WHERE datname='gmhub'", &[])?
        .is_empty()
    {
        admin.execute("CREATE DATABASE gmhub", &[])?;
    }
    if admin
        .execute("SELECT 1 FROM pg_roles WHERE rolname='gm_team'", &[])?
        .is_empty()
    {
        admin.execute("CREATE ROLE gm_team NOLOGIN", &[])?;
    }
    for query in [
        "GRANT gm_team TO graphmind",
        "REVOKE CONNECT ON DATABASE gmhub FROM PUBLIC",
        "GRANT CONNECT ON DATABASE gmhub TO gm_team",
        "REVOKE TEMPORARY ON DATABASE gmhub FROM PUBLIC",
        "REVOKE CONNECT ON DATABASE graphmind FROM PUBLIC",
        "REVOKE CONNECT ON DATABASE graphmind FROM gm_team",
    ] {
        admin.execute(query, &[])?;
    }
    let mut hub = Hub::raw(&database_uri(admin_uri, "gmhub")?)?;
    for query in include_str!("project_sql/directory.sql")
        .split(';')
        .filter(|s| !s.trim().is_empty())
    {
        hub.execute(query, &[])?;
    }
    hub.execute(
        "INSERT INTO hub_template VALUES(1,$1) ON CONFLICT(id) DO UPDATE SET ddl=EXCLUDED.ddl",
        &[Some(
            include_str!("project_sql/project_template.sql").into(),
        )],
    )?;
    for query in include_str!("project_sql/hub_functions.sql")
        .split("$f$;")
        .filter(|s| !s.trim().is_empty())
    {
        let query = if query.trim_end().ends_with("$f$") {
            query.into()
        } else {
            format!("{query}$f$")
        };
        hub.execute(&query, &[])?;
    }
    for signature in include_str!("project_sql/hub_function_names.txt")
        .lines()
        .chain(include_str!("project_sql/hub_only.txt").lines())
    {
        hub.execute(
            &format!("REVOKE ALL ON FUNCTION {signature} FROM PUBLIC"),
            &[],
        )?;
    }
    for signature in include_str!("project_sql/hub_function_names.txt").lines() {
        hub.execute(
            &format!("GRANT EXECUTE ON FUNCTION {signature} TO gm_team"),
            &[],
        )?;
    }
    for query in [
        "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
        "GRANT USAGE ON SCHEMA public TO gm_team",
        "GRANT SELECT(name,schema,created_by,created_at) ON hub_projects TO gm_team",
        "GRANT SELECT ON ledger_accounts,ledger_access TO gm_team",
    ] {
        hub.execute(query, &[])?;
    }
    for query in include_str!("project_sql/directory_policies.sql")
        .split(';')
        .filter(|s| !s.trim().is_empty())
    {
        hub.execute(query, &[])?;
    }
    hub.execute(
        "INSERT INTO ledger_accounts VALUES('graphmind',$1) ON CONFLICT DO NOTHING",
        &[Some(owner.into())],
    )?;
    for row in hub.execute("SELECT schema FROM hub_projects", &[])? {
        let schema = row[0].as_ref().unwrap();
        let policy = hub.execute(
            "SELECT format($1::text,$2::text,$3::text,$4::text,$5::text)",
            &[
                Some(include_str!("project_sql/retract_policy.sql").into()),
                Some(schema.clone()),
                Some(format!("{schema}_r")),
                Some(format!("{schema}_w")),
                Some(format!("{schema}_o")),
            ],
        )?[0][0]
            .clone()
            .unwrap();
        for query in policy.split(';').filter(|s| !s.trim().is_empty()) {
            hub.execute(query, &[])?;
        }
    }
    hub.execute("SELECT hub_join(p.schema || CASE a.role WHEN 'owner' THEN '_o' WHEN 'editor' THEN '_w' ELSE '_r' END,a.member_role) FROM ledger_access a JOIN hub_projects p ON p.name=a.project",&[])?;
    migrate_shared(admin_uri, &mut hub)?;
    Ok(())
}

fn migrate_shared(admin_uri: &str, hub: &mut Hub) -> Run<()> {
    let mut old = Hub::raw(&database_uri(admin_uri, "graphmind")?)?;
    if old.execute("SELECT to_regclass('public.ledger_projects')", &[])?[0][0].is_none() {
        return Ok(());
    }
    let password = settings::config()["share_password"]
        .as_str()
        .map(str::to_string);
    let key = password.map(|password| {
        let mut raw = [0u8; 32];
        hkdf::Hkdf::<Sha256>::new(Some(b"graph-mind ledger"), password.as_bytes())
            .expand(b"ledger key v1", &mut raw)
            .unwrap();
        LineKey::from_fernet(&URL_SAFE.encode(raw)).unwrap()
    });
    let has = |old: &mut Hub, table: &str| -> Run<bool> {
        Ok(
            old.execute("SELECT to_regclass($1)", &[Some(format!("public.{table}"))])?[0][0]
                .is_some(),
        )
    };
    let accounts = if has(&mut old, "ledger_accounts")? {
        old.execute("SELECT member_role,member FROM ledger_accounts", &[])?
    } else {
        vec![]
    };
    let access = if has(&mut old, "ledger_access")? {
        old.execute(
            "SELECT member_role,project,role,member FROM ledger_access",
            &[],
        )?
    } else {
        vec![]
    };
    for row in accounts
        .into_iter()
        .chain([vec![Some("graphmind".into()), Some(actor())]])
    {
        hub.execute(
            "INSERT INTO ledger_accounts VALUES($1,$2) ON CONFLICT DO NOTHING",
            &row,
        )?;
    }
    for row in old.execute(
        "SELECT name,created_by,created_at,instructions FROM ledger_projects",
        &[],
    )? {
        let project = row[0].clone().unwrap();
        if !hub
            .execute(
                "SELECT 1 FROM hub_projects WHERE name=$1",
                &[Some(project.clone())],
            )?
            .is_empty()
        {
            continue;
        }
        let owner = access
            .iter()
            .find(|r| r[1].as_deref() == Some(&project) && r[2].as_deref() == Some("owner"))
            .and_then(|r| r[0].clone())
            .unwrap_or("graphmind".into());
        let mut raw = [0u8; 32];
        getrandom::getrandom(&mut raw).map_err(err)?;
        let encoded = URL_SAFE.encode(raw);
        let new = LineKey::from_fernet(&encoded)?;
        let reseal = |stored: &str| -> Run<String> {
            let raw = if stored.starts_with("gAAAAA") && key.is_some() {
                key.as_ref()
                    .unwrap()
                    .open(stored)
                    .ok_or("INVALID_PROJECT_KEY")?
            } else {
                stored.as_bytes().to_vec()
            };
            new.seal(&raw)
        };
        hub.execute("BEGIN", &[])?;
        let result: Run<()> = (|| {
            hub.execute(
                "SELECT hub_create_project_for($1,$2,$3,$4,$5)",
                &[
                    Some(owner.clone()),
                    Some(project.clone()),
                    row[1].clone(),
                    row[2].clone(),
                    Some(encoded),
                ],
            )?;
            let schema = hub.execute(
                "SELECT schema FROM hub_projects WHERE name=$1",
                &[Some(project.clone())],
            )?[0][0]
                .clone()
                .unwrap();
            if let Some(instructions) = row[3].as_deref().filter(|s| !s.is_empty()) {
                hub.execute(
                    &format!(
                        "UPDATE {}.ledger_projects SET instructions=$1",
                        ident(&schema)
                    ),
                    &[Some(reseal(instructions)?)],
                )?;
            }
            for r in access
                .iter()
                .filter(|r| r[1].as_deref() == Some(&project) && r[0].as_deref() != Some(&owner))
            {
                hub.execute(
                    "INSERT INTO ledger_accounts VALUES($1,$2) ON CONFLICT DO NOTHING",
                    &[r[0].clone(), r[3].clone()],
                )?;
                hub.execute(
                    "SELECT hub_set_member($1,$2,$3)",
                    &[Some(project.clone()), r[0].clone(), r[2].clone()],
                )?;
            }
            for r in old.execute("SELECT id,stamp,created_at,status,actor_role,payload FROM ledger_checkpoints WHERE project=$1",&[Some(project.clone())])? {
                hub.execute(&format!("INSERT INTO {}.ledger_checkpoints(id,project,stamp,created_at,status,actor_role,payload) VALUES($1,$2,$3,$4,$5,$6,$7)",ident(&schema)),&[r[0].clone(),Some(project.clone()),r[1].clone(),r[2].clone(),r[3].clone(),r[4].clone(),Some(reseal(r[5].as_deref().unwrap())?)])?;
            }
            for r in old.execute("SELECT stamp,at,actor_role,actor,action,target FROM ledger_audit WHERE target=$1 OR left(target,length($1)+1)=$1||'/'",&[Some(project.clone())])?{hub.execute(&format!("INSERT INTO {}.ledger_audit VALUES($1,$2,$3,$4,$5,$6)",ident(&schema)),&r)?;}
            Ok(())
        })();
        hub.execute(if result.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
        result?;
    }
    for table in [
        "ledger_projects",
        "ledger_checkpoints",
        "ledger_artifacts",
        "ledger_access",
        "ledger_reviews",
        "ledger_audit",
        "ledger_accounts",
    ] {
        if has(&mut old, table)? {
            let mut kept = format!("old_{table}");
            let mut n = 1;
            while has(&mut old, &kept)? {
                n += 1;
                kept = format!("old{n}_{table}");
            }
            old.execute(
                &format!("ALTER TABLE {} RENAME TO {}", ident(table), ident(&kept)),
                &[],
            )?;
        }
    }
    Ok(())
}

pub fn team(code: &str) -> Run<Ledger> {
    let body = code
        .trim()
        .strip_prefix("gmt1.")
        .ok_or("INVALID_TEAM_CODE: a team invite starts with gmt1.")?;
    let raw = URL_SAFE
        .decode(body)
        .or_else(|_| URL_SAFE_NO_PAD.decode(body))
        .map_err(|_| "INVALID_TEAM_CODE: a team invite starts with gmt1.")?;
    let value: Value = serde_json::from_slice(&raw)
        .map_err(|_| "INVALID_TEAM_CODE: a team invite starts with gmt1.")?;
    let login = s(&value, "u");
    if login.is_empty()
        || login.len() > 63
        || !login
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
    {
        return Err("INVALID_TEAM_CODE: the invite's login or address is malformed".into());
    }
    let code = format!(
        "gm1.{}",
        URL_SAFE_NO_PAD.encode(
            json!({"h":value["h"],"p":value["p"],"k":value["k"],"c":value["c"]}).to_string()
        )
    );
    let uri = crate::sharing_pg::joined(&code)
        .map_err(|_| "INVALID_TEAM_CODE: the invite's login or address is malformed")?;
    let uri = uri.replacen(
        "postgresql://graphmind:",
        &format!("postgresql://{login}:"),
        1,
    );
    let uri = database_uri(&uri, "gmhub")?;
    let host = value["h"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("?");
    let mut ledger = Ledger::postgres(&uri, s(&value, "n"), "", login)
        .map_err(|_| format!("team hub at {host}"))?;
    let rows = ledger.sql(
        "SELECT member FROM ledger_accounts WHERE member_role=current_user",
        &[],
    )?;
    if let Some(name) = rows.first().and_then(|r| r[0].clone()) {
        ledger.by = name;
    }
    ledger.where_ = format!("team hub at {host} (as {})", ledger.by);
    Ok(ledger)
}
fn own() -> Run<Ledger> {
    let config = settings::config();
    let raw = std::env::var("TURNBOOK_FOLDER")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| s(&config, "memory_folder").into());
    let uri = if config["hosts_projects"] == true || raw == "local" {
        Some(crate::sharing_pg::local()?)
    } else if raw.starts_with("gm1.") {
        Some(crate::sharing_pg::joined(&raw)?)
    } else if raw.starts_with("postgres://") || raw.starts_with("postgresql://") {
        Some(raw)
    } else {
        None
    };
    match uri {
        Some(uri) => {
            if uri.contains("@127.0.0.1:") {
                let admin = uri.replacen("//graphmind@", "//postgres@", 1);
                prepare_hub(&admin, &actor())?;
            }
            let mut book = Ledger::postgres(
                &database_uri(&uri, "gmhub")?,
                &actor(),
                "your project hub",
                "graphmind",
            )
            .map_err(|_| "your project hub")?;
            let rows = book.sql(
                "SELECT member FROM ledger_accounts WHERE member_role=current_user",
                &[],
            )?;
            if let Some(name) = rows.first().and_then(|r| r[0].clone()) {
                book.by = name;
            }
            Ok(book)
        }
        None => Ledger::local(&crate::writes::home().join("ledger.sqlite"), &actor()),
    }
}
fn ledgers() -> (Vec<Ledger>, Vec<String>) {
    let mut found = vec![];
    let mut missing = vec![];
    match own() {
        Ok(book) => found.push(book),
        Err(e) => missing.push(e),
    }
    for code in settings::config()["team_hubs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        match team(code) {
            Ok(book) => found.push(book),
            Err(e) => missing.push(e),
        }
    }
    (found, missing)
}
fn ledger_for(project: &str) -> Run<Ledger> {
    let project = name(project)?;
    let (books, missing) = ledgers();
    for mut book in books {
        if book.names()?.contains(&project) {
            return Ok(book);
        }
    }
    if !missing.is_empty() {
        return Err(missing.join(", "));
    }
    Err(format!(
        "PROJECT_NOT_FOUND: '{project}' is in none of your project brains"
    ))
}
fn home_ledger(hub: &str) -> Run<Ledger> {
    let config = settings::config();
    let codes = config["team_hubs"].as_array().cloned().unwrap_or_default();
    let personal = std::env::var("TURNBOOK_FOLDER")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| s(&config, "memory_folder").into());
    let has_own = config["hosts_projects"] == true
        || personal == "local"
        || personal.starts_with("postgres")
        || personal.starts_with("gm1.");
    if !hub.is_empty() || (!codes.is_empty() && !has_own) {
        let mut matches = vec![];
        let mut labels = vec![];
        for code in codes.iter().filter_map(Value::as_str) {
            let raw = code.strip_prefix("gmt1.").ok_or("INVALID_TEAM_CODE")?;
            let raw = URL_SAFE_NO_PAD
                .decode(raw.trim_end_matches('='))
                .map_err(err)?;
            let v: Value = serde_json::from_slice(&raw).map_err(err)?;
            let label = v["h"]
                .as_array()
                .ok_or("INVALID_TEAM_CODE")?
                .iter()
                .map(vstr)
                .collect::<Vec<_>>()
                .join(", ");
            if hub.is_empty() || label.contains(hub) {
                matches.push(code.to_string());
            }
            labels.push(label);
        }
        if matches.len() != 1 {
            return Err(format!(
                "HUB_REQUIRED: say which hub the project goes on (`hub`): {}",
                labels.join("; ")
            ));
        }
        return team(&matches[0]);
    }
    own()
}
pub fn bind(folder: &str, project: &str) -> Run<String> {
    let path = crate::watchers::resolve(Path::new(folder))
        .to_string_lossy()
        .into_owned();
    let mut folders = settings::config()["project_folders"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    folders.insert(path.clone(), json!(name(project)?));
    settings::save(&json!({"project_folders":folders}))?;
    Ok(path)
}
fn folder_project(folder: &str) -> Option<String> {
    let cwd = if folder.is_empty() {
        std::env::current_dir().ok()?
    } else {
        crate::watchers::resolve(Path::new(folder))
    };
    let config = settings::config();
    for p in cwd.ancestors() {
        if let Some(project) = config["project_folders"][p.to_string_lossy().as_ref()].as_str() {
            return Some(project.into());
        }
    }
    None
}
pub fn git_link(folder: &Path) -> Option<Value> {
    fn git(folder: &Path, args: &[&str]) -> Option<String> {
        let mut c = std::process::Command::new("git");
        c.arg("-C")
            .arg(folder)
            .args(args)
            .stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x08000000);
        }
        let out = c.output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
    let commit = git(folder, &["rev-parse", "HEAD"])?;
    let remote = git(folder, &["remote", "get-url", "origin"]).unwrap_or_default();
    let remote = regex::Regex::new(r"//[^/@]+@")
        .unwrap()
        .replace_all(&remote, "//")
        .into_owned();
    let top = git(folder, &["rev-parse", "--show-toplevel"])
        .unwrap_or_else(|| folder.to_string_lossy().into_owned());
    let repo = if remote.is_empty() {
        Path::new(&top).file_name()?.to_string_lossy().into_owned()
    } else {
        remote
    };
    let mut link = json!({"kind":"git","repo":repo,"branch":git(folder,&["rev-parse","--abbrev-ref","HEAD"]),"commit":commit,"uncommitted_changes":git(folder,&["status","--porcelain"]).map_or(false,|s|!s.is_empty()),"stage":"committed"});
    let branches = git(folder, &["branch", "-r", "--contains", &commit]).unwrap_or_default();
    if !branches.is_empty() {
        link["stage"] = json!("pushed");
    }
    let default = git(
        folder,
        &["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
    )
    .unwrap_or("origin/main".into());
    if !branches.is_empty() && branches.split_whitespace().any(|s| s == default) {
        link["stage"] = json!("merged");
    }
    if let Some(tags) = git(folder, &["tag", "--contains", &commit]).filter(|s| !s.is_empty()) {
        if link["stage"] == "merged" {
            link["stage"] = json!("released");
            link["release"] = json!(tags.lines().next().unwrap());
        }
    }
    if link["stage"] == "pushed" {
        let mut c = std::process::Command::new("gh");
        c.args([
            "pr",
            "view",
            link["branch"].as_str().unwrap_or(""),
            "--json",
            "url,number,state",
        ])
        .current_dir(folder)
        .stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x08000000);
        }
        if let Ok(out) = c.output() {
            if out.status.success() {
                if let Ok(p) = serde_json::from_slice::<Value>(&out.stdout) {
                    link["pr"] = json!({"number":p["number"],"url":p["url"]});
                    link["stage"] = json!(match s(&p, "state") {
                        "OPEN" => "pr_open",
                        "MERGED" => "merged",
                        _ => "pushed",
                    });
                }
            }
        }
    }
    Some(link)
}
fn unsafe_argument(value: &str) -> bool {
    value.chars().any(|c| "\"'`$;&|<>%^!\r\n\0".contains(c))
}
fn name_required() -> Value {
    json!({"status":"NAME_REQUIRED","note":"Teammates would see this PC's name. Ask the user which name they should see (e.g. 고요한), call set_name with it, then do this again."})
}
pub fn checkpoint_tool(a: &Value, terminal: bool) -> Value {
    match checkpoint_inner(a, terminal) {
        Ok(v) => v,
        Err(e) => {
            let refused = [
                "PROJECT_",
                "CHECKPOINT_",
                "SOURCE_",
                "CONTEXT",
                "SECRET_",
                "NOT_ALLOWED",
                "NAME",
                "ROLE",
                "NO_",
                "LAST_OWNER",
                "MEMBER",
                "HUB_REQUIRED",
                "INVALID_",
                "UNSAFE_",
                "PATH_",
                "FILES_",
                "DETAILS_",
                "LINK_",
            ]
            .iter()
            .any(|p| e.starts_with(p));
            if refused {
                json!({"status":"REFUSED","reason":e})
            } else {
                json!({"status":"UNAVAILABLE","unreachable":e,"note":"The project hub cannot be reached right now, so its latest shared state is unknown. Tell the user that; do not answer from memory or guess."})
            }
        }
    }
}
fn checkpoint_inner(a: &Value, terminal: bool) -> Run<Value> {
    let action = s(a, "action");
    let settings_ = settings::config();
    let mut a = a.clone();
    a.as_object_mut()
        .ok_or("INVALID_PROJECT_REQUEST")?
        .remove("by");
    a.as_object_mut().unwrap().remove("at");
    if s(&a, "project").is_empty() {
        if let Some(project) = folder_project(s(&a, "workspace")) {
            a["project"] = json!(project);
        }
    }
    let project = s(&a, "project").to_string();
    if action == "projects" {
        let (books, missing) = ledgers();
        let mut out = vec![];
        for mut b in books {
            for p in b.projects()?.as_array().unwrap() {
                let mut p = p.clone();
                p["ledger"] = json!(b.where_);
                out.push(p);
            }
        }
        let mut out = json!({"projects":out});
        if !missing.is_empty() {
            out["unreachable"] = json!(missing);
            out["note"]=json!("Some project hubs cannot be reached right now; their projects are missing from this list, not gone.");
        }
        return Ok(out);
    }
    if action == "set_name" {
        let name_ = if !s(&a, "name").is_empty() {
            s(&a, "name")
        } else {
            s(&a, "member")
        };
        let name_ = name_.split_whitespace().collect::<Vec<_>>().join(" ");
        if name_.is_empty() || name_.chars().count() > 40 {
            return Err("NAME: 1 to 40 characters, as teammates should see it (e.g. 고요한)".into());
        }
        let was = actor();
        settings::save(&json!({"user_name":name_}))?;
        let (books, missing) = ledgers();
        let (mut renamed, mut taken) = (vec![], vec![]);
        for mut b in books {
            if b.postgres_backend() {
                match b.sql("SELECT hub_rename(?)", &[json!(name_)]) {
                    Ok(_) => renamed.push(b.where_),
                    Err(e) if e.contains("NAME_TAKEN") => taken.push(b.where_),
                    Err(e) => return Err(e),
                }
            }
        }
        let note = format!(
            "Checkpoints already written keep the name they were written with.{}",
            if taken.is_empty() {
                ""
            } else {
                " On the hubs in taken_on someone already has this name: choose another."
            }
        );
        return Ok(
            json!({"name":name_,"was":was,"renamed_on":renamed,"taken_on":taken,"unreachable":missing,"note":note}),
        );
    }
    if ["host", "invite"].contains(&action) && s(&settings_, "user_name").is_empty() {
        return Ok(name_required());
    }
    if ["host", "invite"].contains(&action) && !terminal {
        let command = if action == "host" {
            "turnbook team host".into()
        } else {
            let projects = a["projects"].as_array().cloned().unwrap_or_else(|| {
                if project.is_empty() {
                    vec![]
                } else {
                    vec![json!(project)]
                }
            });
            if s(&a, "member").is_empty() || projects.is_empty() {
                return Err("MEMBER_AND_PROJECTS_REQUIRED: who, and which projects".into());
            }
            if unsafe_argument(s(&a, "member"))
                || projects.iter().any(|p| unsafe_argument(&vstr(p)))
            {
                return Err("UNSAFE_CHARACTERS".into());
            }
            format!(
                "turnbook team invite \"{}\" --role {}{}",
                s(&a, "member"),
                a["role"].as_str().unwrap_or("viewer"),
                projects
                    .iter()
                    .map(|p| format!(" --project \"{}\"", vstr(p)))
                    .collect::<String>()
            )
        };
        return Ok(
            json!({"status":"RUN_IN_TERMINAL","command":command,"note":"For the user's safety access is not given from a chat: show them this command to run in a terminal (PowerShell or Terminal). The invite code appears only there."}),
        );
    }
    if action == "host" {
        return host(true);
    }
    if action == "invite" && terminal {
        let names = a["projects"].as_array().cloned().unwrap_or_else(|| {
            if project.is_empty() {
                vec![]
            } else {
                vec![json!(project)]
            }
        });
        if names.is_empty() {
            return Err("PROJECTS_REQUIRED: which projects to add them to".into());
        }
        let mut result = add_account(s(&a, "member"), false, true)?;
        let mut granted = vec![];
        for p in names {
            let p = p.as_str().ok_or("PROJECT_NAME")?;
            let mut book = ledger_for(p)?;
            granted.push(book.grant(
                p,
                s(&a, "member"),
                a["role"].as_str().unwrap_or("viewer"),
                &book.by.clone(),
            )?);
        }
        result["granted"] = json!(granted);
        return Ok(result);
    }
    if action == "join_team" {
        return join_team(s(&a, "code"), a["name"].as_str());
    }
    if action == "leave_team" {
        let codes = settings_["team_hubs"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        for code in &codes {
            let mut book = team(code.as_str().ok_or("INVALID_TEAM_CODE")?)?;
            if book.names()?.contains(&name(&project)?) {
                settings::save(
                    &json!({"team_hubs":codes.iter().filter(|c|*c!=code).cloned().collect::<Vec<_>>()}),
                )?;
                return Ok(json!({"left":book.where_}));
            }
        }
        return Err(format!(
            "PROJECT_NOT_FOUND: no joined team hub holds '{project}'"
        ));
    }
    if action == "members" && project.is_empty() {
        if settings_["hosts_projects"] == true || settings_["memory_folder"] == "local" {
            return admin_action("users", &json!({})).map(|v| json!({"accounts":v}));
        }
        return Err("PROJECT_REQUIRED: whose members, in which project".into());
    }
    if action == "remove_member" && project.is_empty() {
        return Err("PROJECT_REQUIRED: remove them from which project. To close their account on this hub: turnbook-hub remove-user <name>".into());
    }
    if project.is_empty() && action != "audit" {
        return Err("PROJECT_REQUIRED: name the project (or bind this folder to one with create_project + path)".into());
    }
    if action == "set_instructions" && !terminal {
        if unsafe_argument(&project) {
            return Err("UNSAFE_CHARACTERS".into());
        }
        let folder = crate::writes::home().join("pending-instructions");
        std::fs::create_dir_all(&folder).map_err(err)?;
        std::fs::write(
            folder.join(format!(
                "{}.txt",
                &hex::encode(Sha256::digest(project.as_bytes()))[..16]
            )),
            settings::text_newlines(s(&a, "instructions")),
        )
        .map_err(err)?;
        return Ok(
            json!({"status":"RUN_IN_TERMINAL","command":format!("turnbook team instructions \"{project}\""),"note":"For the team's safety instructions are not changed from a chat: show the user this command to run in a terminal. It shows the new text and applies it once they confirm."}),
        );
    }
    let mut ledger = if action == "create_project" {
        home_ledger(s(&a, "hub"))?
    } else if action == "audit" && project.is_empty() {
        own()?
    } else {
        ledger_for(&project)?
    };
    if action == "create_project"
        && ["", "graphmind"].contains(&ledger.role.as_str())
        && s(&settings_, "user_name").is_empty()
    {
        return Ok(name_required());
    }
    let result: Run<Value> = (|| {
        let mut result = match action {
            "timeline" => {
                json!({"project":project,"instructions":ledger.instructions(&project)?,"checkpoints":ledger.timeline(&project,30,false,Some(&ledger.by.clone()))?})
            }
            "members" => json!({"project":project,"members":ledger.members(&project)?}),
            "audit" => json!({"audit":ledger.audit(50)?}),
            "attach" => {
                let target = s(&a, "path").trim().to_string();
                if target.is_empty() {
                    return Err("PATH_REQUIRED: a git folder, or a link".into());
                }
                let link = if regex::Regex::new(r"(?i)^[a-z][a-z0-9+.-]*://")
                    .unwrap()
                    .is_match(&target)
                {
                    if target.chars().count() > 500 {
                        return Err("LINK_TOO_LONG: give the address, not the content".into());
                    }
                    json!({"kind":"link","url":target})
                } else {
                    let path = crate::watchers::resolve(Path::new(&target));
                    git_link(if path.is_dir(){&path}else{path.parent().unwrap_or(&path)}).ok_or("FILES_STAY_WHERE_THEY_ARE: the shared brain keeps links, not files. Share the file in Slack or a drive and attach its link, or attach a git folder to link its commit.")?
                };
                a["artifacts"] = json!([link]);
                if s(&a, "type").is_empty() {
                    a["type"] = json!("artifact");
                }
                if s(&a, "summary").is_empty() {
                    a["summary"] = if link["kind"] == "link" {
                        json!(target)
                    } else {
                        json!(format!(
                            "{} {} @ {}",
                            s(&link, "repo"),
                            s(&link, "stage"),
                            cut(s(&link, "commit"), 8)
                        ))
                    };
                }
                ledger.publish(&a, &ledger.by.clone())?
            }
            _ => ledger.control(&a)?,
        };
        if action == "create_project" && !s(&a, "path").is_empty() {
            result["bound_folder"] = json!(bind(s(&a, "path"), &project)?);
        }
        result["ledger"] = json!(ledger.where_);
        Ok(result)
    })();
    match result {
        Ok(v) => Ok(v),
        Err(e)
            if e.starts_with("UndefinedTable:")
                || e.starts_with("DatabaseError:")
                || e.starts_with("UniqueViolation:") =>
        {
            Err(e)
        }
        Err(e) => Ok(json!({"status":"REFUSED","reason":e,"ledger":ledger.where_})),
    }
}
pub fn validate_team(code:&str)->Run<()> {
    let body=code.trim().strip_prefix("gmt1.").ok_or("INVALID_TEAM_CODE")?;
    let raw=URL_SAFE.decode(body).or_else(|_|URL_SAFE_NO_PAD.decode(body)).map_err(|_|"INVALID_TEAM_CODE")?;
    let v:Value=serde_json::from_slice(&raw).map_err(|_|"INVALID_TEAM_CODE")?;
    v["n"].as_str().ok_or("INVALID_TEAM_CODE")?;
    let user=s(&v,"u");if user.is_empty()||user.len()>63||!user.bytes().all(|c|c.is_ascii_lowercase()||c.is_ascii_digit()||c==b'_'){return Err("INVALID_TEAM_CODE".into())}
    crate::sharing_pg::validate_code(&format!("gm1.{}",URL_SAFE_NO_PAD.encode(json!({"h":v["h"],"p":v["p"],"k":v["k"],"c":v["c"]}).to_string())))
}
pub fn join_team(code: &str, requested_name: Option<&str>) -> Run<Value> {
    join_team_impl(code,requested_name,true)
}
pub fn join_team_install(code: &str, requested_name: Option<&str>) -> Run<Value> {
    join_team_impl(code,requested_name,false)
}
fn join_team_impl(code: &str, requested_name: Option<&str>, interactive:bool) -> Run<Value> {
    if code.trim().starts_with("gm1.") {
        if unsafe_argument(code) {
            return Err("UNSAFE_PATH_CHARACTERS".into());
        }
        return Ok(
            json!({"status":"RUN_IN_TERMINAL","command":format!("turnbook folder \"{}\"",code.trim()),"note":"This code joins your personal memory, not a team project."}),
        );
    }
    let mut ledger = team(code)?;
    let config = settings::config();
    if interactive && requested_name.is_none() && s(&config, "user_name").is_empty() {
        let mut required = name_required();
        required["invite_gives"] = json!(ledger.by);
        required["note"]=json!("Ask the user which name teammates should see (the invite suggests the one in invite_gives), then join_team again with `name`.");
        return Ok(required);
    }
    if let Some(name) = requested_name.filter(|name| name.trim() != ledger.by) {
        ledger.by = ledger.sql(
            "SELECT hub_rename(?)",
            &[json!(cut(
                &name.split_whitespace().collect::<Vec<_>>().join(" "),
                40
            ))],
        )?[0][0]
            .clone()
            .unwrap();
    }
    let projects = ledger.names()?;
    let mut codes = config["team_hubs"].as_array().cloned().unwrap_or_default();
    // Same host/port/login replaces an old password, without changing any personal sync settings.
    let identity = |code: &str| -> Run<Value> {
        let raw = URL_SAFE_NO_PAD
            .decode(
                code.trim()
                    .strip_prefix("gmt1.")
                    .ok_or("INVALID_TEAM_CODE")?
                    .trim_end_matches('='),
            )
            .map_err(err)?;
        let v: Value = serde_json::from_slice(&raw).map_err(err)?;
        Ok(json!([v["h"], v["p"], v["u"]]))
    };
    let who = identity(code)?;
    codes.retain(|c| identity(c.as_str().unwrap_or("")).ok().as_ref() != Some(&who));
    codes.push(json!(code.trim()));
    settings::save(&json!({"team_hubs":codes}))?;
    if s(&config, "user_name").is_empty() {
        settings::save(&json!({"user_name":ledger.by}))?;
    }
    Ok(
        json!({"joined_as":ledger.by,"projects":projects,"ledger":ledger.where_,"personal_memory":"unchanged: still only on your own PCs"}),
    )
}

fn command(program: &str, args: &[String]) -> Run<std::process::Output> {
    let mut c = std::process::Command::new(program);
    c.args(args).stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000 | 0x00004000);
    }
    c.output().map_err(err)
}
fn port() -> u16 {
    std::env::var("TURNBOOK_PG_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(54329)
}
fn local_admin(database: &str) -> String {
    format!("postgresql://postgres@127.0.0.1:{}/{database}", port())
}
fn addresses() -> Run<Vec<String>> {
    let result = if cfg!(windows) {
        command("powershell",&["-NoProfile".into(),"-Command".into(),"$up=(Get-NetIPInterface -ConnectionState Connected).InterfaceIndex; @(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $up -contains $_.InterfaceIndex } | Select-Object -ExpandProperty IPAddress) | ConvertTo-Json -Compress".into()])?
    } else if cfg!(target_os = "macos") {
        command("ifconfig", &[])?
    } else {
        command("hostname", &["-I".into()])?
    };
    let text = String::from_utf8_lossy(&result.stdout);
    let mut out = vec![];
    if cfg!(windows) {
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            match value {
                Value::Array(a) => {
                    out.extend(a.iter().filter_map(Value::as_str).map(str::to_string))
                }
                Value::String(s) => out.push(s),
                _ => {}
            }
        }
    } else {
        out.extend(
            text.split_whitespace()
                .filter(|s| s.parse::<std::net::Ipv4Addr>().is_ok())
                .map(str::to_string),
        );
    }
    out.retain(|s| {
        s.parse::<std::net::Ipv4Addr>()
            .map_or(false, |ip| !ip.is_loopback() && !ip.is_link_local())
    });
    out.sort_by_key(|s| {
        let ip = s.parse::<std::net::Ipv4Addr>().unwrap();
        let n = u32::from(ip);
        ((n & 0xffc0_0000) == 0x6440_0000, n)
    });
    out.dedup();
    Ok(out)
}
fn firewall(open: bool) -> Run<String> {
    if !open {
        return Ok("not changed".into());
    }
    if !cfg!(windows) {
        return Ok("not needed".into());
    }
    let check = || {
        command(
            "netsh",
            &[
                "advfirewall".into(),
                "firewall".into(),
                "show".into(),
                "rule".into(),
                "name=Graph-MIND-Postgres".into(),
            ],
        )
        .map(|o| o.status.success())
    };
    if check()? {
        return Ok("open".into());
    }
    command("powershell",&["-NoProfile".into(),"-Command".into(),format!("Start-Process netsh -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList 'advfirewall firewall add rule name=Graph-MIND-Postgres dir=in action=allow protocol=TCP localport={} remoteip=LocalSubnet,100.64.0.0/10'",port())])?;
    Ok(if check()? {
        "open"
    } else {
        "blocked: the administrator prompt was declined"
    }
    .into())
}
pub fn network(open_firewall: bool) -> Run<Value> {
    crate::sharing_pg::local()?;
    let home = crate::writes::home();
    let data = home.join("postgres");
    let passfile = std::fs::read_to_string(home.join("pgpass")).map_err(err)?;
    let password = settings::config()["share_password"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            passfile.lines().find_map(|l| {
                let v = l.splitn(5, ':').collect::<Vec<_>>();
                (v.len() == 5 && v[3] == "graphmind").then(|| v[4].to_string())
            })
        })
        .unwrap_or_else(|| crate::core_wire::random_hex(18));
    settings::save(&json!({"share_password":password}))?;
    let certificate = crate::hub_tls::certificate(&data)?;
    let mut admin = Hub::raw(&local_admin("postgres"))?;
    admin.execute(
        &format!("ALTER ROLE graphmind PASSWORD {}", literal(&password)),
        &[],
    )?;
    let restart = admin.execute("SHOW listen_addresses", &[])?[0][0].as_deref() != Some("*");
    if restart {
        admin.execute("ALTER SYSTEM SET listen_addresses='*'", &[])?;
    }
    admin.execute("ALTER SYSTEM SET ssl=on", &[])?;
    drop(admin);
    network_rules(false)?;
    if restart {
        let bin = std::env::var_os("TURNBOOK_POSTGRES_BIN")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                crate::sharing_pg::library()
                    .parent()
                    .unwrap_or(Path::new(""))
                    .to_path_buf()
            });
        let program = bin.join(if cfg!(windows) {
            "pg_ctl.exe"
        } else {
            "pg_ctl"
        });
        let mut c = std::process::Command::new(program);
        c.args(["-D", &data.to_string_lossy(), "-w", "-m", "fast", "restart"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x08000000 | 0x00004000);
        }
        if !c.status().map_err(err)?.success() {
            return Err("HUB_RESTART_FAILED".into());
        }
    } else {
        Hub::raw(&local_admin("postgres"))?.execute("SELECT pg_reload_conf()", &[])?;
    }
    Ok(
        json!({"password":password,"addresses":addresses()?,"certificate":certificate,"firewall":firewall(open_firewall)?}),
    )
}
fn network_rules(team: bool) -> Run<()> {
    let hba = crate::writes::home().join("postgres/pg_hba.conf");
    let before = std::fs::read_to_string(&hba).map_err(err)?;
    let mut lines = before.lines().map(str::to_string).collect::<Vec<_>>();
    for (target, why) in [
        ("graphmind graphmind", "other PCs, with the password"),
        ("gmhub +gm_team", "teammates, project brains"),
    ] {
        if target.starts_with("gmhub") && !team {
            continue;
        }
        let plain = format!("host {target} all scram-sha-256");
        let tls = format!("hostssl {target} all scram-sha-256");
        for line in &mut lines {
            if line.trim() == plain {
                *line = tls.clone();
            }
        }
        if !lines.contains(&tls) {
            lines.extend([String::new(), format!("# Turnbook: {why}"), tls]);
        }
    }
    if team {
        lines.retain(|l| {
            !matches!(
                l.trim(),
                "host graphmind +gm_team all scram-sha-256"
                    | "hostssl graphmind +gm_team all scram-sha-256"
            )
        });
    }
    let text = lines.join("\n") + "\n";
    if text != before {
        settings::atomic(&hba, settings::text_newlines(&text).as_bytes())?;
    }
    Ok(())
}
pub fn host(open_firewall: bool) -> Run<Value> {
    let opened = network(open_firewall)?;
    settings::save(&json!({"hosts_projects":true}))?;
    prepare_hub(&local_admin("postgres"), &actor())?;
    network_rules(true)?;
    Hub::raw(&local_admin("postgres"))?.execute("SELECT pg_reload_conf()", &[])?;
    let path = crate::writes::home().join("ledger.sqlite");
    let (mut projects, mut checkpoints) = (0, 0);
    if path.exists() {
        let mut solo = Ledger::local(&path, &actor())?;
        let mut hub = Ledger::postgres(
            &local_admin("gmhub").replacen("postgres@", "graphmind@", 1),
            &actor(),
            "your project hub",
            "graphmind",
        )?;
        let known = hub.names()?;
        for r in solo.sql(
            "SELECT name,created_by,created_at,instructions FROM ledger_projects",
            &[],
        )? {
            let name_ = r[0].as_deref().unwrap();
            if known.iter().any(|n| n == name_) {
                continue;
            }
            hub.atomic(|h|{
                h.create(name_,r[1].as_deref().unwrap(),r[2].as_deref())?;
                let instructions=solo.instructions(name_)?;if !instructions.is_empty(){h.sql("UPDATE ledger_projects SET instructions=? WHERE name=?",&[json!(h.store(&json!({"text":instructions}))?),json!(name_)])?;}
                for row in solo.sql("SELECT id,stamp,created_at,status,payload FROM ledger_checkpoints WHERE project=? ORDER BY stamp",&[json!(name_)])?{
                    let payload=h.store(&solo.payload(row[4].as_deref().unwrap())?)?;
                    h.sql("INSERT INTO ledger_checkpoints(id,project,stamp,created_at,status,payload) VALUES(?,?,?,?,?,?)",&[json!(row[0]),json!(name_),json!(row[1]),json!(row[2]),json!(row[3]),json!(payload)])?;checkpoints+=1;
                }Ok(())
            })?;
            projects += 1;
        }
    }
    Ok(
        json!({"hosting":true,"moved":{"projects":projects,"checkpoints":checkpoints},"addresses":opened["addresses"],"firewall":opened["firewall"]}),
    )
}
pub fn add_account(member: &str, reset: bool, open_firewall: bool) -> Run<Value> {
    let member = member.trim();
    if member.is_empty() || member.chars().count() > 60 {
        return Err("MEMBER_NAME: the person's name, as others will see it".into());
    }
    let opened = network(open_firewall)?;
    prepare_hub(&local_admin("postgres"), &actor())?;
    network_rules(true)?;
    Hub::raw(&local_admin("postgres"))?.execute("SELECT pg_reload_conf()", &[])?;
    let login = member_role(member);
    let mut admin = Hub::raw(&local_admin("gmhub"))?;
    let exists = !admin
        .execute(
            "SELECT 1 FROM pg_roles WHERE rolname=$1",
            &[Some(login.clone())],
        )?
        .is_empty();
    if exists && !reset {
        return Ok(
            json!({"member":member,"account":"exists","team_code":null,"note":"They already have an account and their code still works. A project's owner adding them is enough. Lost code: reset it."}),
        );
    }
    let password = crate::core_wire::random_hex(18);
    admin.execute(
        &format!(
            "{} ROLE {} LOGIN PASSWORD {}{}",
            if exists { "ALTER" } else { "CREATE" },
            ident(&login),
            literal(&password),
            if exists { "" } else { " IN ROLE gm_team" }
        ),
        &[],
    )?;
    if !admin
        .execute(
            "SELECT 1 FROM ledger_accounts WHERE member=$1 AND member_role<>$2",
            &[Some(member.into()), Some(login.clone())],
        )?
        .is_empty()
    {
        return Err(format!("NAME_TAKEN: an account on this hub already goes by '{member}'; add something to tell them apart"));
    }
    admin.execute("INSERT INTO ledger_accounts VALUES($1,$2) ON CONFLICT(member_role) DO UPDATE SET member=EXCLUDED.member",&[Some(login.clone()),Some(member.into())])?;
    admin.execute(
        "INSERT INTO hub_audit VALUES($1,$2,'postgres','hub operator',$3,$4)",
        &[
            Some(stamp()),
            Some(now()),
            Some(
                if exists {
                    "reset_account"
                } else {
                    "add_account"
                }
                .into(),
            ),
            Some(format!("account {member}")),
        ],
    )?;
    let code=format!("gmt1.{}",URL_SAFE_NO_PAD.encode(py_json(&json!({"h":opened["addresses"],"p":port(),"u":login,"k":password,"n":member,"c":opened["certificate"]}))));
    Ok(
        json!({"member":member,"account":if exists{"reset"}else{"created"},"team_code":code,"firewall":opened["firewall"],"note":"Give this code to them privately (it works like a password). On their PC they paste it to their AI, which joins the hub. They see no project until its owner adds them, and can create their own. Never the gm1. code: that gives them your personal memory."}),
    )
}
pub fn admin_action(action: &str, a: &Value) -> Run<Value> {
    crate::sharing_pg::local()?;
    prepare_hub(&local_admin("postgres"), &actor())?;
    let mut admin = Hub::raw(&local_admin("gmhub"))?;
    match action {
        "users" => {
            let access =
                admin.execute("SELECT member_role,project,role FROM ledger_access", &[])?;
            let mut out = vec![];
            for r in admin.execute(
                "SELECT member_role,member FROM ledger_accounts ORDER BY member",
                &[],
            )? {
                let mut projects = json!({});
                for row in access.iter().filter(|row| row[0] == r[0]) {
                    projects[row[1].as_deref().unwrap()] = json!(row[2]);
                }
                out.push(json!({"member":r[1],"hosting_person":r[0].as_deref()==Some("graphmind"),"projects":projects}));
            }
            Ok(json!(out))
        }
        "delete-project" => {
            let project = name(s(a, "name"))?;
            if s(a, "confirm") != project {
                return Err("CONFIRM: give the project's exact name again to delete it".into());
            }
            let rows = admin.execute(
                "SELECT schema FROM hub_projects WHERE name=$1",
                &[Some(project.clone())],
            )?;
            let schema = rows
                .first()
                .and_then(|r| r[0].clone())
                .ok_or_else(|| format!("PROJECT_NOT_FOUND: {project}"))?;
            admin.execute("BEGIN", &[])?;
            let result: Run<()> = (|| {
                admin.execute(&format!("DROP SCHEMA {} CASCADE", ident(&schema)), &[])?;
                for suffix in ["_o", "_w", "_r"] {
                    admin.execute(
                        &format!(
                            "DROP ROLE IF EXISTS {}",
                            ident(&format!("{schema}{suffix}"))
                        ),
                        &[],
                    )?;
                }
                admin.execute(
                    "DELETE FROM ledger_access WHERE project=$1",
                    &[Some(project.clone())],
                )?;
                admin.execute(
                    "DELETE FROM hub_projects WHERE name=$1",
                    &[Some(project.clone())],
                )?;
                admin.execute("INSERT INTO hub_audit VALUES($1,$2,'postgres','hub operator','delete_project',$3)",&[Some(stamp()),Some(now()),Some(project.clone())])?;
                Ok(())
            })();
            admin.execute(if result.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
            result?;
            Ok(json!({"deleted":project}))
        }
        "remove-user" => {
            let member = s(a, "name");
            let rows = admin.execute(
                "SELECT member_role FROM ledger_accounts WHERE member=$1",
                &[Some(member.into())],
            )?;
            let login = rows
                .first()
                .and_then(|r| r[0].clone())
                .unwrap_or_else(|| member_role(member));
            if login == "graphmind" {
                return Err("HOST_ACCOUNT: the person hosting this hub cannot be removed".into());
            }
            let sole=admin.execute("SELECT project FROM ledger_access a WHERE member_role=$1 AND role='owner' AND NOT EXISTS(SELECT 1 FROM ledger_access b WHERE b.project=a.project AND b.role='owner' AND b.member_role<>a.member_role) ORDER BY project",&[Some(login.clone())])?;
            let heir = s(a, "transfer_to");
            if !sole.is_empty() && heir.is_empty() {
                return Err(format!("LAST_OWNER: they alone own {}; name who takes them over (transfer_to), or have them make someone owner first",sole.iter().map(|r|r[0].as_deref().unwrap()).collect::<Vec<_>>().join(", ")));
            }
            let mut transfers = json!({});
            if !sole.is_empty() {
                let found = admin.execute(
                    "SELECT member_role FROM ledger_accounts WHERE member=$1",
                    &[Some(heir.into())],
                )?;
                let successor = found
                    .first()
                    .and_then(|r| r[0].clone())
                    .ok_or_else(|| format!("NO_ACCOUNT: {heir} has no account on this hub"))?;
                if successor == login {
                    return Err("SAME_ACCOUNT: hand their projects to someone else".into());
                }
                for r in sole {
                    admin.execute(
                        "SELECT hub_set_member($1,$2,'owner')",
                        &[r[0].clone(), Some(successor.clone())],
                    )?;
                    transfers[r[0].as_deref().unwrap()] = json!(heir);
                }
            }
            admin.execute(
                "DELETE FROM ledger_access WHERE member_role=$1",
                &[Some(login.clone())],
            )?;
            admin.execute(
                "DELETE FROM ledger_accounts WHERE member_role=$1",
                &[Some(login.clone())],
            )?;
            if !admin
                .execute(
                    "SELECT 1 FROM pg_roles WHERE rolname=$1",
                    &[Some(login.clone())],
                )?
                .is_empty()
            {
                admin.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename=$1",
                    &[Some(login.clone())],
                )?;
                admin.execute(&format!("DROP OWNED BY {}", ident(&login)), &[])?;
                Hub::raw(&local_admin("graphmind"))?
                    .execute(&format!("DROP OWNED BY {}", ident(&login)), &[])?;
                admin.execute(&format!("DROP ROLE {}", ident(&login)), &[])?;
            }
            admin.execute(
                "INSERT INTO hub_audit VALUES($1,$2,'postgres','hub operator','remove_account',$3)",
                &[
                    Some(stamp()),
                    Some(now()),
                    Some(format!("account {member}")),
                ],
            )?;
            Ok(
                json!({"member":member,"removed":true,"transferred":transfers,"note":"Their access ended now."}),
            )
        }
        "audit" => Ok(json!(admin
            .execute(
                "SELECT at,actor,action,target FROM hub_audit ORDER BY stamp DESC LIMIT $1",
                &[Some(a["limit"].as_u64().unwrap_or(50).to_string())]
            )?
            .iter()
            .map(|r| json!({"at":r[0],"actor":r[1],"action":r[2],"target":r[3]}))
            .collect::<Vec<_>>())),
        _ => Err("UNKNOWN_HUB_ACTION".into()),
    }
}
