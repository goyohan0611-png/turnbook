//! Native libpq client for the reference hub protocol. Values always use PQexecParams.
//! libpq is the same TLS/SCRAM transport used by psycopg; no Python process is launched.
use crate::{
    sharing_crypto::{self, LineKey, SEALED},
    sharing_native,
};
use libloading::Library;
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    path::{Path, PathBuf},
};
use rusqlite::OptionalExtension;
use serde_json::{json, Value};
use base64::{engine::general_purpose::{URL_SAFE, URL_SAFE_NO_PAD, STANDARD}, Engine};
use sha2::{Digest, Sha256};
type Run<T> = Result<T, String>;
type Conn = *mut c_void;
type Res = *mut c_void;
type Connect = unsafe extern "C" fn(*const *const c_char, *const *const c_char, c_int) -> Conn;
type Finish = unsafe extern "C" fn(Conn);
type Status = unsafe extern "C" fn(Conn) -> c_int;
type Message = unsafe extern "C" fn(Conn) -> *const c_char;
type Exec = unsafe extern "C" fn(
    Conn,
    *const c_char,
    c_int,
    *const u32,
    *const *const c_char,
    *const c_int,
    *const c_int,
    c_int,
) -> Res;
type ResultStatus = unsafe extern "C" fn(Res) -> c_int;
type Size = unsafe extern "C" fn(Res) -> c_int;
type Get = unsafe extern "C" fn(Res, c_int, c_int) -> *const c_char;
type IsNull = unsafe extern "C" fn(Res, c_int, c_int) -> c_int;
type Clear = unsafe extern "C" fn(Res);
type ErrorField = unsafe extern "C" fn(Res,c_int) -> *const c_char;
struct Api {
    _lib: Library,
    connect: Connect,
    finish: Finish,
    status: Status,
    message: Message,
    exec: Exec,
    result_status: ResultStatus,
    rows: Size,
    fields: Size,
    get: Get,
    is_null: IsNull,
    clear: Clear,
    error_field: ErrorField,
}
unsafe fn string(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}
impl Api {
    fn load(path: &Path) -> Run<Self> {
        unsafe {
            #[cfg(windows)]
            let lib: Library = if path.is_absolute() {
                libloading::os::windows::Library::load_with_flags(path, 0x100 | 0x1000)
                    .map_err(|e|e.to_string())?.into()
            } else { Library::new(path).map_err(|e|e.to_string())? };
            #[cfg(not(windows))]
            let lib = Library::new(path).map_err(|e| e.to_string())?;
            macro_rules! symbol {
                ($name:literal,$t:ty) => {
                    *lib.get::<$t>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            Ok(Self {
                connect: symbol!("PQconnectdbParams", Connect),
                finish: symbol!("PQfinish", Finish),
                status: symbol!("PQstatus", Status),
                message: symbol!("PQerrorMessage", Message),
                exec: symbol!("PQexecParams", Exec),
                result_status: symbol!("PQresultStatus", ResultStatus),
                rows: symbol!("PQntuples", Size),
                fields: symbol!("PQnfields", Size),
                get: symbol!("PQgetvalue", Get),
                is_null: symbol!("PQgetisnull", IsNull),
                clear: symbol!("PQclear", Clear),
                error_field: symbol!("PQresultErrorField", ErrorField),
                _lib: lib,
            })
        }
    }
}
pub struct Hub {
    api: Api,
    connection: Conn,
    key: Option<LineKey>,
}
impl Drop for Hub {
    fn drop(&mut self) {
        unsafe { (self.api.finish)(self.connection) }
    }
}
impl Hub {
    pub fn configured(uri: &str) -> Run<Self> {
        Self::connect(uri,&ready_library()?)
    }
    pub fn connect(uri: &str, libpq: &Path) -> Run<Self> {
        Self::open(uri, libpq, true)
    }
    pub fn raw(uri: &str) -> Run<Self> { Self::open(uri, &ready_library()?, false) }
    fn open(uri: &str, libpq: &Path, initialize: bool) -> Run<Self> {
        let api = Api::load(libpq)?;
        let passfile = crate::writes::home().join("pgpass");
        let passfile = passfile.to_string_lossy().into_owned();
        let pairs = [
            ("dbname", uri),
            ("connect_timeout", "5"),
            ("keepalives", "1"),
            ("keepalives_idle", "30"),
            ("keepalives_interval", "10"),
            ("keepalives_count", "3"),
            ("passfile", &passfile),
            (
                "options",
                "-c statement_timeout=120000 -c lock_timeout=30000",
            ),
        ];
        let keys = pairs
            .iter()
            .map(|(k, _)| CString::new(*k).unwrap())
            .collect::<Vec<_>>();
        let values = pairs
            .iter()
            .map(|(_, v)| CString::new(*v).map_err(|e| e.to_string()))
            .collect::<Run<Vec<_>>>()?;
        let key_ptrs = keys
            .iter()
            .map(|s| s.as_ptr())
            .chain([std::ptr::null()])
            .collect::<Vec<_>>();
        let val_ptrs = values
            .iter()
            .map(|s| s.as_ptr())
            .chain([std::ptr::null()])
            .collect::<Vec<_>>();
        let connection = unsafe { (api.connect)(key_ptrs.as_ptr(), val_ptrs.as_ptr(), 1) };
        if connection.is_null() {
            return Err("libpq allocation failed".into());
        }
        let password = uri_password(uri).or_else(|| {
            sharing_native::config()["share_password"]
                .as_str()
                .map(str::to_owned)
        });
        let mut hub = Self {
            api,
            connection,
            key: password
                .filter(|s| !s.is_empty())
                .map(|s| LineKey::from_password(&s)),
        };
        if unsafe { (hub.api.status)(hub.connection) } != 0 {
            // libpq's diagnostic may contain the URI's password: never return the URI itself.
            return Err(unsafe { string((hub.api.message)(hub.connection)) });
        }
        if !initialize { return Ok(hub); }
        hub.execute("BEGIN", &[])?;
        let init: Run<()> = (|| {
            hub.execute("CREATE TABLE IF NOT EXISTS sharing(seq BIGSERIAL PRIMARY KEY,device TEXT NOT NULL,line TEXT NOT NULL)",&[])?;
            hub.execute("CREATE TABLE IF NOT EXISTS sharing_hub(one BOOLEAN PRIMARY KEY DEFAULT true CHECK (one),id TEXT NOT NULL)",&[])?;
            let mut bytes = [0u8; 16];
            getrandom::getrandom(&mut bytes).map_err(|e| e.to_string())?;
            bytes[6] = (bytes[6] & 15) | 64;
            bytes[8] = (bytes[8] & 63) | 128;
            hub.execute(
                "INSERT INTO sharing_hub(id) VALUES($1) ON CONFLICT DO NOTHING",
                &[Some(hex::encode(bytes))],
            )?;
            Ok(())
        })();
        hub.execute(if init.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
        init?;
        Ok(hub)
    }
    pub fn execute(
        &mut self,
        sql: &str,
        parameters: &[Option<String>],
    ) -> Run<Vec<Vec<Option<String>>>> {
        let query = CString::new(sql).map_err(|e| e.to_string())?;
        let values = parameters
            .iter()
            .map(|v| {
                v.as_ref()
                    .map(|s| CString::new(s.as_str()))
                    .transpose()
                    .map_err(|e| e.to_string())
            })
            .collect::<Run<Vec<_>>>()?;
        let pointers = values
            .iter()
            .map(|v| v.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()))
            .collect::<Vec<_>>();
        unsafe {
            let result = (self.api.exec)(
                self.connection,
                query.as_ptr(),
                pointers.len() as c_int,
                std::ptr::null(),
                pointers.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            if result.is_null() {
                return Err(string((self.api.message)(self.connection)));
            }
            let status = (self.api.result_status)(result);
            let answer = if status == 1 || status == 2 {
                let mut rows = vec![];
                for row in 0..(self.api.rows)(result) {
                    let mut values = vec![];
                    for col in 0..(self.api.fields)(result) {
                        values.push(if (self.api.is_null)(result, row, col) != 0 {
                            None
                        } else {
                            Some(string((self.api.get)(result, row, col)))
                        });
                    }
                    rows.push(values);
                }
                Ok(rows)
            } else {
                let state=string((self.api.error_field)(result,67));
                let class=match state.as_str(){"42P01"=>"UndefinedTable","42501"=>"InsufficientPrivilege","23505"=>"UniqueViolation","P0001"=>"RaiseException",_=>"DatabaseError"};
                let message=string((self.api.error_field)(result,77));
                Err(format!("{class}: {message}"))
            };
            (self.api.clear)(result);
            answer
        }
    }
    pub fn append(&mut self, lines: &[String]) -> Run<usize> {
        let sealed = lines
            .iter()
            .map(|s| match &self.key {
                Some(k) => k.seal(s.as_bytes()).map(|s| format!("{SEALED}{s}")),
                None => Ok(s.clone()),
            })
            .collect::<Run<Vec<_>>>()?;
        self.execute("BEGIN", &[])?;
        let result = (|| {
            self.execute("SELECT pg_advisory_xact_lock(4242)", &[])?;
            for line in &sealed {
                self.execute(
                    "INSERT INTO sharing(device,line) VALUES($1,$2)",
                    &[Some(sharing_native::device_name()), Some(line.clone())],
                )?;
            }
            Ok(lines.len())
        })();
        self.execute(if result.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
        result
    }
    pub fn read(&mut self, after: i64, limit: i64) -> Run<(String, Vec<(i64, String)>, bool)> {
        let hub = self.execute("SELECT id FROM sharing_hub", &[])?[0][0]
            .clone()
            .ok_or("hub id missing")?;
        let rows = self.execute(
            "SELECT seq,line FROM sharing WHERE seq>$1 ORDER BY seq LIMIT $2",
            &[Some(after.to_string()), Some(limit.to_string())],
        )?;
        let more = rows.len() as i64 == limit;
        // Raw rows are returned so the durable cursor consumes even a line it cannot open.
        let rows = rows
            .into_iter()
            .map(|r| {
                Ok((
                    r[0].as_ref()
                        .ok_or("missing seq")?
                        .parse::<i64>()
                        .map_err(|e| e.to_string())?,
                    r[1].clone().ok_or("missing line")?,
                ))
            })
            .collect::<Run<Vec<_>>>()?;
        Ok((format!("postgres:{hub}"), rows, more))
    }
    pub fn opened(&self, line: &str) -> Option<String> {
        sharing_crypto::opened(self.key.as_ref(), line, true)
    }
    pub fn seal_existing(&mut self) -> Run<usize> {
        if self.key.is_none() {
            return Ok(0);
        }
        self.execute("BEGIN", &[])?;
        let result = (|| {
            let rows = self.execute(
                "SELECT seq,line FROM sharing WHERE line NOT LIKE $1",
                &[Some(format!("{SEALED}%"))],
            )?;
            for row in &rows {
                let line = self
                    .key
                    .as_ref()
                    .unwrap()
                    .seal(row[1].as_ref().ok_or("missing line")?.as_bytes())?;
                self.execute(
                    "UPDATE sharing SET line=$1 WHERE seq=$2",
                    &[Some(format!("{SEALED}{line}")), row[0].clone()],
                )?;
            }
            Ok(rows.len())
        })();
        self.execute(if result.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
        result
    }
    pub fn scrub(&mut self, ids: &serde_json::Value) -> Run<usize> {
        let keys = sharing_native::id_keys(ids);
        if keys.is_empty() {
            return Ok(0);
        }
        self.execute("BEGIN", &[])?;
        let result = (|| {
            let rows = self.execute("SELECT seq,line FROM sharing", &[])?;
            let mut count = 0;
            for row in rows {
                let line = row[1].as_ref().ok_or("missing line")?;
                let opened = self.opened(line);
                let text = opened.as_deref().filter(|s| !s.is_empty()).unwrap_or(line);
                if keys.iter().any(|k| text.contains(k)) && !text.contains("\"kind\": \"forget\"") {
                    self.execute("DELETE FROM sharing WHERE seq=$1", &[row[0].clone()])?;
                    count += 1;
                }
            }
            Ok(count)
        })();
        self.execute(if result.is_ok() { "COMMIT" } else { "ROLLBACK" }, &[])?;
        result
    }

    pub fn sync(&mut self, path: &Path) -> Run<Value> {
        sharing_native::retry_deletions(path, None, true)?;
        let (mut imported, mut conflicts) = (0, 0);
        loop {
            let cursor = sharing_native::cursor_db(path)?;
            let source = format!("postgres:{}", self.execute("SELECT id FROM sharing_hub", &[])?[0][0]
                .as_deref().ok_or("hub id missing")?);
            let offset = cursor.query_row("SELECT offset FROM brain_log_cursor WHERE source=?1", [&source], |r|r.get::<_,i64>(0))
                .optional().map_err(|e|e.to_string())?
                .or(cursor.query_row("SELECT offset FROM brain_log_cursor WHERE source='postgres'", [], |r|r.get::<_,i64>(0)).optional().map_err(|e|e.to_string())?)
                .unwrap_or(0);
            let (source, rows, more) = self.read(offset, 2000)?;
            let cursors = rows.last().map(|(seq,_)|vec![(source,*seq as u64,None)]).unwrap_or_default();
            let fresh = rows.iter().filter_map(|(_,line)|self.opened(line)).collect();
            let (result, more) = sharing_native::import_batch(path, fresh, cursors, more, |ids|self.scrub(ids))?;
            imported += result["imported"].as_u64().unwrap();
            conflicts += result["conflicts"].as_u64().unwrap();
            if !more { return Ok(json!({"imported":imported,"conflicts":conflicts,"waiting":result["waiting"]})); }
        }
    }
}

pub fn library() -> PathBuf {
    if let Some(path) = std::env::var_os("TURNBOOK_LIBPQ") { return path.into(); }
    let name = if cfg!(windows) { "libpq.dll" } else if cfg!(target_os="macos") { "libpq.dylib" } else { "libpq.so.5" };
    for runtime in runtime_roots() {
        for suffix in ["postgresql-16.14.0/bin", "postgresql-16.14.0/lib", "postgresql-16.14.0-portable/lib"] {
            let path = runtime.join(suffix).join(name);
            if path.is_file() { return std::fs::canonicalize(&path).unwrap_or(path); }
        }
    }
    PathBuf::from(name)
}
fn ready_library()->Run<PathBuf>{
    let found=library();if Api::load(&found).is_ok(){return Ok(found)}
    let bin=crate::runtime::postgres_bin()?;
    let path=if cfg!(windows){bin.join("libpq.dll")}else{bin.parent().unwrap().join("lib").join(if cfg!(target_os="macos"){"libpq.dylib"}else{"libpq.so.5"})};
    Ok(std::fs::canonicalize(&path).unwrap_or(path))
}

pub(crate) fn runtime_roots() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("TURNBOOK_RUNTIME").filter(|v|!v.is_empty()) {return vec![p.into()];}
    let home = PathBuf::from(std::env::var_os("USERPROFILE").or_else(||std::env::var_os("HOME")).unwrap_or_default());
    if cfg!(windows) {vec![PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default()).join("graph-mind/Cache")]}
    else if cfg!(target_os="macos") {vec![home.join("Library/Caches/graph-mind")]}
    else {vec![std::env::var_os("XDG_CACHE_HOME").filter(|v|!v.is_empty()).map(PathBuf::from).unwrap_or_else(||home.join(".cache")).join("graph-mind")]}
}

pub fn local() -> Run<String> {
    let home = crate::writes::home();
    let data = home.join("postgres");
    std::fs::create_dir_all(&home).map_err(|e|e.to_string())?;
    let _lock = sharing_native::lock(&home.join("postgres.lock"))?;
    let port = std::env::var("TURNBOOK_PG_PORT").ok().and_then(|v|v.parse::<u16>().ok()).unwrap_or(54329);
    let exe = |name: &str|if cfg!(windows) {format!("{name}.exe")} else {name.into()};
    let bin = std::env::var_os("TURNBOOK_POSTGRES_BIN").map(PathBuf::from).or_else(|| {
        runtime_roots().into_iter().flat_map(|r|[r.join("postgresql-16.14.0/bin"),r.join("postgresql-16.14.0-portable/bin")])
            .find(|b|b.join(exe("postgres")).is_file())
    }).map(Ok).unwrap_or_else(crate::runtime::postgres_bin)?;
    let run = |name: &str, args: &[String]| -> Run<bool> {
        use std::process::{Command, Stdio};
        let mut c = Command::new(bin.join(exe(name)));
        c.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(windows)] { use std::os::windows::process::CommandExt; c.creation_flags(0x08000000 | 0x00004000); }
        c.status().map(|s|s.success()).map_err(|e|e.to_string())
    };
    let data_text = data.to_string_lossy().into_owned();
    if !data.join("PG_VERSION").exists() && !run("initdb", &["-D".into(),data_text.clone(),"-U".into(),"postgres".into(),"-A".into(),"trust".into(),"--no-locale".into(),"-E".into(),"UTF8".into()])? {return Err("POSTGRES_INIT_FAILED".into());}
    if !run("pg_ctl", &["-D".into(),data_text.clone(),"status".into()])? && !run("pg_ctl", &["-D".into(),data_text,"-l".into(),home.join("postgres.log").to_string_lossy().into_owned(),"-o".into(),format!("-p {port} -c log_checkpoints=off"),"-w".into(),"start".into()])? {return Err("POSTGRES_START_FAILED".into());}
    let mut admin = Hub::raw(&format!("postgresql://postgres@127.0.0.1:{port}/postgres"))?;
    if admin.execute("SELECT 1 FROM pg_roles WHERE rolname='graphmind'",&[])?.is_empty() {admin.execute("CREATE ROLE graphmind LOGIN",&[])?;}
    if admin.execute("SELECT 1 FROM pg_database WHERE datname='graphmind'",&[])?.is_empty() {admin.execute("CREATE DATABASE graphmind OWNER graphmind",&[])?;}
    let hba = data.join("pg_hba.conf");
    let text = std::fs::read_to_string(&hba).map_err(|e|e.to_string())?;
    let trust = regex::Regex::new(r"\btrust\s*$").unwrap();
    if text.lines().any(|l|!l.trim_start().starts_with('#') && trust.is_match(l)) {
        let existing = std::fs::read_to_string(home.join("pgpass")).unwrap_or_default();
        let mut lines = String::new();
        for role in ["postgres","graphmind"] {
            let password = existing.lines().filter_map(|l|{let p=l.splitn(5,':').collect::<Vec<_>>(); (p.len()==5 && p[3]==role).then(||p[4].to_string())}).next()
                .or_else(||if role=="graphmind" {sharing_native::config()["share_password"].as_str().map(str::to_string)} else {None})
                .unwrap_or_else(||crate::core_wire::random_hex(18));
            lines.push_str(&format!("127.0.0.1:{port}:*:{role}:{}\n",password.replace('\\',"\\\\").replace(':',"\\:")));
            admin.execute(&format!("ALTER ROLE {role} PASSWORD '{}'",password.replace('\'',"''")),&[])?;
        }
        sharing_native::atomic(&home.join("pgpass"),sharing_native::text_newlines(&lines).as_bytes())?;
        let text = text.lines().map(|l|if l.trim_start().starts_with('#'){l.to_string()}else{trust.replace(l,"scram-sha-256").into_owned()}).collect::<Vec<_>>().join("\n")+"\n";
        sharing_native::atomic(&hba,sharing_native::text_newlines(&text).as_bytes())?;
        admin.execute("SELECT pg_reload_conf()",&[])?;
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Ok(format!("postgresql://graphmind@127.0.0.1:{port}/graphmind"))
}

pub fn quote(value: &str) -> String {
    value.bytes().map(|b|if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
        (b as char).to_string()
    } else {format!("%{b:02X}")}).collect()
}
pub fn validate_code(code: &str) -> Run<()> {
    let body=code.trim().strip_prefix("gm1.").ok_or("INVALID_CONNECTION_CODE")?;
    let raw=URL_SAFE.decode(body).or_else(|_|URL_SAFE_NO_PAD.decode(body)).map_err(|_|"INVALID_CONNECTION_CODE")?;
    let value:Value=serde_json::from_slice(&raw).map_err(|_|"INVALID_CONNECTION_CODE")?;
    let hosts=value["h"].as_array().ok_or("INVALID_CONNECTION_CODE")?;
    value["p"].as_u64().or_else(||value["p"].as_str()?.parse().ok()).filter(|p|*p>0&&*p<65536).ok_or("INVALID_CONNECTION_CODE")?;
    value["k"].as_str().ok_or("INVALID_CONNECTION_CODE")?;
    if !value["c"].is_null()&&!value["c"].is_string(){return Err("INVALID_CONNECTION_CODE".into())}
    for host in hosts{let h=host.as_str().ok_or("INVALID_CONNECTION_CODE")?;if h.is_empty()||h.len()>253||!h.bytes().all(|c|c.is_ascii_alphanumeric()||b".-".contains(&c)){return Err("INVALID_CONNECTION_CODE".into())}}
    Ok(())
}
pub fn joined(code: &str) -> Run<String> {
    let body = code.trim().strip_prefix("gm1.").ok_or("INVALID_CONNECTION_CODE")?;
    let raw = URL_SAFE.decode(body).or_else(|_|URL_SAFE_NO_PAD.decode(body)).map_err(|_|"INVALID_CONNECTION_CODE")?;
    let value: Value = serde_json::from_slice(&raw).map_err(|_|"INVALID_CONNECTION_CODE")?;
    let hosts = value["h"].as_array().ok_or("INVALID_CONNECTION_CODE")?;
    let port = value["p"].as_u64().or_else(||value["p"].as_str()?.parse().ok()).filter(|p|*p>0 && *p<65536).ok_or("INVALID_CONNECTION_CODE")?;
    let key = value["k"].as_str().ok_or("INVALID_CONNECTION_CODE")?;
    for candidate in hosts {
        let candidate = candidate.as_str().ok_or("INVALID_CONNECTION_CODE")?;
        if candidate.is_empty() || candidate.len()>253 || !candidate.bytes().all(|c| c.is_ascii_alphanumeric() || b".-".contains(&c)) {return Err("INVALID_CONNECTION_CODE".into());}
    }
    let mut host = hosts.first().and_then(Value::as_str).unwrap_or("127.0.0.1").to_string();
    for candidate in hosts {
        use std::net::ToSocketAddrs;
        let candidate = candidate.as_str().ok_or("INVALID_CONNECTION_CODE")?;
        if candidate.is_empty() || candidate.len()>253 || !candidate.bytes().all(|c| c.is_ascii_alphanumeric() || b".-".contains(&c)) {return Err("INVALID_CONNECTION_CODE".into());}
        let reachable = (candidate, port as u16).to_socket_addrs().ok().into_iter().flatten()
            .any(|addr|std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(1500)).is_ok());
        if reachable { host = candidate.into(); break; }
    }
    let mut tls = String::new();
    if let Some(cert) = value["c"].as_str() {
        if !cert.is_empty() {
            let der = URL_SAFE.decode(cert).or_else(|_|URL_SAFE_NO_PAD.decode(cert)).map_err(|_|"INVALID_CONNECTION_CODE")?;
            let path = crate::writes::home().join("hubs").join(format!("{}.crt", &hex::encode(Sha256::digest(&der))[..16]));
            if !path.exists() {
                std::fs::create_dir_all(path.parent().unwrap()).map_err(|e|e.to_string())?;
                let b64 = STANDARD.encode(der);
                let wrapped = b64.as_bytes().chunks(64).map(|b|std::str::from_utf8(b).unwrap()).collect::<Vec<_>>().join("\n");
                sharing_native::atomic(&path, sharing_native::text_newlines(&format!("-----BEGIN CERTIFICATE-----\n{wrapped}\n-----END CERTIFICATE-----\n")).as_bytes())?;
            }
            tls = format!("?sslmode=verify-ca&sslrootcert={}",quote(&path.to_string_lossy()));
        }
    } else if !value["c"].is_null() { return Err("INVALID_CONNECTION_CODE".into()); }
    Ok(format!("postgresql://graphmind:{}@{host}:{port}/graphmind{tls}",quote(key)))
}
fn uri_password(uri: &str) -> Option<String> {
    let rest = uri.split_once("://")?.1;
    let auth = rest.rsplit_once('@')?.0;
    let password = auth.split_once(':')?.1;
    if password.is_empty() {
        return None;
    }
    let mut decoded = vec![];
    let mut b = password.as_bytes().iter();
    while let Some(c) = b.next() {
        if *c == b'%' {
            let h = *b.next()?;
            let l = *b.next()?;
            decoded.push(u8::from_str_radix(std::str::from_utf8(&[h, l]).ok()?, 16).ok()?);
        } else {
            decoded.push(*c);
        }
    }
    String::from_utf8(decoded).ok()
}
