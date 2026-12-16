//! Native app configuration writer. Every path is resolved under the selected user's profile.
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
type Run<T> = Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub struct Installer {
    pub home: PathBuf,
    pub bin: PathBuf,
    pub python: Option<String>,
}
const NAMES: [&str; 2] = ["turnbook", "graph-mind-memory"];
fn read(path: &Path) -> Run<Value> {
    if !path.exists() {
        Ok(json!({}))
    } else {
        serde_json::from_slice(&std::fs::read(path).map_err(err)?).map_err(err)
    }
}
fn write(path: &Path, value: &Value) -> Run<()> {
    std::fs::create_dir_all(path.parent().unwrap()).map_err(err)?;
    crate::sharing_native::atomic(
        path,
        crate::sharing_native::text_newlines(&serde_json::to_string_pretty(value).map_err(err)?)
            .as_bytes(),
    )
}
fn ours(value: &Value) -> bool {
    let text = value.to_string();
    if ["turnbook.hook", "graph_mind.hook", "turnbook-hook"]
        .iter()
        .any(|s| text.contains(s))
    {
        return true;
    }
    if cfg!(windows) && text.contains('~') {
        match value {
            Value::String(command) => {
                let first = command
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(['\'', '"']);
                let path = Path::new(first);
                if path.is_absolute() {
                    return std::fs::canonicalize(path)
                        .ok()
                        .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
                        .map_or(false, |s| s.eq_ignore_ascii_case("turnbook-hook.exe"));
                }
            }
            Value::Array(a) => return a.iter().any(ours),
            Value::Object(o) => return o.values().any(ours),
            _ => (),
        }
    }
    false
}
fn env_path(name: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(name)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or(default)
}
fn empty_object(value: &mut Value) -> Run<&mut Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| "Expected an object".into())
}
pub(crate) fn which(name: &str) -> Option<PathBuf> {
    let extensions = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or(".COM;.EXE;.BAT;.CMD".into())
            .split(';')
            .map(str::to_string)
            .collect::<Vec<_>>()
    } else {
        vec![String::new()]
    };
    for folder in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        for ext in &extensions {
            let p = folder.join(format!("{name}{ext}"));
            if p.is_file() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if std::fs::metadata(&p).ok()?.permissions().mode() & 0o111 == 0 {
                        continue;
                    }
                }
                return Some(p);
            }
        }
    }
    None
}
impl Installer {
    fn program(&self, name: &str) -> String {
        self.bin
            .join(if cfg!(windows) {
                format!("{name}.exe")
            } else {
                name.into()
            })
            .to_string_lossy()
            .into_owned()
    }
    fn environment(&self, captured: bool) -> Value {
        let mut env = json!({"PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8","PYTHONSAFEPATH":"1"});
        if captured {
            env["TURNBOOK_CAPTURED"] = json!("1");
        }
        if let Some(p) = &self.python {
            env["TURNBOOK_PYTHON"] = json!(p);
        }
        if let Some(home)=std::env::var_os("TURNBOOK_HOME").filter(|s|!s.is_empty()){
            env["TURNBOOK_HOME"]=json!(home.to_string_lossy());
        }
        env
    }
    fn entry(&self, path: &Path, key: &str, captured: bool, extra: Value, remove: bool) -> Run<()> {
        if remove && !path.exists() {
            return Ok(());
        }
        let mut settings = read(path)?;
        if settings.get(key).is_none() {
            if remove {
                return Ok(());
            }
            settings[key] = json!({});
        }
        let servers = empty_object(&mut settings[key])?;
        if remove {
            let mut changed = false;
            for name in NAMES {
                changed |= servers.remove(name).is_some();
            }
            if changed {
                if let Some(list) = settings.get_mut("instructions").and_then(Value::as_array_mut) {
                    list.retain(|v| {
                        !v.as_str().unwrap_or("").ends_with("turnbook.md")
                            && !v.as_str().unwrap_or("").ends_with("graph-mind.md")
                    });
                }
                write(path, &settings)?;
            }
            return Ok(());
        }
        let mut environment = servers
            .get("turnbook")
            .and_then(|v| v["env"].as_object())
            .cloned()
            .unwrap_or_default();
        for (k, v) in self.environment(captured).as_object().unwrap() {
            environment.insert(k.clone(), v.clone());
        }
        if !captured {
            environment.remove("TURNBOOK_CAPTURED");
        }
        for old in &NAMES[1..] {
            if let Some(old) = servers.remove(*old) {
                let mut base = old["env"].as_object().cloned().unwrap_or_default();
                base.extend(environment);
                environment = base;
            }
        }
        let mut entry = extra;
        entry["command"] = json!(self.program("turnbook-mcp"));
        entry["args"] = json!([]);
        entry["env"] = json!(environment);
        servers.insert("turnbook".into(), entry);
        write(path, &settings)
    }
    fn ps_hook(&self, agent: &str, event: &str) -> String {
        let program = self.program("turnbook-hook");
        if cfg!(windows) {
            format!("& '{}' {agent} {event}", program.replace('\'', "''"))
        } else {
            format!("{} {agent} {event}", shell_quote(&program))
        }
    }
    fn plain_hook(&self, agent: &str, event: &str) -> String {
        let mut program = self.program("turnbook-hook");
        #[cfg(windows)]
        {
            if program.contains(' ') {
                use std::os::windows::ffi::OsStrExt;
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetShortPathNameW(a: *const u16, b: *mut u16, n: u32) -> u32;
                }
                let long = PathBuf::from(&program);
                let wide = long
                    .parent()
                    .unwrap()
                    .as_os_str()
                    .encode_wide()
                    .chain([0])
                    .collect::<Vec<_>>();
                let mut out = vec![0u16; 32768];
                let n =
                    unsafe { GetShortPathNameW(wide.as_ptr(), out.as_mut_ptr(), out.len() as u32) };
                if n > 0 && (n as usize) < out.len() {
                    program = PathBuf::from(String::from_utf16_lossy(&out[..n as usize]))
                        .join(long.file_name().unwrap())
                        .to_string_lossy()
                        .into_owned();
                }
            }
        }
        if cfg!(windows) {
            format!("{} {agent} {event}", program.replace('\\', "/"))
        } else {
            format!("{} {agent} {event}", shell_quote(&program))
        }
    }
    fn hooks(&self) -> Vec<(String, PathBuf, PathBuf, Value)> {
        let mut gemini = json!({});
        for (event, matcher) in [
            ("BeforeAgent", "*"),
            ("AfterAgent", "*"),
            ("AfterTool", "brain_forget"),
        ] {
            gemini[event] = json!({"matcher":matcher,"hooks":[{"type":"command","name":"turnbook","timeout":20000,"env":self.environment(false),"command":self.ps_hook("gemini-cli",event)}]});
            gemini[event]["hooks"][0]["env"]
                .as_object_mut()
                .unwrap()
                .remove("TURNBOOK_PYTHON");
        }
        let prompt = |agent: &str| {
            let mut out = json!({});
            for event in ["UserPromptSubmit", "SessionStart"] {
                out[event] = json!({"hooks":[{"type":"command","timeout":20,"command":self.plain_hook(agent,event)}]});
            }
            out
        };
        let copilot = env_path("COPILOT_HOME", self.home.join(".copilot"));
        let shell = if cfg!(windows) { "powershell" } else { "bash" };
        let mut hook = json!({"type":"command","timeoutSec":20,"env":self.environment(false)});
        hook["env"]
            .as_object_mut()
            .unwrap()
            .remove("TURNBOOK_PYTHON");
        hook[shell] = json!(self.ps_hook("copilot-cli", "userPromptTransformed"));
        vec![
            (
                "Gemini CLI".into(),
                self.home.join(".gemini"),
                self.home.join(".gemini/settings.json"),
                gemini,
            ),
            (
                "Claude Code".into(),
                self.home.join(".claude"),
                self.home.join(".claude/settings.json"),
                prompt("claude-code"),
            ),
            (
                "Codex".into(),
                self.home.join(".codex"),
                self.home.join(".codex/hooks.json"),
                prompt("codex"),
            ),
            (
                "Copilot CLI".into(),
                copilot.clone(),
                copilot.join("hooks/turnbook.json"),
                json!({"userPromptTransformed":hook}),
            ),
        ]
    }
    fn write_hooks(&self, path: &Path, entries: &Value, remove: bool) -> Run<()> {
        let mut settings = read(path)?;
        if path
            .parent()
            .and_then(Path::file_name)
            .map_or(false, |s| s == "hooks")
            && settings.get("version").is_none()
        {
            settings["version"] = json!(1);
        }
        if settings.get("hooks").is_none() {
            settings["hooks"] = json!({});
        }
        let hooks = empty_object(&mut settings["hooks"])?;
        let keys = hooks.keys().cloned().collect::<Vec<_>>();
        for key in keys {
            if let Some(list) = hooks[&key].as_array_mut() {
                list.retain(|e| !ours(e));
                if list.is_empty() {
                    hooks.remove(&key);
                }
            }
        }
        if !remove {
            for (event, entry) in entries.as_object().unwrap() {
                hooks
                    .entry(event.clone())
                    .or_insert(json!([]))
                    .as_array_mut()
                    .ok_or("Hook event is not an array")?
                    .push(entry.clone());
            }
        }
        write(path, &settings)
    }
    fn vscode(&self) -> PathBuf {
        if cfg!(windows) {
            env_path("APPDATA", self.home.join("AppData/Roaming")).join("Code/User")
        } else if cfg!(target_os = "macos") {
            self.home.join("Library/Application Support/Code/User")
        } else {
            env_path("XDG_CONFIG_HOME", self.home.join(".config")).join("Code/User")
        }
    }
    fn other_apps(&self) -> Vec<(&'static str, PathBuf, PathBuf, &'static str, Value, bool)> {
        let vs = self.vscode();
        vec![
            (
                "Cursor",
                self.home.join(".cursor"),
                self.home.join(".cursor/mcp.json"),
                "mcpServers",
                json!({}),
                false,
            ),
            (
                "Windsurf",
                self.home.join(".codeium/windsurf"),
                self.home.join(".codeium/windsurf/mcp_config.json"),
                "mcpServers",
                json!({}),
                false,
            ),
            (
                "Gemini CLI",
                self.home.join(".gemini"),
                self.home.join(".gemini/settings.json"),
                "mcpServers",
                json!({}),
                true,
            ),
            (
                "Copilot CLI",
                self.home.join(".copilot"),
                self.home.join(".copilot/mcp-config.json"),
                "mcpServers",
                json!({"type":"local","tools":["*"]}),
                true,
            ),
            (
                "LM Studio",
                self.home.join(".lmstudio"),
                self.home.join(".lmstudio/mcp.json"),
                "mcpServers",
                json!({}),
                false,
            ),
            (
                "VS Code",
                vs.clone(),
                vs.join("mcp.json"),
                "servers",
                json!({"type":"stdio"}),
                false,
            ),
            (
                "Cline",
                vs.join("globalStorage/saoudrizwan.claude-dev"),
                vs.join("globalStorage/saoudrizwan.claude-dev/settings/cline_mcp_settings.json"),
                "mcpServers",
                json!({}),
                false,
            ),
        ]
    }
    fn desktops(&self) -> Vec<PathBuf> {
        let mut roots = vec![
            env_path("APPDATA", self.home.join("AppData/Roaming")).join("Claude"),
            self.home.join("Library/Application Support/Claude"),
        ];
        if let Ok(entries) = std::fs::read_dir(self.home.join("AppData/Local/Packages")) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with("Claude_") {
                    roots.push(entry.path().join("LocalCache/Roaming/Claude"));
                }
            }
        }
        roots
    }
    fn opencode_dir(&self) -> PathBuf {
        env_path("XDG_CONFIG_HOME", self.home.join(".config")).join("opencode")
    }
    fn opencode(&self, remove: bool) -> Run<()> {
        let folder = self.opencode_dir();
        if !folder.is_dir() {
            if remove || which("opencode").is_none() {
                return Ok(());
            }
            std::fs::create_dir_all(&folder).map_err(err)?;
        }
        if remove {
            for name in ["opencode.jsonc", "opencode.json"] {
                let _ = self.entry(&folder.join(name), "mcp", false, json!({}), true);
            }
            for name in [
                "turnbook.md",
                "graph-mind.md",
                "plugins/turnbook.js",
                "plugins/graph-mind.js",
            ] {
                let _ = std::fs::remove_file(folder.join(name));
            }
            return Ok(());
        }
        let config = if folder.join("opencode.jsonc").exists() {
            folder.join("opencode.jsonc")
        } else {
            folder.join("opencode.json")
        };
        let mut settings = read(&config)?;
        for name in ["graph-mind.md", "plugins/graph-mind.js"] {
            let _ = std::fs::remove_file(folder.join(name));
        }
        let guide = folder.join("turnbook.md");
        let base = include_str!("../assets/opencode-guide.md").replace("\r\n", "\n");
        let commands: Value =
            serde_json::from_str(include_str!("../assets/agent-commands.json")).unwrap();
        let found = commands
            .as_object()
            .unwrap()
            .iter()
            .filter(|(name, _)| which(name).is_some())
            .map(|(_, v)| v.as_str().unwrap())
            .collect::<Vec<_>>();
        let note = if found.is_empty() {
            String::new()
        } else {
            include_str!("../assets/other-agents.txt")
                .replace("\r\n", "\n")
                .replace("__COMMANDS__", &found.join("; "))
        };
        let guide_text = format!("{}{}\n", base.strip_suffix('\n').unwrap_or(&base), note);
        std::fs::write(&guide, crate::sharing_native::text_newlines(&guide_text)).map_err(err)?;
        let plugin = include_str!("../../../src/turnbook/opencode_plugin.js")
            .replace("\r\n", "\n")
            .replace(
                "__PYTHON__",
                &crate::sharing_crypto::ascii_json(&json!(self.python.as_deref().unwrap_or(""))),
            )
            .replace(
                "__TRANSCRIPTS__",
                &crate::sharing_crypto::ascii_json(&json!(crate::writes::home()
                    .join("opencode")
                    .to_string_lossy())),
            )
            .replace(
                "__HOOK__",
                &crate::sharing_crypto::ascii_json(&json!(self.program("turnbook-hook"))),
            );
        std::fs::create_dir_all(folder.join("plugins")).map_err(err)?;
        std::fs::write(
            folder.join("plugins/turnbook.js"),
            crate::sharing_native::text_newlines(&plugin),
        )
        .map_err(err)?;
        if settings.get("$schema").is_none() {
            settings["$schema"] = json!("https://opencode.ai/config.json");
        }
        if settings.get("mcp").is_none() {
            settings["mcp"] = json!({});
        }
        let servers = empty_object(&mut settings["mcp"])?;
        for name in &NAMES[1..] {
            servers.remove(*name);
        }
        let mut environment = servers
            .get("turnbook")
            .and_then(|v| v["environment"].as_object())
            .cloned()
            .unwrap_or_default();
        environment.extend(self.environment(true).as_object().unwrap().clone());
        servers.insert("turnbook".into(),json!({"type":"local","command":[self.program("turnbook-mcp")],"enabled":true,"timeout":30000,"environment":environment}));
        if settings.get("instructions").is_none() {
            settings["instructions"] = json!([]);
        }
        let listed = settings["instructions"]
            .as_array_mut()
            .ok_or("instructions must be an array")?;
        listed.retain(|v| !v.as_str().unwrap_or("").ends_with("graph-mind.md"));
        let guide = json!(guide.to_string_lossy());
        if !listed.contains(&guide) {
            listed.push(guide);
        }
        write(&config, &settings)
    }
    pub fn run(&self, remove: bool) -> Value {
        let mut done = vec![];
        let mut skipped = vec![];
        for (name, folder, path, hooks) in self.hooks() {
            if folder.is_dir() && (!remove || path.exists()) {
                match self.write_hooks(&path, &hooks, remove) {
                    Ok(()) => done.push(name),
                    Err(e) => skipped.push(json!({"file":path.to_string_lossy(),"error":e})),
                }
            }
        }
        let mut entries = vec![(
            "Claude Code",
            self.home.clone(),
            self.home.join(".claude.json"),
            "mcpServers",
            json!({"type":"stdio"}),
            true,
        )];
        for root in self.desktops() {
            entries.push((
                "Claude Desktop",
                root.clone(),
                root.join("claude_desktop_config.json"),
                "mcpServers",
                json!({}),
                false,
            ));
        }
        entries.extend(self.other_apps());
        for (name, folder, path, key, extra, mut captured) in entries {
            if (name == "Claude Code" && !path.exists() && (remove || which("claude").is_none()))
                || (!remove && !folder.is_dir())
            {
                continue;
            }
            if name == "Gemini CLI" {
                captured = read(&self.home.join(".gemini/settings.json"))
                    .ok()
                    .map_or(false, |v| ours(&v["hooks"]));
            }
            match self.entry(&path, key, captured, extra, remove) {
                Ok(()) => done.push(name.into()),
                Err(e) => skipped.push(json!({"file":path.to_string_lossy(),"error":e})),
            }
        }
        let config = self.home.join(".codex/config.toml");
        if config.parent().unwrap().is_dir() && (!remove || config.exists()) {
            let result = (|| {
                let text = if config.exists() {
                    std::fs::read_to_string(&config).map_err(err)?
                } else {
                    String::new()
                };
                let mut text = without_codex(&text);
                if !remove {
                    let env = self.environment(true);
                    let environment = env
                        .as_object()
                        .unwrap()
                        .iter()
                        .map(|(k, v)| format!("{k} = {}", serde_json::to_string(v).unwrap()))
                        .collect::<Vec<_>>()
                        .join("\n");
                    text.push_str(&format!("\n[mcp_servers.turnbook]\nstartup_timeout_sec = 60\ncommand = {}\nargs = []\n\n[mcp_servers.turnbook.env]\n{environment}\n",json!(self.program("turnbook-mcp"))));
                }
                std::fs::write(&config, crate::sharing_native::text_newlines(&text)).map_err(err)
            })();
            match result {
                Ok(()) => done.push("Codex".into()),
                Err(e) => skipped.push(json!({"file":config.to_string_lossy(),"error":e})),
            }
        }
        if let Err(e) = self.opencode(remove) {
            skipped.push(json!({"file":self.opencode_dir().to_string_lossy(),"error":e}));
        }
        if remove {
            let p =
                env_path("COPILOT_HOME", self.home.join(".copilot")).join("hooks/turnbook.json");
            if read(&p).ok().map_or(false, |v| {
                v["hooks"].as_object().map_or(true, |o| o.is_empty())
            }) {
                let _ = std::fs::remove_file(p);
            }
        }
        json!({"apps":done,"skipped":skipped,"removed":remove})
    }
}
fn shell_quote(value: &str) -> String {
    if value
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c))
    {
        value.into()
    } else {
        format!("'{}'", value.replace('\'', "'\"'\"'"))
    }
}
fn table_key(line: &str) -> Option<Vec<String>> {
    let mut rest = line.trim().strip_prefix('[')?;
    if rest.starts_with('[') {
        return None;
    }
    let mut out = vec![];
    loop {
        rest = rest.trim_start();
        let (part, tail) = if rest.starts_with('"') {
            let mut end = None;
            let mut escape = false;
            for (i, c) in rest.char_indices().skip(1) {
                if c == '"' && !escape {
                    end = Some(i);
                    break;
                }
                if c == '\\' {
                    escape = !escape
                } else {
                    escape = false
                }
            }
            let end = end?;
            let raw = &rest[..=end];
            let re = regex::Regex::new(r"\\U([0-9A-Fa-f]{8})").unwrap();
            let raw = re.replace_all(raw, |caps: &regex::Captures| {
                char::from_u32(u32::from_str_radix(&caps[1], 16).unwrap_or(0))
                    .unwrap_or('\u{fffd}')
                    .to_string()
            });
            (serde_json::from_str::<String>(&raw).ok()?, &rest[end + 1..])
        } else if let Some(t) = rest.strip_prefix('\'') {
            let end = t.find('\'')?;
            (t[..end].to_string(), &t[end + 1..])
        } else {
            let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')?;
            if end == 0 {
                return None;
            }
            (rest[..end].to_string(), &rest[end..])
        };
        out.push(part);
        rest = tail.trim_start();
        if rest.starts_with(']') {
            return Some(out);
        }
        rest = rest.strip_prefix('.')?;
    }
}
pub fn without_codex(text: &str) -> String {
    let (mut skipping, mut dropped) = (false, false);
    let mut kept = vec![];
    for line in text.lines() {
        if line.trim_start().starts_with('[') {
            skipping = table_key(line).map_or(false, |p| {
                p.first().map(String::as_str) == Some("mcp_servers")
                    && p.get(1).map_or(false, |s| NAMES.contains(&s.as_str()))
                    && (p.len() == 2 || (p.len() == 3 && p[2] == "env"))
            });
        }
        if skipping {
            dropped = true
        } else {
            kept.push(line)
        }
    }
    if dropped {
        kept.join("\n").trim_end().to_string() + "\n"
    } else {
        text.into()
    }
}
pub fn main(remove_default: bool) -> i32 {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("turnbook-install [--bin-dir DIR] [--home DIR] [--uninstall] [--no-start] [--name NAME] [--join CODE]\nWrites app configurations, prepares models/ORT and registers the native service.\n--apps-only: app-file configuration only; --service-only: service setup only; --skip-model: defer model/runtime download. --python PATH retains optional fallback compatibility.");
        return 0;
    }
    let option = |key: &str| {
        args.iter()
            .position(|a| a == key)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let home = option("--home").map(PathBuf::from).or_else(|| {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });
    let Some(home) = home else {
        eprintln!("User profile is unavailable");
        return 1;
    };
    let bin = option("--bin-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_exe().unwrap().parent().unwrap().into());
    let remove = remove_default || args.iter().any(|a| a == "--uninstall");
    if !remove {
        if let Some(code) = option("--join") {
            let validation = if code.starts_with("gmt1.") {
                crate::projects::validate_team(&code)
            } else {
                crate::sharing_pg::validate_code(&code)
            };
            if let Err(e) = validation {
                eprintln!("{e}");
                return 1;
            }
        }
    }
    let installer = Installer {
        home,
        bin,
        python: option("--python"),
    };
    let mut result = if args.iter().any(|a|a=="--service-only"){
        json!({"apps":[],"skipped":[],"removed":remove})
    }else{installer.run(remove)};
    if !remove {
        if let Some(name) = option("--name") {
            if let Err(e) = crate::sharing_native::save(
                &json!({"user_name":name.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(40).collect::<String>()}),
            ) {
                eprintln!("{e}");
                return 1;
            }
        }
        if let Some(code) = option("--join") {
            let result = if code.starts_with("gmt1.") {
                crate::projects::join_team_install(&code, option("--name").as_deref()).map(|_| ())
            } else {
                crate::sharing_pg::joined(&code)
                    .and_then(|_| crate::sharing_native::save(&json!({"memory_folder":code})))
            };
            if let Err(e) = result {
                eprintln!("{e}");
                return 1;
            }
        }
    }
    if !args.iter().any(|a|a=="--apps-only"){
        match crate::install_bootstrap::complete(&installer.home,&installer.bin,remove,
            args.iter().any(|a|a=="--no-start"),args.iter().any(|a|a=="--skip-model")){
            Ok(service)=>result["native_service"]=service,
            Err(e)=>{eprintln!("{e}");return 1;}
        }
    }
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    0
}
