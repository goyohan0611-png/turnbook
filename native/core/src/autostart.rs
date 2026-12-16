//! Login registration points at the native supervisor and persists its selected home.
use std::path::{Path,PathBuf};
type Run<T> = Result<T,String>;
fn err(e:impl std::fmt::Display)->String{e.to_string()}
fn item(profile:&Path)->PathBuf{
    if cfg!(windows){PathBuf::from(std::env::var_os("APPDATA").unwrap_or_default()).join("Microsoft/Windows/Start Menu/Programs/Startup/Turnbook.lnk")}
    else if cfg!(target_os="macos"){profile.join("Library/LaunchAgents/com.turnbook.capture.plist")}
    else {std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(||profile.join(".config")).join("autostart/turnbook-capture.desktop")}
}
fn xml(s:&str)->String{s.replace('&',"&amp;").replace('<',"&lt;").replace('>',"&gt;").replace('"',"&quot;").replace('\'',"&apos;")}
pub fn register(profile:&Path,bin:&Path,remove:bool)->Run<PathBuf>{
    let target=item(profile);
    let old=if cfg!(windows){Some(target.with_file_name("Graph-MIND Automatic Capture.lnk"))}
        else if cfg!(target_os="macos"){Some(target.with_file_name("com.graph-mind.capture.plist"))}else{None};
    if remove {
        for path in std::iter::once(target.clone()).chain(old){
            if path.exists(){
                if cfg!(target_os="macos"){let _=std::process::Command::new("launchctl").arg("unload").arg(&path).output();}
                std::fs::remove_file(path).map_err(err)?;
            }
        }
        return Ok(target);
    }
    std::fs::create_dir_all(target.parent().unwrap()).map_err(err)?;
    let exe=bin.join(if cfg!(windows){"turnbook-brain.exe"}else{"turnbook-brain"});
    if !exe.is_file(){return Err("NATIVE_SERVICE_BINARY_REQUIRED".into());}
    let home=crate::writes::home();
    if cfg!(windows){
        let ps=|s:&str|format!("'{}'",s.replace('\'',"''"));
        let arguments=format!("--turnbook-home \"{}\" --service run",home.display());
        let script=format!("$s=(New-Object -ComObject WScript.Shell).CreateShortcut({});$s.TargetPath={};$s.Arguments={};$s.WorkingDirectory={};$s.Save()",ps(&target.to_string_lossy()),ps(&exe.to_string_lossy()),ps(&arguments),ps(&profile.to_string_lossy()));
        let mut c=std::process::Command::new("powershell");c.args(["-NoProfile","-NonInteractive","-Command",&script]);
        #[cfg(windows)]{use std::os::windows::process::CommandExt;c.creation_flags(0x08000000|0x00004000);}
        let out=c.output().map_err(err)?;
        if !out.status.success(){return Err(format!("AUTOSTART_FAILED: {}",String::from_utf8_lossy(&out.stderr)));}
    }else if cfg!(target_os="macos"){
        let content=format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\"><dict><key>Label</key><string>com.turnbook.capture</string><key>RunAtLoad</key><true/><key>WorkingDirectory</key><string>{}</string><key>ProgramArguments</key><array><string>{}</string><string>--turnbook-home</string><string>{}</string><string>--service</string><string>run</string></array></dict></plist>\n",xml(&profile.to_string_lossy()),xml(&exe.to_string_lossy()),xml(&home.to_string_lossy()));
        crate::sharing_native::atomic(&target,content.as_bytes())?;
    }else{
        let quote=|p:&Path|p.to_string_lossy().replace('\\',"\\\\").replace('"',"\\\"").replace('`',"\\`").replace('$',"\\$").replace('%',"%%");
        let content=format!("[Desktop Entry]\nType=Application\nName=Turnbook capture\nExec=\"{}\" --turnbook-home \"{}\" --service run\nPath={}\nX-GNOME-Autostart-enabled=true\n",quote(&exe),quote(&home),profile.display());
        crate::sharing_native::atomic(&target,content.as_bytes())?;
    }
    if let Some(old)=old{if old.exists(){
        if cfg!(target_os="macos"){let _=std::process::Command::new("launchctl").arg("unload").arg(&old).output();}
        std::fs::remove_file(old).map_err(err)?;
    }}
    Ok(target)
}
pub fn configure(profile:&Path)->Run<()> {
    let home=crate::writes::home();std::fs::create_dir_all(&home).map_err(err)?;
    let config=home.join("automatic-capture.json");
    if !config.exists(){
        crate::capture_cache::atomic(&config,&serde_json::json!({"service_version":"automatic-capture-v0.2",
            "db_path":home.join("development.sqlite"),"poll_seconds":5,"code_poll_seconds":120,
            "codex_sessions_root":profile.join(".codex").join("sessions"),"workspace_scopes":{},"code_workspaces":[]}))?;
    }
    crate::sharing_native::save(&serde_json::json!({"core":true}))
}
