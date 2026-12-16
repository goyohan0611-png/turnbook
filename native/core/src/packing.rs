//! Wait for older readers before changing the persisted compression format.
use serde_json::Value;
pub fn older_from(records:&Value,me:u32,owner:u32,since:f64)->bool{
    records.as_array().into_iter().flatten().any(|p|{
        let pid=p["pid"].as_u64().unwrap_or(0)as u32;
        let name=p["name"].as_str().unwrap_or("").to_lowercase();
        if pid==me||pid==owner||!["python","graph-mind","turnbook"].iter().any(|s|name.starts_with(s)){return false;}
        let line=p["command"].as_str().unwrap_or("");
        let Some(start)=p["started"].as_f64()else{return true;};
        line.is_empty()||(start<since&&["turnbook","graph_mind","graph-mind","automatic_capture_cli"].iter().any(|s|line.contains(s)))
    })
}
pub fn allowed()->bool{
    records().map_or(false,|records|{
        let me=std::process::id();
        let owner=std::env::var("TURNBOOK_SUPERVISOR_PID").ok().and_then(|v|v.parse::<u32>().ok()).unwrap_or(me);
        let since=records.as_array().into_iter().flatten().find(|p|p["pid"]==owner)
            .and_then(|p|p["started"].as_f64()).unwrap_or_else(crate::capture_loop::epoch);
        let installed=std::env::current_exe().ok().and_then(|p|p.metadata().ok())
            .and_then(|m|m.modified().ok()).and_then(|t|t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0.0,|t|t.as_secs_f64());
        let since=since.max(installed);
        !older_from(&records,me,owner,since)
    })
}
fn records()->Result<Value,String>{
    #[cfg(windows)]{
        let script=r#"$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); $p=@(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%' OR Name LIKE 'turnbook%' OR Name LIKE 'graph-mind%'" | ForEach-Object { @{pid=[long]$_.ProcessId;name=$_.Name;command=$_.CommandLine;started=$(if ($_.CreationDate) { ([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds()/1000.0 } else {$null})} }); ConvertTo-Json -Compress -InputObject $p"#;
        let mut c=std::process::Command::new("powershell");c.args(["-NoProfile","-NonInteractive","-Command",script]);
        use std::os::windows::process::CommandExt;c.creation_flags(0x08000000|0x00004000);
        let result=c.output().map_err(|e|e.to_string())?;
        if !result.status.success(){return Err("PROCESS_ENUMERATION_FAILED".into());}
        serde_json::from_slice(&result.stdout).map_err(|e|e.to_string())
    }
    #[cfg(unix)]{
        let result=std::process::Command::new("ps").args(["-eo","pid=,etime=,comm=,args="]).output().map_err(|e|e.to_string())?;
        if !result.status.success(){return Err("PROCESS_ENUMERATION_FAILED".into());}
        let now=crate::capture_loop::epoch();let mut rows=vec![];
        for line in String::from_utf8_lossy(&result.stdout).lines(){
            let fields=line.split_whitespace().collect::<Vec<_>>();if fields.len()<3{continue;}
            let pid=fields[0].parse::<u32>().unwrap_or(0);let name=std::path::Path::new(fields[2]).file_name().unwrap_or_default().to_string_lossy();
            let (days,time)=fields[1].split_once('-').map(|(d,t)|(d.parse::<u64>().unwrap_or(0),t)).unwrap_or((0,fields[1]));
            let parts=time.split(':').map(|s|s.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>();
            let elapsed=days*86400+parts.iter().fold(0,|v,n|v*60+n);
            let command=if fields.get(3).map_or(true,|s|s.starts_with('[')){String::new()}else{fields[3..].join(" ")};
            rows.push(serde_json::json!({"pid":pid,"name":name,"command":command,"started":now-elapsed as f64}));
        }
        Ok(Value::Array(rows))
    }
}
