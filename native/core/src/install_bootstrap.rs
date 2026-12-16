//! Full native installer lifecycle, separate from the app-file comparison surface.
use serde_json::{json,Value};
use std::path::Path;
type Run<T>=Result<T,String>;
fn command(bin:&Path,action:&str)->Run<Value>{
    crate::service::prevent_stdio_inheritance();
    let mut c=std::process::Command::new(bin.join(if cfg!(windows){"turnbook-brain.exe"}else{"turnbook-brain"}));
    c.args(["--service",action]).stdin(std::process::Stdio::null());
    #[cfg(windows)]{use std::os::windows::process::CommandExt;c.creation_flags(0x08000000|0x00004000);}
    let result=c.output().map_err(|e|e.to_string())?;
    if !result.status.success(){return Err(String::from_utf8_lossy(&result.stderr).trim().into());}
    serde_json::from_slice(&result.stdout).map_err(|e|e.to_string())
}
pub fn complete(profile:&Path,bin:&Path,remove:bool,no_start:bool,skip_model:bool)->Run<Value>{
    if remove{
        let state=crate::writes::home().join("automatic-capture");
        if crate::capture_cache::Lock::acquire(&state.join("service.lock"),false)?.is_none(){
            command(bin,"stop")?;
            let began=std::time::Instant::now();
            loop{
                if crate::capture_cache::Lock::acquire(&state.join("service.lock"),false)?.is_some(){break;}
                if began.elapsed().as_secs()>15{return Err("SERVICE_STOP_TIMEOUT".into());}
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        let item=crate::autostart::register(profile,bin,true)?;
        return Ok(json!({"status":"REMOVED","autostart":item}));
    }
    crate::autostart::configure(profile)?;
    let config=crate::service::config()?;
    crate::bootstrap::schema(Path::new(config["db_path"].as_str().ok_or("DATABASE_REQUIRED")?))?;
    if skip_model{
        let item=crate::autostart::register(profile,bin,false)?;
        let service=if no_start{json!({"status":"NOT_STARTED"})}else{command(bin,"start")?};
        return Ok(json!({"status":"REGISTERED","autostart":item,"service":service}));
    }
    let model=crate::bootstrap::chosen_model();
    let(tokenizer,onnx)=crate::bootstrap::model_paths(&model)?;
    let runtime=crate::ort_runtime::locate()?;
    let item=crate::autostart::register(profile,bin,false)?;
    let service=if no_start{json!({"status":"NOT_STARTED"})}else{command(bin,"start")?};
    Ok(json!({"status":"READY","model":model,"tokenizer":tokenizer,"onnx":onnx,"runtime":runtime,
        "autostart":item,"service":service}))
}
