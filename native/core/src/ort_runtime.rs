//! Official ORT release archives, SHA256 pinned from the GitHub release asset metadata.
use std::path::{Path,PathBuf};
use sha2::{Digest,Sha256};
type Run<T> = Result<T,String>;
fn err(e:impl std::fmt::Display)->String{e.to_string()}
const VERSION:&str="1.23.2";
pub fn locate()->Run<PathBuf>{
    if let Some(path)=std::env::var_os("ORT_DYLIB_PATH").filter(|p|!p.is_empty()) {
        let p=PathBuf::from(path);return p.is_file().then_some(p).ok_or("ORT_LIBRARY_MISSING".into());
    }
    let library=if cfg!(windows){"onnxruntime.dll"}else if cfg!(target_os="macos"){"libonnxruntime.dylib"}else{"libonnxruntime.so"};
    if let Some(p)=std::env::current_exe().ok().and_then(|p|p.parent().map(|p|p.join(library))).filter(|p|p.is_file()){return Ok(p);}
    let (platform,digest)=match(std::env::consts::OS,std::env::consts::ARCH){
        ("windows","x86_64")=>("win-x64","0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd"),
        ("windows","aarch64")=>("win-arm64","1cfe88b6435df3b5fb0e9f6bd7d6f5df1e887b6174de7f6e2a47bab956f3f168"),
        ("linux","x86_64")=>("linux-x64","1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b"),
        ("linux","aarch64")=>("linux-aarch64","7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c"),
        ("macos","aarch64")=>("osx-arm64","b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856"),
        ("macos","x86_64")=>("osx-x86_64","d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6"),
        _=>return Err("ORT_PLATFORM_UNSUPPORTED: supply ORT_DYLIB_PATH".into())
    };
    let cache=crate::writes::home().join("runtime");std::fs::create_dir_all(&cache).map_err(err)?;
    let name=format!("onnxruntime-{platform}-{VERSION}");let root=cache.join(&name);
    let relative=if cfg!(windows){Path::new("lib").join(library)}else{Path::new("lib").join(library)};
    let path=root.join(&relative);if path.is_file(){return Ok(path);}
    let _lock=crate::sharing_native::lock(&cache.join("ort-download.lock"))?;
    if path.is_file(){return Ok(path);}
    let ext=if cfg!(windows){"zip"}else{"tgz"};
    let archive=cache.join(format!("{name}.{ext}"));
    let partial=cache.join(format!("ort-partial-{}",crate::core_wire::random_hex(8)));
    let result=(||{
        crate::bootstrap::download(&format!("https://github.com/microsoft/onnxruntime/releases/download/v{VERSION}/{name}.{ext}"),&archive)?;
        if hex::encode(Sha256::digest(std::fs::read(&archive).map_err(err)?))!=digest{return Err("ORT_CHECKSUM_MISMATCH".into());}
        std::fs::create_dir(&partial).map_err(err)?;
        if cfg!(windows){crate::runtime::extract_zip(&archive,&partial)?;}else{
            let status=std::process::Command::new("tar").arg("-xzf").arg(&archive).arg("-C").arg(&partial).status().map_err(err)?;
            if !status.success(){return Err("ORT_EXTRACT_FAILED".into());}
        }
        if !partial.join(&name).join(&relative).is_file(){return Err("ORT_ARCHIVE_INVALID".into());}
        std::fs::rename(partial.join(&name),&root).map_err(err)?;Ok(path)
    })();
    let _=std::fs::remove_file(archive);let _=std::fs::remove_dir_all(partial);result
}
