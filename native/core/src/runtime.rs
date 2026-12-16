//! Pinned PostgreSQL programs/libpq, obtained without a Python package or interpreter.
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    path::{Path, PathBuf},
};
type Run<T> = Result<T, String>;
const VERSION: &str = "16.14.0";
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn command(program: &str, args: &[String]) -> Run<()> {
    let mut c = std::process::Command::new(program);
    c.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000 | 0x00004000);
    }
    if c.status().map_err(err)?.success() {
        Ok(())
    } else {
        Err(format!("PostgreSQL runtime command failed: {program}"))
    }
}
pub fn postgres_bin() -> Run<PathBuf> {
    let exe = if cfg!(windows) {
        "postgres.exe"
    } else {
        "postgres"
    };
    if let Some(bin) = std::env::var_os("TURNBOOK_POSTGRES_BIN").map(PathBuf::from) {
        if bin.join(exe).is_file() {
            return Ok(bin);
        }
    }
    let cache = crate::sharing_pg::runtime_roots()
        .into_iter()
        .next()
        .ok_or("POSTGRES_CACHE_UNAVAILABLE")?;
    let mut root = cache.join(format!("postgresql-{VERSION}"));
    if cfg!(target_os = "linux") {
        if root.join("bin/postgres").is_file()
            && command(
                &root.join("bin/postgres").to_string_lossy(),
                &["--version".into()],
            )
            .is_ok()
        {
            return Ok(root.join("bin"));
        }
        root = cache.join(format!("postgresql-{VERSION}-portable"));
    }
    if root.join("bin").join(exe).is_file() {
        return Ok(root.join("bin"));
    }
    std::fs::create_dir_all(&cache).map_err(err)?;
    let _lock = crate::sharing_native::lock(&cache.join("postgres-binaries.lock"))?;
    if root.join("bin").join(exe).is_file() {
        return Ok(root.join("bin"));
    }
    let (artifact, digest) = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => (
            "x86_64-pc-windows-msvc.zip",
            "69f1cf5060ab99190f98604312b09d80a691cbcd1836bd4a2eb2067a7ad9a89f",
        ),
        ("linux", "x86_64") => (
            "linux-amd64",
            "3278331b124b46fb9f8bea30c7ff3bd6227a3934dad38a6ddb625eb7dcfa8ca8",
        ),
        ("linux", "aarch64") => (
            "linux-arm64v8",
            "482f5ccdb15f68f4bfe524a5b9df734e169db9d1d29c32a513af44ac9efc127a",
        ),
        ("macos", "x86_64") => (
            "x86_64-apple-darwin.tar.gz",
            "c5ecdea2528e29503140e259c043002f6f8f2e9d1ee2f1decb44e8b394254820",
        ),
        ("macos", "aarch64") => (
            "aarch64-apple-darwin.tar.gz",
            "a7a4846456df26d27f815267dfe725b4ad4f46312c032e7b5939468250a4891c",
        ),
        _ => return Err("POSTGRES_PLATFORM_UNSUPPORTED".into()),
    };
    let name = format!("postgresql-{VERSION}-{artifact}");
    let url = if cfg!(target_os = "linux") {
        format!("https://repo.maven.apache.org/maven2/io/zonky/test/postgres/embedded-postgres-binaries-{artifact}/{VERSION}/embedded-postgres-binaries-{artifact}-{VERSION}.jar")
    } else {
        format!(
            "https://github.com/theseus-rs/postgresql-binaries/releases/download/{VERSION}/{name}"
        )
    };
    let nonce = crate::core_wire::random_hex(8);
    let archive = cache.join(format!("postgresql-{VERSION}.download-{nonce}"));
    let partial = cache.join(format!(
        "{}.partial-{nonce}",
        root.file_name().unwrap().to_string_lossy()
    ));
    let result = (|| {
        command(
            if cfg!(windows) { "curl.exe" } else { "curl" },
            &[
                "--fail".into(),
                "--location".into(),
                "--silent".into(),
                "--max-time".into(),
                "600".into(),
                "--output".into(),
                archive.to_string_lossy().into_owned(),
                url,
            ],
        )?;
        let data = std::fs::read(&archive).map_err(err)?;
        if hex::encode(Sha256::digest(&data)) != digest {
            return Err("POSTGRES_CHECKSUM_MISMATCH".into());
        }
        std::fs::create_dir(&partial).map_err(err)?;
        if cfg!(windows) {
            extract_zip(&archive, &partial)?;
        } else if cfg!(target_os = "linux") {
            let txz = jar_txz(&data)?;
            std::fs::write(&archive, &txz).map_err(err)?;
            command(
                "tar",
                &[
                    "-xJf".into(),
                    archive.to_string_lossy().into_owned(),
                    "-C".into(),
                    partial.to_string_lossy().into_owned(),
                ],
            )?;
        } else {
            command(
                "tar",
                &[
                    "-xzf".into(),
                    archive.to_string_lossy().into_owned(),
                    "-C".into(),
                    partial.to_string_lossy().into_owned(),
                ],
            )?;
        }
        let inner = partial.join(name.trim_end_matches(".zip").trim_end_matches(".tar.gz"));
        let source = if inner.is_dir() { &inner } else { &partial };
        if !source.join("bin").join(exe).is_file() {
            return Err("POSTGRES_ARCHIVE_LAYOUT_INVALID".into());
        }
        match std::fs::rename(source, &root) {
            Ok(()) => (),
            Err(_) if root.join("bin").join(exe).is_file() => (),
            Err(e) => return Err(err(e)),
        }
        Ok(root.join("bin"))
    })();
    let _ = std::fs::remove_file(&archive);
    // Only the unique directory created above may be recursively cleaned.
    if let (Ok(cache), Ok(actual)) = (
        std::fs::canonicalize(&cache),
        std::fs::canonicalize(&partial),
    ) {
        if actual.parent() == Some(cache.as_path())
            && actual
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(&format!(".partial-{nonce}"))
        {
            let _ = std::fs::remove_dir_all(actual);
        }
    }
    result
}
pub fn extract_zip(archive: &Path, out: &Path) -> Run<()> {
    // Archives used by product setup have already passed the pinned digest check.
    #[cfg(windows)]
    {
        let literal = |p: &Path| format!("'{}'", p.to_string_lossy().replace('\'', "''"));
        command("powershell",&["-NoProfile".into(),"-Command".into(),format!("Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::ExtractToDirectory({}, {})",literal(archive),literal(out))])
    }
    #[cfg(not(windows))]
    {
        command(
            "unzip",
            &[
                "-q".into(),
                archive.to_string_lossy().into_owned(),
                "-d".into(),
                out.to_string_lossy().into_owned(),
            ],
        )
    }
}
fn jar_txz(data: &[u8]) -> Run<Vec<u8>> {
    let u16at = |i: usize| {
        data.get(i..i + 2)
            .and_then(|b| b.try_into().ok())
            .map(u16::from_le_bytes)
            .ok_or("POSTGRES_JAR_INVALID")
    };
    let u32at = |i: usize| {
        data.get(i..i + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or("POSTGRES_JAR_INVALID")
    };
    let end = (data.len().saturating_sub(65557)..data.len().saturating_sub(21))
        .rev()
        .find(|i| data.get(*i..*i + 4) == Some(b"PK\x05\x06"))
        .ok_or("POSTGRES_JAR_INVALID")?;
    let mut at = u32at(end + 16)? as usize;
    for _ in 0..u16at(end + 10)? {
        if data.get(at..at + 4) != Some(b"PK\x01\x02") {
            return Err("POSTGRES_JAR_INVALID".into());
        }
        let name_len = u16at(at + 28)? as usize;
        let extra = u16at(at + 30)? as usize;
        let comment = u16at(at + 32)? as usize;
        let name = data
            .get(at + 46..at + 46 + name_len)
            .ok_or("POSTGRES_JAR_INVALID")?;
        if name.ends_with(b".txz") {
            let offset = u32at(at + 42)? as usize;
            let method = u16at(at + 10)?;
            let size = u32at(at + 20)? as usize;
            let begin = offset + 30 + u16at(offset + 26)? as usize + u16at(offset + 28)? as usize;
            let bytes = data
                .get(begin..begin + size)
                .ok_or("POSTGRES_JAR_INVALID")?;
            if method == 0 {
                return Ok(bytes.to_vec());
            }
            if method != 8 {
                return Err("POSTGRES_JAR_COMPRESSION_UNSUPPORTED".into());
            }
            let mut out = vec![];
            flate2::read::DeflateDecoder::new(bytes)
                .read_to_end(&mut out)
                .map_err(err)?;
            return Ok(out);
        }
        at += 46 + name_len + extra + comment;
    }
    Err("POSTGRES_JAR_RUNTIME_MISSING".into())
}
