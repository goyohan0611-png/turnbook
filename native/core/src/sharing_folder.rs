//! DRAFT: read-only folder byte plans. No DB/config/log writes and no model dependency.
//! Python owns manifest ordering, prelude, decoding and all commit decisions.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

pub const MAX_LINE: usize = crate::core_wire::MAX_LINE;
// Hex needs twice the bytes. This is an UNSUPPORTED threshold, never a changed batch budget.
const RAW_CEILING: usize = MAX_LINE / 2;

// Win32 path opens below are observation checks, not handle-relative atomic containment.
// Keep production Windows acceleration OFF until an anchored-open contract is reviewed.
// No IPC/config/env override exists. Trusted race fixtures can exercise candidate checks.
pub fn native_disabled_reason() -> Option<&'static str> {
    if cfg!(windows) { Some("windows_atomic_scope_unproven") } else { None }
}

#[derive(Debug)]
pub enum Failure {
    Unsupported(&'static str),
    Io(io::Error),
}
impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self { Self::Io(error) }
}
type Result<T> = std::result::Result<T, Failure>;

/// Trusted in-process fixture seam; never populated by IPC/env/config in production.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { RootCanonical, BeforeLogOpen, AfterLogOpen, AfterStat, AfterOpen,
                 BeforeRead, AfterRead, BeforeMark, AfterPlan }
pub trait Probe: Send + Sync { fn hit(&self, stage: Stage, source: &str); }
struct NoProbe;
impl Probe for NoProbe { fn hit(&self, _: Stage, _: &str) {} }

/// Immutable startup authority, never constructed from request.root/request.files.
pub struct Scope { pub db: PathBuf, root: PathBuf, log: PathBuf, directory: File,
                   root_directory: File,
                   #[cfg(windows)] root_identity: windows_identity::Identity,
                   #[cfg(windows)] log_identity: windows_identity::Identity,
                   probe: Arc<dyn Probe> }
impl Scope {
    pub fn new(db: &Path, shared: &Path) -> Result<Self> {
        if let Some(reason)=native_disabled_reason() { return Err(Failure::Unsupported(reason)); }
        Self::with_probe(db,shared,Arc::new(NoProbe))
    }
    /// Candidate-only constructor for trusted in-process deterministic OS fixtures.
    /// Production entrypoints MUST use new(); this does not establish Windows atomic scope.
    #[doc(hidden)]
    pub fn with_probe(db: &Path, shared: &Path, probe: Arc<dyn Probe>) -> Result<Self> {
        let db = std::fs::canonicalize(db)?;
        let root = std::fs::canonicalize(shared)?;
        let root_directory = open_directory(&root)?;
        #[cfg(windows)]
        let root_identity=windows_identity::identity(&root_directory,true)?;
        probe.hit(Stage::RootCanonical, "");
        let log = root.join("log");
        if std::fs::symlink_metadata(&log)?.file_type().is_symlink() {
            return Err(Failure::Unsupported("linked_log_directory"));
        }
        let log = std::fs::canonicalize(log)?;
        if log.parent() != Some(root.as_path()) {
            return Err(Failure::Unsupported("outside_log_directory"));
        }
        probe.hit(Stage::BeforeLogOpen, "");
        let directory = open_directory(&log)?;
        #[cfg(windows)]
        let log_identity=windows_identity::identity(&directory,true)?;
        #[cfg(not(any(unix, windows)))]
        return Err(Failure::Unsupported("unsupported_platform"));
        #[cfg(any(unix, windows))]
        {
            let scope = Self { db, root, log, directory, root_directory, probe,
                #[cfg(windows)] root_identity, #[cfg(windows)] log_identity };
            scope.probe.hit(Stage::AfterLogOpen, "");
            scope.validate_anchor()?;
            Ok(scope)
        }
    }

    fn validate_anchor(&self) -> Result<()> {
        #[cfg(windows)]
        {
            // Retained handles must still report the immutable startup identities.
            if windows_identity::identity(&self.root_directory,true)? != self.root_identity
                || windows_identity::identity(&self.directory,true)? != self.log_identity {
                return Err(Failure::Unsupported("unstable_windows_identity"));
            }
        }
        same_directory(&self.root,&self.root_directory)?;
        same_directory(&self.log,&self.directory)
    }

    /// Stat then open: preserve the reference's observed size, including append races.
    fn open(&self, source: &str) -> Result<(u64, File)> {
        self.validate_anchor()?;
        let mut components = Path::new(source).components();
        if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some()
            || source.chars().any(|c| matches!(c, '/' | '\\' | ':')) || !source.ends_with(".jsonl") {
            return Err(Failure::Unsupported("invalid_source"));
        }
        self.open_leaf(source)
    }
    fn open_leaf(&self, source: &str) -> Result<(u64, File)> {
        // Platform implementations below are shared by production and deterministic probes.
        self.open_platform(source)
    }
}

fn open_directory(path: &Path) -> Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        return Ok(std::fs::OpenOptions::new().read(true)
            .custom_flags(libc::O_DIRECTORY|libc::O_NOFOLLOW|libc::O_CLOEXEC).open(path)?);
    }
    #[cfg(windows)]
    {
        return windows_identity::open_metadata(path,true);
    }
    #[cfg(not(any(unix,windows)))]
    Err(Failure::Unsupported("unsupported_platform"))
}

fn same_directory(path: &Path, directory: &File) -> Result<()> {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(Failure::Unsupported("changed_log_anchor"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let held = directory.metadata()?;
            if (meta.dev(),meta.ino()) != (held.dev(),held.ino()) {
                return Err(Failure::Unsupported("changed_log_anchor"));
            }
        }
        #[cfg(windows)]
        {
            // Re-open the CURRENT name with OPEN_REPARSE_POINT, query the opened object,
            // and compare volume + 128-bit FileId against the live startup handle.
            // String equality is not object identity. Intermediate components can still race.
            windows_identity::same_named_object(path,directory,true)?;
        }
        Ok(())
}

impl Scope {
    fn open_platform(&self, source: &str) -> Result<(u64, File)> {
        #[cfg(unix)]
        {
            use std::ffi::CString;
            use std::os::fd::{AsRawFd, FromRawFd};
            let name = CString::new(source).map_err(|_| Failure::Unsupported("invalid_source"))?;
            let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
            // Anchored parent descriptor + NOFOLLOW prevents parent/link substitution escape.
            let status = unsafe { libc::fstatat(self.directory.as_raw_fd(), name.as_ptr(),
                stat.as_mut_ptr(), libc::AT_SYMLINK_NOFOLLOW) };
            if status < 0 { return Err(io::Error::last_os_error().into()); }
            let stat = unsafe { stat.assume_init() };
            if stat.st_mode & libc::S_IFMT != libc::S_IFREG || stat.st_size < 0 {
                return Err(Failure::Unsupported("non_regular_file"));
            }
            self.probe.hit(Stage::AfterStat,source);
            self.validate_anchor()?;
            let fd = unsafe { libc::openat(self.directory.as_raw_fd(), name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK) };
            if fd < 0 { return Err(io::Error::last_os_error().into()); }
            let file = unsafe { File::from_raw_fd(fd) };
            if !file.metadata()?.is_file() { return Err(Failure::Unsupported("non_regular_file")); }
            self.probe.hit(Stage::AfterOpen,source);
            self.validate_anchor()?;
            return Ok((stat.st_size as u64, file));
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
            let path = self.log.join(source);
            let meta = std::fs::symlink_metadata(&path)?;
            if meta.file_attributes() & 0x400 != 0 || !meta.is_file() {
                return Err(Failure::Unsupported("reparse_or_non_regular"));
            }
            self.probe.hit(Stage::AfterStat,source);
            self.validate_anchor()?;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(0x00200000).open(&path)?;
            let actual = file.metadata()?;
            if actual.file_attributes() & 0x400 != 0 || !actual.is_file() {
                return Err(Failure::Unsupported("reparse_or_non_regular"));
            }
            // Detect a leaf replacement observed after data open. A replacement between
            // stat/open remains allowed like Python; one after this check can still race.
            windows_identity::same_named_object(&path,&file,false)?;
            // Validate final handle path, not a racy path canonicalization after open.
            if final_path(&file)?.parent() != Some(final_path(&self.directory)?.as_path()) {
                return Err(Failure::Unsupported("outside_log_directory"));
            }
            self.probe.hit(Stage::AfterOpen,source);
            self.validate_anchor()?;
            return Ok((meta.file_size(), file));
        }
        #[cfg(not(any(unix, windows)))]
        Err(Failure::Unsupported("unsupported_platform"))
    }
}

/// Candidate observation checks, also used directly by the Windows identity fixture.
/// PUBLIC ONLY as a trusted in-process test seam; never selected by IPC/env/config.
/// This is NOT a handle-relative open implementation and never enables Scope::new on Windows.
#[cfg(windows)]
#[doc(hidden)]
pub mod windows_identity {
    use super::{Failure,Result};
    use std::ffi::c_void;
    use std::fs::File;
    use std::mem::{size_of,MaybeUninit};
    use std::os::windows::{ffi::OsStrExt,io::{AsRawHandle,FromRawHandle}};
    use std::path::Path;

    const FILE_READ_ATTRIBUTES:u32=0x80;
    const SHARE_READ_WRITE_DELETE:u32=1|2|4;
    const OPEN_EXISTING:u32=3;
    const BACKUP_SEMANTICS:u32=0x02000000;
    const OPEN_REPARSE_POINT:u32=0x00200000;
    const DIRECTORY:u32=0x10;
    const REPARSE:u32=0x400;
    // ABI: FILE_ID_INFO = ULONGLONG + FILE_ID_128 (BYTE[16]), not the older 64-bit index.
    #[repr(C)]
    #[derive(Clone,Copy,Debug,PartialEq,Eq)]
    pub struct Identity { volume:u64, id:[u8;16] }
    #[repr(C)]
    struct AttributeTag { attributes:u32, reparse_tag:u32 }
    #[link(name="kernel32")]
    extern "system" {
        fn CreateFileW(name:*const u16,access:u32,sharing:u32,security:*mut c_void,
                       disposition:u32,flags:u32,template:*mut c_void)->*mut c_void;
        fn GetFileType(handle:*mut c_void)->u32;
        fn GetFileInformationByHandleEx(handle:*mut c_void,class:i32,info:*mut c_void,size:u32)->i32;
        fn GetVolumeInformationByHandleW(handle:*mut c_void,name:*mut u16,name_size:u32,
            serial:*mut u32,max_component:*mut u32,flags:*mut u32,fs_name:*mut u16,fs_size:u32)->i32;
    }

    fn checked_identity(volume:u64,id:[u8;16],filesystem:&str)->Result<Identity> {
        // Conservative candidate policy, NOT a Microsoft claim that zero is an invalid ID.
        // Reject unknown/unsupported filesystems and missing identity; never weaker path fallback.
        if !matches!(filesystem,"NTFS"|"ReFS") { return Err(Failure::Unsupported("windows_filesystem_unknown")); }
        if volume==0 || id==[0;16] { return Err(Failure::Unsupported("windows_identity_unknown")); }
        Ok(Identity{volume,id})
    }

    pub fn identity(file:&File,directory:bool)->Result<Identity> {
        let handle=file.as_raw_handle();
        // Unknown types and pipes/devices never reach metadata identity or a content read.
        if unsafe{GetFileType(handle)}!=1 {return Err(Failure::Unsupported("windows_not_disk"));}
        let mut tag=MaybeUninit::<AttributeTag>::uninit();
        if unsafe{GetFileInformationByHandleEx(handle,9,tag.as_mut_ptr().cast(),size_of::<AttributeTag>() as u32)}==0 {
            return Err(Failure::Unsupported("windows_attributes_unavailable"));
        }
        let tag=unsafe{tag.assume_init()};
        if tag.attributes & REPARSE != 0 || tag.reparse_tag != 0
            || (tag.attributes & DIRECTORY != 0)!=directory {
            return Err(Failure::Unsupported("windows_reparse_or_type_changed"));
        }
        let mut info=MaybeUninit::<Identity>::uninit();
        if unsafe{GetFileInformationByHandleEx(handle,18,info.as_mut_ptr().cast(),size_of::<Identity>() as u32)}==0 {
            return Err(Failure::Unsupported("windows_identity_unavailable"));
        }
        let info=unsafe{info.assume_init()};
        let mut filesystem=[0u16;261];
        if unsafe{GetVolumeInformationByHandleW(handle,std::ptr::null_mut(),0,
            std::ptr::null_mut(),std::ptr::null_mut(),std::ptr::null_mut(),
            filesystem.as_mut_ptr(),filesystem.len() as u32)}==0 {
            return Err(Failure::Unsupported("windows_filesystem_unavailable"));
        }
        let end=filesystem.iter().position(|&c|c==0)
            .ok_or(Failure::Unsupported("windows_filesystem_unknown"))?;
        let filesystem=String::from_utf16(&filesystem[..end])
            .map_err(|_|Failure::Unsupported("windows_filesystem_unknown"))?;
        checked_identity(info.volume,info.id,&filesystem)
    }

    pub fn open_metadata(path:&Path,directory:bool)->Result<File> {
        let mut name:Vec<u16>=path.as_os_str().encode_wide().collect();
        if name.contains(&0) {return Err(Failure::Unsupported("windows_path_nul"));}
        name.push(0);
        // Attribute-only right, no GENERIC_READ/LIST_DIRECTORY/WRITE/DELETE/READ_CONTROL.
        // share-delete PERMITS rename, it does not request DELETE access. Null security = no inheritance.
        // Never enable privileges or retry with broader rights. BACKUP_SEMANTICS is required for dirs.
        let flags=OPEN_REPARSE_POINT | if directory {BACKUP_SEMANTICS}else{0};
        let handle=unsafe{CreateFileW(name.as_ptr(),FILE_READ_ATTRIBUTES,SHARE_READ_WRITE_DELETE,
            std::ptr::null_mut(),OPEN_EXISTING,flags,std::ptr::null_mut())};
        if handle as isize == -1 {return Err(std::io::Error::last_os_error().into());}
        // FromRawHandle transfers ownership; all validation/error paths drop/close this handle.
        let file=unsafe{File::from_raw_handle(handle)};
        identity(&file,directory)?;
        Ok(file)
    }

    pub fn same_named_object(path:&Path,held:&File,directory:bool)->Result<()> {
        let expected=identity(held,directory)?;
        let current=open_metadata(path,directory)?;
        if identity(&current,directory)?!=expected {
            return Err(Failure::Unsupported("changed_windows_object_identity"));
        }
        // Same pair at observation time only. Holding both handles does not lock path ancestry.
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn unknown_identity_and_filesystem_fail_closed() {
            assert_eq!(size_of::<Identity>(),24);
            assert_eq!(size_of::<AttributeTag>(),8);
            assert!(checked_identity(0,[1;16],"NTFS").is_err());
            assert!(checked_identity(1,[0;16],"NTFS").is_err());
            for fs in ["","FAT32","unknown","ntfs"] {
                assert!(checked_identity(1,[1;16],fs).is_err());
            }
            // Same file-id on another volume is NOT the same object; all 128 bits matter.
            let first=checked_identity(1,[1;16],"NTFS").unwrap();
            assert_ne!(first,checked_identity(2,[1;16],"NTFS").unwrap());
            let mut high=[1;16];high[15]=2;
            assert_ne!(first,checked_identity(1,high,"NTFS").unwrap());
        }
    }
}

#[cfg(windows)]
fn final_path(file: &File) -> Result<PathBuf> {
    use std::os::windows::{ffi::OsStringExt, io::AsRawHandle};
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFinalPathNameByHandleW(handle: *mut std::ffi::c_void, buffer: *mut u16,
                                    count: u32, flags: u32) -> u32;
    }
    let mut buffer = vec![0u16; 32768];
    let count = unsafe { GetFinalPathNameByHandleW(file.as_raw_handle(), buffer.as_mut_ptr(),
        buffer.len() as u32, 0) };
    if count == 0 { return Err(io::Error::last_os_error().into()); }
    if count as usize >= buffer.len() { return Err(Failure::Unsupported("final_path_too_long")); }
    Ok(PathBuf::from(std::ffi::OsString::from_wide(&buffer[..count as usize])))
}

fn mark(handle: &mut File, end: u64, width: u64) -> Result<String> {
    handle.seek(SeekFrom::Start(end.saturating_sub(width)))?;
    let mut bytes = Vec::new();
    handle.take(end.min(width)).read_to_end(&mut bytes)?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

/// A read cap discards the WHOLE plan; no partial result can reach a cursor writer.
fn capped_read(handle: &mut File, count: u64, remaining: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    handle.take(count.min(remaining as u64 + 1)).read_to_end(&mut data)?;
    if data.len() > remaining { return Err(Failure::Unsupported("response_too_large")); }
    Ok(data)
}

pub fn plan(scope: &Scope, request: &Value) -> Result<Value> {
    let files = request["files"].as_array().ok_or(Failure::Unsupported("manifest"))?;
    let mut budget = request["batch_bytes"].as_i64().ok_or(Failure::Unsupported("budget"))? as i128;
    let width = request["mark_bytes"].as_u64().ok_or(Failure::Unsupported("mark_width"))?;
    // Avoid arbitrary hash reads via a client parameter. Zero is useful for boundary fixtures.
    if width > 4096 { return Err(Failure::Unsupported("mark_width")); }
    let mut chunks = Vec::new();
    let (mut more, mut total) = (false, 0usize);
    for entry in files {
        if budget <= 0 { more = true; break; }
        let source = entry["source"].as_str().ok_or(Failure::Unsupported("source"))?;
        let mut start = entry["offset"].as_u64().ok_or(Failure::Unsupported("offset"))?;
        let previous = match &entry["mark"] {
            Value::Null => None, Value::String(value) => Some(value.as_str()),
            _ => return Err(Failure::Unsupported("mark")),
        };
        let (size, mut handle) = scope.open(source)?;
        if size < start { start=0; }
        else if start != 0 && previous.is_some_and(|value| !value.is_empty()) {
            scope.probe.hit(Stage::BeforeMark,source);
            if mark(&mut handle,start,width)? != previous.unwrap() { start=0; }
        }
        if size == start { continue; }
        handle.seek(SeekFrom::Start(start))?;
        scope.probe.hit(Stage::BeforeRead,source);
        let mut data = capped_read(&mut handle, budget as u64, RAW_CEILING - total)?;
        if start.saturating_add(data.len() as u64) < size {
            // Python does this even if data already ends with LF: do not optimize it away.
            let mut extra = Vec::new();
            let limit = RAW_CEILING - total - data.len();
            let mut reader = BufReader::new((&mut handle).take(limit as u64 + 1));
            reader.read_until(b'\n', &mut extra)?;
            if extra.len() > limit { return Err(Failure::Unsupported("response_too_large")); }
            data.extend(extra);
        }
        scope.probe.hit(Stage::AfterRead,source);
        scope.validate_anchor()?;
        more |= start.saturating_add(data.len() as u64) < size;
        let complete = data.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        let end = start.checked_add(complete as u64).ok_or(Failure::Unsupported("offset_overflow"))?;
        budget -= complete as i128;
        total += complete;
        if complete != 0 {
            scope.probe.hit(Stage::BeforeMark,source);
            chunks.push(json!({"source":source,"raw_hex":hex::encode(&data[..complete]),
                "end":end,"mark":mark(&mut handle,end,width)?}));
        }
    }
    scope.probe.hit(Stage::AfterPlan, "");
    scope.validate_anchor()?;
    Ok(json!({"chunks":chunks,"more":more}))
}

/// Called only AFTER the existing endpoint's mutual HMAC authentication.
/// Does not acquire Brain/model mutex. Scope authority is supplied by the supervisor at startup.
pub fn answer(scope: Option<&Scope>, request: &Value) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let refuse = |reason: &str| {
        let error=json!({"id":id,"ok":false,"error":reason});
        if crate::core_wire::frame_fits(&error) {error}
        else {
            // An enormous id can make even an error frame too large. No id/plan prefix is
            // truncated; a small null-id failure forces the adapter's whole reference path.
            json!({"id":null,"ok":false,"error":"response_too_large"})
        }
    };
    // Includes caller-supplied id and LF, using the actual serde representation.
    if !crate::core_wire::frame_fits(request) { return refuse("request_too_large"); }
    let Some(scope) = scope else { return refuse("sharing_read_scope_unavailable"); };
    let Some(db) = request["db"].as_str() else { return refuse("other_store"); };
    if std::fs::canonicalize(db).ok().as_ref() != Some(&scope.db) { return refuse("other_store"); }
    let Some(root) = request["root"].as_str() else { return refuse("other_folder"); };
    if std::fs::canonicalize(root).ok().as_ref() != Some(&scope.root) { return refuse("other_folder"); }
    if request["op"] == "sharing_folder_support" {
        return json!({"id":id,"ok":true,"sharing_folder_plan":1,"raw_encoding":"hex"});
    }
    if request["op"] != "sharing_folder_plan" { return refuse("unknown_op"); }
    let result = match plan(scope,request) {
        Ok(plan) => json!({"id":id,"ok":true,"plan":plan}),
        Err(Failure::Unsupported(reason)) => refuse(reason),
        // Preserve Python errno/path/error semantics by replaying full reference read, no path leak.
        Err(Failure::Io(_)) => refuse("reference_io_required"),
    };
    if !crate::core_wire::frame_fits(&result) { refuse("response_too_large") } else { result }
}
