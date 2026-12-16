//! The store Python writes (conversation_memory.py, local_brain.py), opened read-only.

/// Read-only, as Python's other readers. sqlite3_initialize first: linked to a system
/// sqlite3.dll (no C compiler, `bundled` off) rusqlite's own first call crashed without it.
pub fn open(path: &str) -> rusqlite::Result<rusqlite::Connection> {
    unsafe {
        rusqlite::ffi::sqlite3_initialize();
    }
    rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
        | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX)
}
