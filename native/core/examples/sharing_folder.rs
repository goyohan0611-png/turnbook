//! DRAFT offline driver; no embedder/model/store opening. Input/output are bounded JSON lines.
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use turnbook_core::sharing_folder::{answer, Scope, MAX_LINE};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() == 3, "sharing_folder FIXTURE_DB FIXTURE_SHARED_ROOT");
    let scope = Scope::new(Path::new(&args[1]), Path::new(&args[2])).ok();
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut line = Vec::new();
        let n = input.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut line).unwrap();
        if n == 0 { break; }
        if n > MAX_LINE || !line.ends_with(b"\n") { std::process::exit(2); }
        let request = serde_json::from_slice(&line).expect("fixture JSON");
        writeln!(output, "{}", answer(scope.as_ref(), &request)).unwrap();
        output.flush().unwrap();
    }
}
