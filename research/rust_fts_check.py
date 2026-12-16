"""The Rust word search (native/core, stage 2) on a store Python wrote: the same turns in the same
order as ConversationMemoryStore.search, Korean prefixes included.

    python research/rust_fts_check.py
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["TURNBOOK_HOME"] = tempfile.mkdtemp(prefix="fts-check-")
from turnbook.conversation_memory import ConversationMemoryStore, search_terms  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / "examples" / ("fts_check" + (".exe" if os.name == "nt" else ""))
TURNS = ["우리 강아지 콩이를 데리고 제주도에 갔어", "콩이는 골든 리트리버야",
         "The launch moved to Friday after the review", "Friday dinner with my sister",
         "제주도 여행은 다음 달로 미뤘어", "Rust 로 전부 바꿀까 고민 중", "review the Rust front"]
QUESTIONS = ["콩이 어디 갔지?", "when is the launch?", "제주도", "Rust review", "Friday"]


def main():
    db = Path(os.environ["TURNBOOK_HOME"]) / "brain.sqlite"
    with ConversationMemoryStore(db) as store:
        for i, text in enumerate(TURNS):
            when = f"2026-10-{1 + i:02d}T10:00:00Z"
            store.record({"turn_id": f"t{i}", "client": "claude-code", "client_session_id": "s",
                          "scope": "global", "role": "user", "content_redacted": text,
                          "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
                          "source_path": "check", "source_ordinal": i, "happened_at": when,
                          "known_at": when, "cwd": "C:/p"})
        env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep +
               os.environ["PATH"]}
        same = True
        for q in QUESTIONS:
            python = [t["turn_id"] for t in store.search(q, limit=10)["turns"]]
            expression = " OR ".join('"' + t.replace('"', '""') + '"*' for t in search_terms(q))
            done = subprocess.run([str(EXE), str(db), expression], capture_output=True, env=env)
            rust = [row[0] for row in json.loads(done.stdout or b"[]")]
            same &= python == rust
            print(f"{q!r:24} python {python}  rust {rust}  {'same' if python == rust else 'DIFF'}")
    print("all the same" if same else "DIFFERENT")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
