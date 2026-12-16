"""Compare Rust viewer data/page with memory_view.py on disposable current and legacy stores."""
from contextlib import closing
from pathlib import Path
from unittest import mock
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile

from rust_sharing_native_check import ROOT, isolate


def parsed(page):
    match = re.search(r"const DATA = (.*?);\n", page, re.S)
    assert match
    value = json.loads(match[1])
    # Python's set iteration makes ordering of equally scoring region words unstable.
    # The labels' words and every other field still have to agree.
    for region in value["regions"]:
        region["words"].sort()
    return value, page[:match.start(1)] + "__DATA__" + page[match.end(1):]


def main():
    with tempfile.TemporaryDirectory(prefix="turnbook-view-native-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        from turnbook import memory_view as reference
        from turnbook.associative_memory import AssociativeMemoryIndex
        from turnbook.conversation_memory import ConversationMemoryStore
        from turnbook.local_brain import LocalBrainStore
        from turnbook.work_state import WorkState
        full = root / "full.sqlite"
        texts = ["콩이 산책", "콩이 산책", "콩이 산책", "콩이 산책", "서버", "서버",
                 "Did: edited <script>bad()</script> " + "긴 글 🧠 " * 1000]
        with ConversationMemoryStore(full) as store:
            for i, content in enumerate(texts):
                at = f"2026-11-0{i + 1}T10:00:00"
                store.record(dict(turn_id=f"t{i}", client="codex", client_session_id="s",
                                  scope="global", role="assistant" if i == 6 else "user",
                                  content_redacted=content, raw_sha256=f"hash{i}", source_path="p",
                                  happened_at=at, known_at=at, source_ordinal=i))
        with LocalBrainStore(full) as store:
            store.remember(dict(memory_id="memory-one", scope="global", memory_type="FACT",
                                title="기록", content="한글 🧠", effective_at="2026-11-01T00:00:00",
                                known_at="2026-11-01T00:00:00", actor="assistant", tags=[],
                                entities=[], provenance=dict(source_type="test", source_ref="one")))
        with WorkState(full) as work:
            work.change("assign", "C:/fixture", agent="codex:owner", expected_revision=0,
                        objective="work <b>now</b>", assigned_to="codex", task="open")
        with AssociativeMemoryIndex(full) as index:
            index.sync_sources(limit=1000)
        with closing(sqlite3.connect(full)) as db:
            edges = db.execute("SELECT source_engram_id,target_engram_id,relation "
                               "FROM associative_edges LIMIT 4").fetchall()
            for edge, weight in zip(edges, (0.1235, 0.1245, 0.0005, 0.9995)):
                db.execute("UPDATE associative_edges SET weight=? WHERE source_engram_id=? "
                           "AND target_engram_id=? AND relation=?", (weight, *edge))
            db.commit()
        empty = root / "empty.sqlite"
        sqlite3.connect(empty).close()
        legacy = root / "legacy.sqlite"
        with closing(sqlite3.connect(legacy)) as db:
            db.executescript("CREATE TABLE work_items(workspace TEXT,task_id TEXT,revision INTEGER,"
                             "packet TEXT,PRIMARY KEY(workspace,task_id));"
                             "CREATE TABLE conversation_turns(client TEXT,client_session_id TEXT,"
                             "scope TEXT,happened_at TEXT,role TEXT,content_redacted TEXT,"
                             "revision INT);")
            db.execute("INSERT INTO conversation_turns VALUES('old','s','global','2026-01-01',"
                       "'assistant','Did: legacy work',1)")
            db.execute("INSERT INTO work_items VALUES('w','t',1,?)", (json.dumps(dict(
                task="legacy", state="ACTIVE", updated_at="2026-01-01")),))
            db.commit()
        count = 0
        executable = ROOT / "native/core/target/release/turnbook-view.exe"
        for database in (full, legacy, empty):
            before = hashlib.sha256(database.read_bytes()).hexdigest()
            for limit in (0, 2, 4000, -1):
                for with_text in (True, False):
                    expected_path, actual_path = root / "py.html", root / "rs.html"
                    expected = reference.build(database, expected_path, limit=limit,
                                               with_text=with_text, inline_library=False)
                    command = [str(executable), "--db", str(database), "--out", str(actual_path),
                               "--limit", str(limit), "--cdn", "--no-open", "--json"]
                    if not with_text:
                        command.append("--no-text")
                    result = subprocess.run(command, text=True, encoding="utf-8",
                                            capture_output=True, timeout=30, creationflags=getattr(
                                                subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
                    assert result.returncode == 0, result.stderr
                    actual = json.loads(result.stdout)
                    expected.pop("file")
                    actual.pop("file")
                    assert actual == expected
                    py_page, rs_page = (p.read_text(encoding="utf-8") for p in (
                        expected_path, actual_path))
                    assert parsed(py_page) == parsed(rs_page), (database.name, limit, with_text)
                    assert "<script>bad()</script>" not in rs_page
                    if not with_text:
                        assert "콩이" not in rs_page and "work <b>now</b>" not in rs_page
                    count += 1
            assert hashlib.sha256(database.read_bytes()).hexdigest() == before, "viewer wrote DB"
        ranges = json.loads((ROOT / "native/core/assets/unicode-digit-ranges.json").read_text())
        digits = {n for begin, end in ranges for n in range(begin, end + 1)}
        assert all((n in digits) == chr(n).isdigit() for n in range(0x110000))
        for arguments in (["--limit", "not-an-int"], ["--limit"], ["--unknown"]):
            result = subprocess.run([str(executable), *arguments], capture_output=True,
                                    timeout=30)
            assert result.returncode == 2, arguments
        delegated = root / "delegated.html"
        with (mock.patch("turnbook.core.enabled", return_value=True),
              mock.patch("turnbook.install.native", return_value=executable),
              mock.patch("turnbook.mcp_server.configured_db_path", return_value=full)):
            try:
                reference.main(["--cdn", "--no-open", "--out", str(delegated)])
            except SystemExit as error:
                assert error.code == 0
            else:
                raise AssertionError("Python CLI did not delegate to native viewer")
        reference.build(full, root / "reference.html", inline_library=False)
        assert parsed(delegated.read_text(encoding="utf-8")) == parsed(
            (root / "reference.html").read_text(encoding="utf-8"))
        print(f"PASS: {count} viewer exports; graph/timeline/work, page template, no-text "
              "privacy, read-only stores, CLI delegation/errors and all Unicode digits equal")


if __name__ == "__main__":
    main()
