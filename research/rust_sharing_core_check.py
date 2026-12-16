"""Compare the product's startup-bound native sharing controller with Python, without models."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import subprocess
import sys
import tempfile

from rust_sharing_native_check import ROOT, isolate


def main():
    with tempfile.TemporaryDirectory(prefix="turnbook-sharing-core-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        from turnbook import forget, sharing
        from turnbook.conversation_memory import ConversationMemoryStore
        from turnbook.local_brain import LocalBrainStore
        shared, pyshared = root / "shared", root / "python-shared"
        pydb, rsdb = (root / f"{n}.sqlite" for n in ("python", "rust"))
        for db in (pydb, rsdb):
            with ConversationMemoryStore(db), LocalBrainStore(db):
                pass
        config = root / "startup.json"
        config.write_text(json.dumps(dict(db_path=str(rsdb), memory_folder=str(shared))))
        exe = ROOT / "native/core/target/release/examples/sharing_core.exe"
        process = subprocess.Popen([str(exe), str(config)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8",
                                   creationflags=getattr(
                                       subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        calls = 0

        def call(action, ok=True, **values):
            nonlocal calls
            calls += 1
            line = json.dumps(dict(action=action, **values), ensure_ascii=False)
            process.stdin.write(line + "\n")
            process.stdin.flush()
            answer = json.loads(process.stdout.readline())
            assert answer["ok"] is ok, answer
            return answer.get("result", answer.get("error"))

        def snapshot(db, cursors=True):
            with closing(sqlite3.connect(db)) as conn:
                return {name: conn.execute(f'SELECT * FROM "{name}" ORDER BY 1').fetchall()
                        for name in ("local_brain_memories", "local_brain_memory_profiles",
                                     "forgotten_ids", "brain_log_cursor", "brain_log_pending")
                        if (cursors or name != "brain_log_cursor") and conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone()}

        try:
            assert call("support")["native_sharing"] == 1
            assert call("pull", ok=False, db=str(pydb)) == "other_store"
            # An untrusted request cannot redirect the startup-bound destination.
            at = "2026-11-09T01:00:00"
            memory = dict(memory_id="m1", scope="global", memory_type="FACT", title="서울",
                          content="서울에 산다", effective_at=at, known_at=at, actor="assistant",
                          tags=[], entities=[],
                          provenance=dict(source_type="test", source_ref="one"),
                          supersedes_memory_id=None)
            call("publish", kind="memory", record=memory, now=at, shared=str(root / "untrusted"))
            assert not (root / "untrusted").exists()
            log = shared / "log" / f"{sharing.log_name()}.jsonl"
            expected = json.dumps(dict(kind="memory", device=sharing.device_name(), written_at=at,
                                       record=memory), ensure_ascii=False, sort_keys=True) + "\n"
            assert log.read_text(encoding="utf-8") == expected
            pylog = pyshared / "log" / log.name
            pylog.parent.mkdir(parents=True)
            pylog.write_bytes(log.read_bytes())
            assert call("pull") == sharing.sync(pyshared, pydb)
            assert snapshot(pydb) == snapshot(rsdb)
            assert call("pull") == sharing.sync(pyshared, pydb)
            assert snapshot(pydb) == snapshot(rsdb)
            # Compare local deletion, propagated tombstones and durable retry results.
            ids = dict(turn_ids=[], memory_ids=["m1"])
            expected = forget.forget_ids(ids, pydb, pyshared)
            actual = call("forget", ids=ids)
            assert actual == expected and list(actual) == list(expected)
            assert snapshot(pydb) == snapshot(rsdb)
            assert call("retry", wait=True) == forget.retry_deletions(rsdb, wait=True)
            assert call("pull") == sharing.sync(pyshared, pydb)
            assert snapshot(pydb, False) == snapshot(rsdb, False)
            empty_ids = dict(turn_ids=[], memory_ids=[])
            expected = forget.forget_ids(empty_ids, pydb, pyshared)
            actual = call("forget", ids=empty_ids)
            assert actual == expected and list(actual) == list(expected)
            def notices(path):
                out = []
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        record = json.loads(line)
                        record.pop("written_at")  # generated wall clock only
                        out.append(record)
                return out
            assert notices(log) == notices(pylog)
        finally:
            process.stdin.close()
            process.wait(timeout=30)
            assert process.returncode == 0, process.stderr.read()
        print(f"PASS: {calls} product sharing controls; envelope, imports, cursors, "
              "forget and retry equal")


if __name__ == "__main__":
    main()
