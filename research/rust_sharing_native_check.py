"""Independent model-free comparisons for the native folder engine and Fernet wire format.

Never builds, loads a model, or reads an application profile. A difference exits nonzero.
This gate does not claim that the still-Python supervisor has been removed.
"""
from contextlib import closing
from pathlib import Path
from unittest import mock
import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def isolate(root):
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME",
                 "XDG_DATA_HOME", "TURNBOOK_HOME"):
        path = root / name
        path.mkdir()
        os.environ[name] = str(path)
    for name in ("CODEX_HOME", "COPILOT_HOME", "CLAUDE_CONFIG_DIR", "GEMINI_CLI_HOME",
                 "TURNBOOK_CONFIG", "TURNBOOK_FOLDER", "TURNBOOK_DB", "TURNBOOK_RUNTIME",
                 "GRAPH_MIND_HOME", "GRAPH_MIND_CONFIG", "GRAPH_MIND_FOLDER", "GRAPH_MIND_DB"):
        os.environ.pop(name, None)
    for name in list(os.environ):
        if name.startswith("PG"):
            os.environ.pop(name, None)
    os.environ["TURNBOOK_DEVICE"] = "DESK 한글 ß"
    if os.name == "nt":
        from ctypes import wintypes
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.SetPriorityClass.restype = wintypes.BOOL
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise OSError("BelowNormal required")
    else:
        os.nice(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=ROOT / "native/core/target/release/examples"
                        / ("sharing_native.exe" if os.name == "nt" else "sharing_native"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="turnbook-stage4-native-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        from turnbook import forget, sharing
        from turnbook.conversation_memory import ConversationMemoryStore
        from turnbook.local_brain import LocalBrainStore

        calls = 0

        def native(**request):
            nonlocal calls
            calls += 1
            run = subprocess.run([str(args.exe)], input=json.dumps(request, ensure_ascii=False)
                                 + "\n", text=True, encoding="utf-8", capture_output=True,
                                 timeout=60, creationflags=getattr(
                                     subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            assert run.returncode == 0, (run.returncode, run.stderr)
            result = json.loads(run.stdout)
            assert result["ok"], result
            return result["result"]

        for password in ("secret", "한글 암호 🧠", ""):
            fernet = sharing._fernet(password)
            for size in (0, 1, 15, 16, 17, 255, 1024):
                plain = ("한글 é 🧠\n" * 200).encode()[:size].decode("utf-8", "replace")
                iv = bytes(range(16))
                for stamp in (0, 1794190000):
                    expected = fernet._encrypt_from_parts(plain.encode(), stamp, iv).decode()
                    actual = native(op="seal", password=password, plain=plain,
                                    time=stamp, iv=iv.hex())
                    assert actual == expected, "Fernet token bytes differ"
                    sealed = sharing.SEALED + expected
                    assert native(op="open", password=password, line=sealed) == plain
                    assert native(op="open", password=password + "wrong", line=sealed) is None
                    bad = bytearray(sealed.encode())
                    bad[15] = ord("A") if bad[15] != ord("A") else ord("B")
                    assert native(op="open", password=password, line=bad.decode()) is None
            for line in ("plain", "gme1:", "gme1:broken", "gme1:☃"):
                assert native(op="open", password=password, line=line, hub=True) is None
            assert native(op="open", password=password, line="plain", hub=False) == "plain"
        for record in ({"z": "한글 🧠<script>", "a": [1e-7, 1e20, -0.0, 1.0, {"x": "\n"}]},
                       {"turn_ids": ["ascii", "한글", "é🧠"], "memory_ids": ["quoted\"id"]}):
            stamp = "2026-11-09T01:02:03.456789"
            with mock.patch.object(sharing, "datetime") as clock:
                clock.now.return_value.isoformat.return_value = stamp
                expected = sharing._lines([("turn", record)])[0]
            assert native(op="envelope", kind="turn", record=record, written_at=stamp) == expected
        ids = {"turn_ids": ["a", "한글", "é🧠", 'a"b'], "memory_ids": ["x"]}
        assert native(op="keys", ids=ids) == forget._keys(ids)

        def snapshot(path):
            with closing(sqlite3.connect(path)) as db:
                names = [r[0] for r in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
                return {name: db.execute('SELECT * FROM "' + name + '"').fetchall()
                        for name in names}

        seed = root / "seed.sqlite"
        with LocalBrainStore(seed), ConversationMemoryStore(seed):
            pass
        for side in ("python", "rust"):
            with closing(sqlite3.connect(seed)) as db, closing(
                    sqlite3.connect(root / f"{side}.sqlite")) as out:
                db.backup(out)

        shared = root / "shared"
        (shared / "log").mkdir(parents=True)
        cases = [b"", b"incomplete", b"a\n", b"a\r\nb\r\n", b"bad\xff\n\xe2\x82",
                 "한글\u2028다음\x1c끝\n".encode(), b" \n \r\n\n", b"x" * 4097 + b"\nlast"]
        for raw in cases:
            (shared / "log/a.jsonl").write_bytes(raw)
            for budget in (1, 4096, 8 << 20):
                expected_db = root / "read-python.sqlite"
                actual_db = root / "read-rust.sqlite"
                for p in (expected_db, actual_db):
                    p.unlink(missing_ok=True)
                db = sharing._cursor_db(expected_db)
                try:
                    with mock.patch.object(sharing, "BATCH_BYTES", budget):
                        expected = sharing._new_lines_python(db, shared)
                finally:
                    db.close()
                actual = native(op="read", shared=str(shared), db=str(actual_db), budget=budget)
                assert json.loads(json.dumps(expected)) == actual, (
                    raw[:30], budget, expected, actual)
                assert snapshot(expected_db) == snapshot(actual_db)

        def memory(mid, content, supersedes=None, **extra):
            return dict(memory_id=mid, content=content, title=content, actor="user",
                        scope="global", memory_type="fact", tags=[" a ", "a"], entities=[],
                        provenance={"source_type": "test", "source_ref": "fixture"},
                        effective_at="2026-01-01T00:00:00", known_at="2026-01-01T00:00:00",
                        supersedes_memory_id=supersedes, **extra)

        def turn(tid, content, **extra):
            return dict(turn_id=tid, client="codex", client_session_id="s", scope="global",
                        role="user", content_redacted=content,
                        raw_sha256=hashlib.sha256(content.encode()).hexdigest(), source_path="p",
                        happened_at="2026-01-01T00:00:00", known_at="2026-01-01T00:00:00",
                        source_ordinal=1, **extra)

        # Both sides receive the exact same sealed/randomized bytes; compare all SQLite rows.
        for p in (shared / "log").iterdir():
            p.unlink()
        (shared / "log/a.jsonl").write_text("", encoding="utf-8")
        passes = [
            [("memory", memory("replacement", "부산", "original")),
             ("memory", memory("original", "서울")), ("turn", turn("t1", "콩이랑 산책"))],
            [("memory", memory("profile", "profile", attributes={"from_turns": ["t1"]},
                               importance=0.9, confidence=0.4, modality="code"))],
            [("turn", turn("t1", "콩이랑 산책")), ("turn", turn("t1", "collision")),
             ("memory", memory("orphan", "waiting", "not-here"))],
            [("forget", {"turn_ids": ["t1"], "memory_ids": ["not-here"]})],
            [("turn", turn("t1", "콩이랑 산책")), ("memory", memory("not-here", "forgotten"))],
        ]
        pydb, rsdb = root / "python.sqlite", root / "rust.sqlite"
        for index, records in enumerate(passes):
            with (shared / "log/a.jsonl").open("ab") as f:
                for kind, record in records:
                    f.write((json.dumps(dict(kind=kind, record=record,
                                             written_at=f"2026-01-0{index+1}T00:00:00"),
                                        sort_keys=True, ensure_ascii=False) + "\n").encode())
            backup = (shared / "log/a.jsonl").read_bytes()
            expected = sharing.sync(shared, pydb)
            expected_log = (shared / "log/a.jsonl").read_bytes()
            (shared / "log/a.jsonl").write_bytes(backup)
            actual = native(op="sync", shared=str(shared), db=str(rsdb))
            assert actual == expected, (index, expected, actual)
            assert (shared / "log/a.jsonl").read_bytes() == expected_log
            left, right = snapshot(pydb), snapshot(rsdb)
            assert left == right, (index, {k: (left.get(k), right.get(k)) for k in left.keys()
                                         | right.keys() if left.get(k) != right.get(k)})

        # Same queued lines and same random inputs yield identical file bytes, including CRLF.
        import base64
        password = "folder 密碼 🧠"
        sharing._save({"folder_keys": {str(shared.resolve()): password}})
        own = shared / "log" / (sharing.log_name() + ".jsonl")
        for prefix in (b"", b"torn", b"complete\r\n"):
            own.write_bytes(prefix)
            lines = [sharing._lines([("turn", turn("sealed-write", "암호화된 줄"))])[0]]
            assert native(op="send", shared=str(shared), lines=lines) == 1
            actual_bytes = own.read_bytes()
            token = actual_bytes.splitlines()[-1].decode()[len(sharing.SEALED):]
            decoded = base64.urlsafe_b64decode(token)
            stamp, iv = int.from_bytes(decoded[1:9], "big"), decoded[9:25]
            assert sharing._fernet(password).decrypt(token.encode()).decode() == lines[0]
            own.write_bytes(prefix)
            key = sharing._fernet(password)
            with mock.patch.object(key, "encrypt", side_effect=lambda data:
                                   key._encrypt_from_parts(data, stamp, iv)):
                assert sharing._folder_append(shared, lines) == 1
            assert own.read_bytes() == actual_bytes
        # Marker with no key must not consume even a byte or initialize the memory tables.
        (shared / "sealed.json").write_text("{}", encoding="utf-8")
        sharing._save({"folder_keys": {}})
        db = sharing._cursor_db(root / "no-key-python.sqlite")
        try:
            expected = sharing._new_lines_python(db, shared)
        finally:
            db.close()
        assert native(op="read", shared=str(shared), db=str(root / "no-key-rust.sqlite")) == \
            json.loads(json.dumps(expected))
        assert snapshot(root / "no-key-python.sqlite") == snapshot(root / "no-key-rust.sqlite")

        # Sealed rows from another PC are imported with the same cursors/FTS bytes.
        sharing._save({"folder_keys": {str(shared.resolve()): password}})
        for p in (shared / "log").iterdir():
            p.unlink()
        sharing.append(shared, "turn", turn("sealed-pull", "다른 PC에서 저장한 줄"))
        assert native(op="sync", shared=str(shared), db=str(rsdb)) == sharing.sync(shared, pydb)
        assert snapshot(pydb) == snapshot(rsdb)

        # Crash at the cursor commit: rows already imported must survive, and retry is idempotent.
        sharing.append(shared, "turn", turn("commit-crash", "commit failure retry"))
        for p in (pydb, rsdb):
            with closing(sqlite3.connect(p)) as db:
                db.execute("CREATE TRIGGER fail_cursor BEFORE INSERT ON brain_log_cursor "
                           "BEGIN SELECT RAISE(ABORT,'cursor crash'); END")
        try:
            sharing.sync(shared, pydb)
        except sqlite3.DatabaseError:
            pass
        else:
            raise AssertionError("reference cursor fault did not run")
        run = subprocess.run([str(args.exe)], input=json.dumps(
            dict(op="sync", shared=str(shared), db=str(rsdb))) + "\n", text=True,
            encoding="utf-8", capture_output=True, timeout=60)
        assert run.returncode == 0 and not json.loads(run.stdout)["ok"]
        assert snapshot(pydb) == snapshot(rsdb)
        for p in (pydb, rsdb):
            with closing(sqlite3.connect(p)) as db:
                db.execute("DROP TRIGGER fail_cursor")
        assert native(op="sync", shared=str(shared), db=str(rsdb)) == sharing.sync(shared, pydb)
        assert snapshot(pydb) == snapshot(rsdb)

        # A received tombstone also removes a derived memory from the queue and its own staging.
        sharing.append_many(shared, [
            ("turn", turn("staged", "sensitive staging copy")),
            ("memory", memory("derived", "derived copy", attributes={"from_turns": ["staged"]}))])
        assert native(op="sync", shared=str(shared), db=str(rsdb)) == sharing.sync(shared, pydb)
        queued = sharing._outbox()
        queued.write_text(sharing._lines([("memory", memory("derived", "queued copy"))])[0]
                          + "\n", encoding="utf-8")
        staged = Path(os.environ["TURNBOOK_HOME"]) / "hooks/codex/fixture.jsonl"
        staged.parent.mkdir(parents=True)
        staged.write_text(json.dumps({"content": "sensitive staging copy"}) + "\n",
                          encoding="utf-8")
        # Write the remote notice without flushing this PC's deliberately offline queue.
        with (shared / "log/a.jsonl").open("ab") as f:
            notice = sharing._lines([("forget", {"turn_ids": ["staged"], "memory_ids": []})])
            f.write((sharing._seal(shared, notice)[0] + "\n").encode())
        originals = {p: p.read_bytes() for p in [queued, staged, *(shared / "log").iterdir()]}
        expected = sharing.sync(shared, pydb)
        expected_files = {p: p.read_bytes() for p in originals}
        for p, data in originals.items():
            p.write_bytes(data)
        assert native(op="sync", shared=str(shared), db=str(rsdb)) == expected
        assert {p: p.read_bytes() for p in originals} == expected_files
        assert snapshot(pydb) == snapshot(rsdb)
        assert "onnxruntime" not in sys.modules, "model-free gate imported onnxruntime"
        print(f"PASS: {calls} native calls; Fernet/envelope bytes, byte read plans, "
              f"{len(passes)} full sync snapshots and scrubbed logs equal; no model loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
