"""DRAFT future byte/twin-sync gate. Never builds a binary or starts a model.

Apply drafts first, then run only after coordinator grants CPU time. Failures exit nonzero.
All product imports are inside main AFTER empty-profile isolation.
"""

from contextlib import contextmanager
from pathlib import Path
from unittest import mock
import argparse
import hashlib
import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile


def isolate(root):
    for name in (
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "TURNBOOK_HOME",
    ):
        target = root / name
        target.mkdir()
        os.environ[name] = str(target)
    for name in (
        "TURNBOOK_FOLDER",
        "TURNBOOK_DB",
        "TURNBOOK_CONFIG",
        "CODEX_HOME",
        "COPILOT_HOME",
        "CLAUDE_CONFIG_DIR",
        "GEMINI_CLI_HOME",
        "PGPASSFILE",
    ):
        os.environ.pop(name, None)
    os.environ["TURNBOOK_CONFIG"] = str(root / "fixture-config.json")
    os.environ["TURNBOOK_DEVICE"] = "synthetic-fixture"
    if os.name == "nt":
        from ctypes import wintypes
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.SetPriorityClass.restype = wintypes.BOOL
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise OSError("could not set BelowNormal")
    else:
        os.nice(10)


class Native:
    """Offline test driver only. Production adapter uses the existing HMAC-authenticated Core."""

    def __init__(self, exe, database, shared):
        self.calls = self.plans = self.successful_plans = 0
        self.child = subprocess.Popen(
            [str(exe), str(database), str(shared)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )

    def alive(self):
        return self.child.poll() is None

    def ask(self, **request):
        self.calls += 1
        is_plan = request["op"] == "sharing_folder_plan"
        self.plans += is_plan
        self.child.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        if not line:
            raise RuntimeError("fixture driver exited")
        answer = json.loads(line)
        self.successful_plans += bool(is_plan and answer.get("ok") is True)
        if answer.get("ok") is not True:
            raise RuntimeError(answer.get("error", "driver error"))
        return answer

    def close(self):
        self.child.stdin.close()
        if self.child.wait(timeout=15) != 0:
            raise AssertionError("fixture driver nonzero exit")
        self.child.stdout.close()


def files_snapshot(root):
    return {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def restore_files(root, snapshot):
    # Never replace root/log itself: the Rust scope holds its directory handle.
    for path in root.rglob("*"):
        if path.is_file() and str(path.relative_to(root)) not in snapshot:
            path.unlink()
    for name, data in snapshot.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def database_snapshot(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        schema = list(
            db.execute("SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name")
        )
        tables = {}
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            quoted = '"' + name.replace('"', '""') + '"'
            tables[name] = sorted(map(tuple, db.execute(f"SELECT * FROM {quoted}")), key=repr)
        # Includes FTS shadow tables, sqlite_sequence, fingerprint, cursor, pending, tombstones.
        return schema, tables


def byte_cases(repo, work, exe, adapter, generated):
    shared, db = work / "shared", work / "fixture.sqlite"
    (shared / "log").mkdir(parents=True)
    db.touch()
    native = Native(exe, db, shared)
    fixture = repo / "tests/fixtures/sharing_folder_cases.json"
    cases = json.loads(fixture.read_text(encoding="utf-8"))
    rng = random.Random(20261105)
    for number in range(generated):
        entries = []
        for ordinal in range(rng.randrange(1, 4)):
            raw = bytes(
                rng.choice([0, 10, 13, 32, 97, 128, 255]) for _ in range(rng.randrange(0, 600))
            )
            entries.append(
                {
                    "source": f"{ordinal}.jsonl",
                    "hex": raw.hex(),
                    "offset": rng.randrange(0, len(raw) + 20),
                }
            )
        cases.append(
            {
                "name": f"generated-{number}",
                "files": entries,
                "budget": rng.choice([0, 1, 2, 63, 4096, 8 << 20]),
            }
        )
    for width in (4095, 4096, 4097):
        original = b"a" * width + b"\n"
        cases.append(
            {
                "name": f"mark-edge-{width}",
                "budget": 8 << 20,
                "files": [
                    {
                        "source": "edge.jsonl",
                        "hex": (original + b"next\n").hex(),
                        "previous_hex": original.hex(),
                        "offset": len(original),
                    }
                ],
            }
        )
    try:
        for bad in (
            {"db": str(work / "other.sqlite"), "root": str(shared)},
            {"db": str(db), "root": str(work)},
        ):
            try:
                native.ask(op="sharing_folder_support", **bad)
            except RuntimeError as error:
                assert str(error) in {"other_store", "other_folder"}
            else:
                raise AssertionError("scope bypass")
        for case in cases:
            restore_files(shared, {})
            manifest = []
            for entry in case["files"]:
                path = shared / "log" / entry["source"]
                path.write_bytes(bytes.fromhex(entry["hex"]))
                offset = entry.get("offset", 0)
                mark = None
                if "previous_hex" in entry:
                    previous = bytes.fromhex(entry["previous_hex"])
                    mark = hashlib.sha256(previous[max(0, offset - 4096) : offset]).hexdigest()
                manifest.append(
                    {"source": entry["source"], "path": str(path), "offset": offset, "mark": mark}
                )
            before = files_snapshot(shared)
            options = {"batch_bytes": case["budget"], "mark_bytes": 4096}
            expected = adapter.reference_plan(manifest, **options)
            actual = adapter.native_plan(native, db, shared, manifest, **options)
            assert actual is not None, (case["name"], "unexpected reference fallback")
            assert actual == expected, (case["name"], actual, expected)
            if "raw" in case:
                assert [c["raw_hex"] for c in actual["chunks"]] == case["raw"], case["name"]
                assert [c["end"] for c in actual["chunks"]] == case["ends"], case["name"]
                assert actual["more"] is case["more"], case["name"]
            assert files_snapshot(shared) == before, (case["name"], "planner wrote files")
        # No arbitrary budget reduction: a default batch/oversized single line falls back whole.
        for raw in (b"a\n" * (3 << 20), b"b" * (9 << 20) + b"\n"):
            path = shared / "log" / "large.jsonl"
            path.write_bytes(raw)
            manifest = [{"source": path.name, "path": str(path), "offset": 0, "mark": None}]
            options = {"batch_bytes": 8 << 20, "mark_bytes": 4096}
            before = files_snapshot(shared)
            assert adapter.native_plan(native, db, shared, manifest, **options) is None
            # Actual production fallback path returns the entire Python reference result.
            assert adapter.reference_plan(manifest, **options)["chunks"][0]["end"] > (4 << 20)
            assert files_snapshot(shared) == before
        # Missing files: native reads refuse, then reference raises the original FileNotFoundError.
        missing = [
            {
                "source": "gone.jsonl",
                "path": str(shared / "log/gone.jsonl"),
                "offset": 0,
                "mark": None,
            }
        ]
        assert (
            adapter.native_plan(native, db, shared, missing, batch_bytes=8, mark_bytes=4096) is None
        )
        try:
            adapter.reference_plan(missing, batch_bytes=8, mark_bytes=4096)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing file error swallowed")
        assert native.successful_plans >= len(cases), "not genuinely exercising Rust"
    finally:
        native.close()
    return len(cases)


def memory(mid, text, supersedes=None):
    return {
        "memory_id": mid,
        "scope": "global",
        "memory_type": "fact",
        "title": text,
        "content": text,
        "effective_at": "2026-11-05T01:00:00.000000",
        "known_at": "2026-11-05T01:00:00.000000",
        "actor": "assistant",
        "tags": [],
        "entities": ["synthetic"],
        "provenance": {"source_type": "test", "source_ref": "fixture"},
        "supersedes_memory_id": supersedes,
    }


def turn(tid, text):
    return {
        "turn_id": tid,
        "client": "codex",
        "client_session_id": "fixture-session",
        "scope": "global",
        "cwd": None,
        "happened_at": "2026-11-05T01:00:00.000000",
        "known_at": "2026-11-05T01:00:00.000000",
        "role": "user",
        "content_redacted": text,
        "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "source_path": "synthetic://sharing-fixture",
        "source_ordinal": 1,
        "redaction_count": 0,
    }


def line(kind, record):
    return (
        json.dumps(
            {
                "kind": kind,
                "device": "fixture",
                "written_at": "2026-11-05T01:00:00.000000",
                "record": record,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    ).encode()


@contextmanager
def inject_fault(sharing, fault):
    """Exception crash analogue; actual process-exit fixture is prepared separately below."""
    if fault == "import":
        from turnbook.conversation_memory import ConversationMemoryStore

        with mock.patch.object(
            ConversationMemoryStore,
            "record",
            side_effect=sqlite3.OperationalError("fixture import fault"),
        ):
            yield
    elif fault == "before_cursor_commit":
        original = sharing._cursor_db

        class BeforeCommit:
            def __init__(self, connection):
                self.connection = connection

            def __getattr__(self, name):
                return getattr(self.connection, name)

            def __enter__(self):
                raise RuntimeError("fixture before cursor commit")

            def __exit__(self, *args):
                return False

        with mock.patch.object(
            sharing, "_cursor_db", side_effect=lambda p: BeforeCommit(original(p))
        ):
            yield
    else:
        yield


def twin_sync(work, exe, adapter):
    from cryptography.fernet import Fernet

    from turnbook import sharing
    from turnbook.associative_memory import AssociativeMemoryIndex
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.local_brain import LocalBrainStore

    shared = work / "shared"
    (shared / "log").mkdir(parents=True)
    pydb, rsdb = work / "py.sqlite", work / "rs.sqlite"
    for store in (ConversationMemoryStore, LocalBrainStore, AssociativeMemoryIndex):
        with store(pydb):
            pass
    with sqlite3.connect(pydb) as left, sqlite3.connect(rsdb) as right:
        left.backup(right)  # store UUID/fingerprint seeds are identical, never normalized later.
    native = Native(exe, rsdb, shared)
    settings = {"core": True}
    original = (
        sharing._new_lines_python
    )  # Integration draft preserves the actual original function.
    passes = 0
    key = Fernet(b"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8=")
    active_key = [None]

    def saved(changes, keep=False):
        if keep:
            for name, value in changes.items():
                settings.setdefault(name, value)
        else:
            settings.update(changes)

    def paired(fault=None):
        nonlocal passes
        snapshot = files_snapshot(shared)
        prior_settings = dict(settings)
        results = []
        plans_before = native.successful_plans
        for database, use_native in ((rsdb, True), (pydb, False)):
            restore_files(shared, snapshot)
            settings.clear()
            settings.update(prior_settings)
            reader = (
                (lambda db, folder: adapter.new_folder_lines(db, folder, sharing, native=native))
                if use_native
                else original
            )
            with (
                mock.patch.object(sharing, "_new_lines", side_effect=reader),
                inject_fault(sharing, fault),
            ):
                try:
                    result = ("ok", sharing.sync(shared, database))
                except (sqlite3.OperationalError, RuntimeError) as error:
                    if fault is None:
                        raise
                    result = (type(error).__name__, str(error))
            results.append((result, files_snapshot(shared), dict(settings)))
        assert results[0] == results[1], (passes, "result/log/config", results)
        assert database_snapshot(pydb) == database_snapshot(rsdb), (passes, "whole SQLite rows")
        if not ((shared / "sealed.json").exists() and active_key[0] is None):
            assert native.successful_plans > plans_before, (passes, "silent Python fallback")
        passes += 1

    try:
        with (
            mock.patch.object(sharing, "_config", side_effect=lambda: dict(settings)),
            mock.patch.object(sharing, "_save", side_effect=saved),
            mock.patch.object(sharing, "_line_key", side_effect=lambda _: active_key[0]),
        ):
            a, b = shared / "log/a.jsonl", shared / "log/b.jsonl"
            a.write_bytes(
                line("memory", memory("b", "after", "a")) + line("turn", turn("t1", "note A"))
            )
            paired()  # unresolved predecessor stored in brain_log_pending
            b.write_bytes(
                line("memory", memory("a", "before")) + line("turn", turn("t1", "conflict"))
            )
            paired()
            next_turn = line("turn", turn("t2", "한글 split bytes"))
            with a.open("ab") as stream:
                stream.write(next_turn[:-5])
            paired()
            with a.open("ab") as stream:
                stream.write(next_turn[-5:])
            paired()
            old = a.read_bytes()
            new = old.replace(b'"turn_id": "t2"', b'"turn_id": "t3"')
            assert len(new) == len(old) and new != old
            a.write_bytes(new)
            paired()
            a.write_bytes(line("turn", turn("t4", "truncated new log")))
            b.unlink()
            paired()
            (shared / "log/c.jsonl").write_bytes(line("turn", turn("t1", "note A")))
            with a.open("ab") as stream:
                stream.write(line("forget", {"turn_ids": ["t1"], "memory_ids": []}))
            paired()
            (shared / "log/c.jsonl").write_bytes(line("turn", turn("t1", "note A")))
            paired()  # tombstone forbids resurrection
            paired()  # idle
            (shared / "sealed.json").write_text('{"check":"synthetic-only"}', encoding="utf-8")
            paired()  # marker/no key: no core call, no cursor movement
            active_key[0] = key
            settings["folder_reread"] = sharing._folder_id(shared)
            # Encrypt ONCE and use exactly the same token bytes for both sides.
            a.write_bytes(
                b"gme1:"
                + key.encrypt(line("turn", turn("sealed", "cipher fixture")).strip())
                + b"\n"
            )
            paired()  # password acquired + reread reset; no random ciphertext normalization
            active_key[0] = None
            (shared / "sealed.json").unlink()
            a.write_bytes(line("turn", turn("fault-import", "import retry")))
            paired("import")
            paired()
            a.write_bytes(line("turn", turn("fault-commit", "cursor crash retry")))
            paired("before_cursor_commit")
            paired()
    finally:
        native.close()
    return passes


def hard_crash_twins(repo, profile, work, exe, adapter):
    """Real subprocess death, including SQLite recovery, then full reference/native retry."""
    from turnbook import sharing
    from turnbook.associative_memory import AssociativeMemoryIndex
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.local_brain import LocalBrainStore

    checks = 0
    for fault, exit_code in (("import", 72), ("before_cursor_commit", 73)):
        case = work / fault
        shared = case / "shared"
        (shared / "log").mkdir(parents=True)
        pydb, rsdb = case / "py.sqlite", case / "rs.sqlite"
        for store in (ConversationMemoryStore, LocalBrainStore, AssociativeMemoryIndex):
            with store(pydb):
                pass
        with sqlite3.connect(pydb) as left, sqlite3.connect(rsdb) as right:
            left.backup(right)
        (shared / "log/a.jsonl").write_bytes(line("turn", turn("hard-crash", "resume fixture")))
        before = files_snapshot(shared)
        for side, database in (("python", pydb), ("native", rsdb)):
            restore_files(shared, before)
            command = [
                sys.executable,
                str(repo / "research/sharing_folder_crash_fixture.py"),
                "--repo",
                str(repo),
                "--profile",
                str(profile),
                "--db",
                str(database),
                "--shared",
                str(shared),
                "--exe",
                str(exe),
                "--side",
                side,
                "--fault",
                fault,
            ]
            done = subprocess.run(
                command,
                capture_output=True,
                timeout=60,
                env=dict(os.environ),
                creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            )
            assert done.returncode == exit_code, (fault, side, done.returncode, done.stderr)
            assert files_snapshot(shared) == before
        assert database_snapshot(pydb) == database_snapshot(rsdb), (
            fault,
            "state after process exit",
        )
        with sqlite3.connect(pydb) as db:
            assert not db.execute("SELECT * FROM brain_log_cursor").fetchall()
        original = sharing._new_lines_python
        native = Native(exe, rsdb, shared)
        try:
            with mock.patch.object(sharing, "_config", return_value={"core": True}):
                with mock.patch.object(sharing, "_new_lines", side_effect=original):
                    expected = sharing.sync(shared, pydb)
                with mock.patch.object(
                    sharing,
                    "_new_lines",
                    side_effect=lambda db, root: adapter.new_folder_lines(
                        db, root, sharing, native=native
                    ),
                ):
                    actual = sharing.sync(shared, rsdb)
            assert expected == actual, (fault, "retry counters")
            assert native.successful_plans > 0, "hard-crash retry silently fell back"
            assert database_snapshot(pydb) == database_snapshot(rsdb), (fault, "retry whole rows")
            assert files_snapshot(shared) == before
        finally:
            native.close()
        checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", type=Path, required=True, help="already-built offline example binary"
    )
    parser.add_argument("--generated", type=int, default=128)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "pyproject.toml").is_file():
        raise SystemExit(
            "Apply drafts to an authorized checkout first; this ignored draft is not a gate."
        )
    if os.name == "nt":
        raise SystemExit(
            "Windows native scope intentionally disabled: atomic authority unproven; "
            "use the service policy/identity fixtures, not a successful native parity claim."
        )
    if args.generated < 0 or not args.exe.is_file():
        raise SystemExit("nonnegative generator count and existing binary required")
    with tempfile.TemporaryDirectory(prefix="rust-sharing-folder-") as folder:
        root = Path(folder)
        isolate(root)
        sys.path.insert(0, str(repo / "src"))
        from turnbook import sharing_folder

        for name in ("bytes", "twins", "faults"):
            (root / name).mkdir()
        count = byte_cases(repo, root / "bytes", args.exe.resolve(), sharing_folder, args.generated)
        passes = twin_sync(root / "twins", args.exe.resolve(), sharing_folder)
        crashes = hard_crash_twins(repo, root, root / "faults", args.exe.resolve(), sharing_folder)
        print(
            f"byte plans: {count}; twin sync passes: {passes}; hard crashes: {crashes}; "
            "exact all-table/log comparison OK"
        )


if __name__ == "__main__":
    main()
