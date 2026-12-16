"""Compare Python run_forever and native scheduled passes on disposable sources.

All tables (including FTS shadows), cursors and artifacts must agree after each
pass. --vectors also compares cache keys and exact float32 row bytes through the
existing Python core-client path, sharing one native model between both writers.
"""

from datetime import datetime
from functools import partial
from pathlib import Path
from unittest import mock
import json
import os
import sqlite3
import sys
import time

from rust_watchers_check import PROFILE, ROOT, Native, tables
import rust_watchers_check as watchers

from turnbook import associative_memory, documents
from turnbook.associative_memory import AssociativeMemoryIndex
from turnbook.automatic_capture import AutomaticCaptureService, make_config
from turnbook.brain_service import BrainService
from turnbook.capture_companion import handle as companion_handle
from turnbook.coding_memory import CodingMemoryStore
from turnbook.conversation_memory import ConversationMemoryStore
from turnbook.local_brain import LocalBrainStore

RUNTIME = {Path(n) for n in ("service.lock", "service.pid", "capture.lock")}


def snapshot(state):
    return {
        p.relative_to(state): p.read_bytes()
        for p in state.rglob("*")
        if p.is_file() and p.relative_to(state) not in RUNTIME
    }


def restore(state, before):
    assert PROFILE in state.resolve().parents
    for relative in snapshot(state):
        (state / relative).unlink()
    for relative, data in before.items():
        target = state / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def jsonl(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clocked(now):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(now)

    return Clock


def status(value):
    return {k: v for k, v in value.items() if k not in ("seconds", "pid", "config_db")}


def cache(path):
    meta = json.loads((path / "index.json").read_text(encoding="utf-8"))
    blob = path / meta.pop("blob")
    return meta, blob.read_bytes()


def main():
    fixture = PROFILE / "fixtures"
    state, workspace, docs = (fixture / n for n in ("state", "workspace", "docs"))
    for p in (state, workspace, docs):
        p.mkdir(parents=True)
    db, rsdb = fixture / "python.sqlite", fixture / "native.sqlite"
    with (
        CodingMemoryStore(db),
        ConversationMemoryStore(db),
        LocalBrainStore(db),
        AssociativeMemoryIndex(db),
    ):
        pass
    with sqlite3.connect(db) as py, sqlite3.connect(rsdb) as rs:
        py.backup(rs)
    config = make_config(
        workspace=workspace,
        project_id="project:test",
        session_id="capture:test",
        sessions_root=fixture / "codex",
        db_path=db,
        poll_seconds=1,
    )
    config["code_workspaces"][0]["state_dir"] = str(state / "code")
    config["document_encoding"] = "utf-8"
    for name, key in (
        ("claude", "claude_projects_root"),
        ("cowork", "claude_cowork_root"),
        ("opencode", "opencode_root"),
        ("copilot", "copilot_root"),
        ("cursor", "cursor_root"),
        ("hooks", "hooks_root"),
    ):
        config[key] = str(fixture / name)
    documents.set_folders([str(docs)])
    files = {
        "codex": fixture / "codex/rollout.jsonl",
        "claude": fixture / "claude/project/session.jsonl",
        "cowork": fixture / "cowork/session/.claude/projects/project/session.jsonl",
        "opencode": fixture / "opencode/session.jsonl",
        "copilot": fixture / "copilot/session/events.jsonl",
        "cursor": fixture / "cursor/project/agent-transcripts/session.jsonl",
        "gemini": fixture / "hooks/gemini-cli/session.jsonl",
        "other-hook": fixture / "hooks/custom-client/session.jsonl",
    }
    jsonl(files["codex"], {"type": "session_meta", "payload": {"id": "s", "cwd": str(workspace)}})
    jsonl(files["copilot"], {"type": "session.start", "data": {"context": {"cwd": str(workspace)}}})
    for name in ("claude", "cowork", "opencode", "gemini", "other-hook"):
        jsonl(files[name], {"type": "summary", "sessionId": "s", "cwd": str(workspace)})
    jsonl(files["cursor"], {"role": "system"})
    (workspace / "app.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    (docs / "spec.md").write_text("# Capture\nFirst specification.\n", encoding="utf-8")
    os.utime(docs / "spec.md", ns=(1793853673447750500, 1793853673447750500))
    tick = [0]
    clocks = [0, 5, 60, 120, 121, 180, 185, 240, 300, 360, 365, 366, 367, 400, 405, 480, 481, 482]
    cursor_backup = [None]

    def now():
        return f"2026-11-05T12:{tick[0]:02d}:00.000000"

    service = AutomaticCaptureService(config, state_dir=state, now=now)
    companion_service = AutomaticCaptureService({**config, "db_path": str(rsdb)}, state_dir=state)
    companion = BrainService(rsdb)
    companion.capture_companion = partial(companion_handle, companion_service)
    with mock.patch.object(companion, "refresh", return_value=None):
        companion.start()
    vector_mode = "--vectors" in sys.argv
    model_args = {}
    if vector_mode:
        import onnxruntime

        from turnbook.local_embedder import (
            LocalEmbedder,
            chosen_model,
            default_embedder,
            model_paths,
        )
        from turnbook.warmup import warm_turns

        model = chosen_model()
        tokenizer, graph = model_paths(model)
        model_args = {"model": model, "tokenizer": tokenizer, "onnx": graph}
        capi = Path(onnxruntime.__file__).parent / "capi"
        library = (
            "onnxruntime.dll"
            if os.name == "nt"
            else next(p.name for p in capi.iterdir() if p.name.startswith("libonnxruntime"))
        )
        os.environ["ORT_DYLIB_PATH"] = str(capi / library)
    exe = (
        ROOT
        / "native/core/target/release/examples"
        / ("capture_loop.exe" if os.name == "nt" else "capture_loop")
    )
    with mock.patch.object(watchers, "EXE", exe):
        native = Native(args=["--utc-offset", str(time.localtime().tm_gmtoff)])
    row_count = 0
    original = service.run_once
    py_embedder = None

    def compare_pass(*, capture_code):
        nonlocal row_count
        before = snapshot(state)
        sources = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files.values() if p.exists()}
        plan = native.ask(
            op="loop_pass",
            config={**config, "db_path": str(rsdb)},
            state_dir=str(state),
            now=now(),
            clock=clocks[tick[0]],
            epoch_now=time.time(),
        )["plan"]
        assert plan["capture_code"] == capture_code, "code scheduling differs"
        actual, after = plan["result"], snapshot(state)
        actual_sources = {p: p.read_bytes() for p in files.values() if p.exists()}
        restore(state, before)
        for p, (data, mtime) in sources.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            os.utime(p, ns=(mtime, mtime))
        with mock.patch.object(associative_memory, "datetime", clocked(now())):
            expected = original(capture_code=capture_code)
        assert status(actual) == status(expected), (tick[0], status(actual), status(expected))
        with sqlite3.connect(rsdb) as rs, sqlite3.connect(db) as py:
            actual_rows, expected_rows = tables(rs), tables(py)
        assert actual_rows.keys() == expected_rows.keys(), (
            actual_rows.keys(),
            expected_rows.keys(),
        )
        for name, rows in expected_rows.items():
            assert actual_rows[name] == rows, (tick[0], name, actual_rows[name], rows)
            row_count += len(rows)
        assert actual_sources == {p: p.read_bytes() for p in files.values() if p.exists()}
        expected_files = snapshot(state)
        assert after.keys() == expected_files.keys(), (after.keys(), expected_files.keys())
        for name, data in after.items():
            if name.suffix == ".json":
                left, right = json.loads(data), json.loads(expected_files[name])
                if name.name == "status.json":
                    left, right = status(left), status(right)
                assert left == right, (tick[0], name, left, right)
            else:
                assert data == expected_files[name], (tick[0], name)
        print(
            f"loop pass {tick[0]}: tables/cursors/status/artifacts equal; code_due={capture_code}",
            flush=True,
        )
        return expected

    def warm(limit=None):
        actual = native.ask(op="warm", db=str(rsdb), **model_args)["plan"]["count"]
        expected = warm_turns(db, embedder=py_embedder)
        assert actual == expected, (actual, expected)
        assert cache(py_embedder.cache.dir) == cache(rs_cache), "vector cache bytes/keys differ"
        print(f"warm pass {tick[0]}: {actual} new vectors, keys/float32 bytes equal", flush=True)
        return expected

    def advance(_seconds):
        tick[0] += 1
        step = tick[0]
        if step == 13:
            cursor = state / "claude-code-session-cursor.json"
            cursor_backup[0] = cursor.read_bytes()
            cursor.write_text('{"capture_version":"unsupported"}', encoding="utf-8")
        if step == 14:
            restored = json.loads(cursor_backup[0])
            restored["cleanup"] = 0
            (state / "claude-code-session-cursor.json").write_text(
                json.dumps(restored), encoding="utf-8"
            )
            codex_cursor = state / "codex-session-cursor.json"
            old = json.loads(codex_cursor.read_text(encoding="utf-8"))
            old["cleanup"] = 0
            codex_cursor.write_text(json.dumps(old), encoding="utf-8")
        if step == 7:
            with files["codex"].open("ab") as handle:
                handle.write(b"}\n")
        if step in (1, 3, 7, 10):
            for role in ("user", "assistant"):
                text = f"fixture {step} {role}: 한글 <private>숨김</private> visible"
                if step == 10:
                    text += " e\u0301 İ ı ſ K \u200d paſsword: sensitive"
                jsonl(
                    files["codex"],
                    {
                        "type": "response_item",
                        "timestamp": now(),
                        "compat_fixture": float("nan") if step == 10 else 0,
                        "payload": {
                            "type": "message",
                            "role": role,
                            "content": [{"type": "text", "text": text}],
                        },
                    },
                )
                jsonl(
                    files["copilot"],
                    {
                        "type": role + ".message",
                        "id": f"{step}-{role}",
                        "timestamp": now(),
                        "data": {"content": text, "transformedContent": "ignore"},
                    },
                )
                for name in ("claude", "cowork", "opencode", "gemini", "other-hook"):
                    jsonl(
                        files[name],
                        {
                            "type": role,
                            "uuid": f"{step}-{role}",
                            "sessionId": "s",
                            "timestamp": now(),
                            "cwd": str(workspace),
                            "message": {"content": text},
                        },
                    )
                jsonl(
                    files["cursor"],
                    {"role": role, "message": {"content": [{"type": "text", "text": text}]}},
                )
            (workspace / "app.py").write_text(
                f"def value():\n    return {step}\n", encoding="utf-8"
            )
            if step == 10:
                with (workspace / "app.py").open("a", encoding="utf-8") as out:
                    out.write("# e\u0301 Unicode comment\n")
                (docs / "unicode.md").write_text(
                    "# e\u0301\npaſsword: sensitive\n", encoding="utf-8"
                )
                with files["codex"].open("a", encoding="utf-8") as out:
                    out.write(
                        json.dumps(
                            {
                                "type": "response_item",
                                "payload": {
                                    "type": "message",
                                    "role": "user",
                                    "content": [{"type": "text", "text": "surrogate\ud800"}],
                                },
                            }
                        )
                        + "\n"
                    )
            (docs / "spec.md").write_text(
                f"# Capture\nSpecification revision {step}.\n", encoding="utf-8"
            )
        if step == 2:
            (workspace / "added.rs").write_text("fn main() {}\n", encoding="utf-8")
            (docs / "second.txt").write_text("Document second.\n", encoding="utf-8")
        if step == 4:
            (workspace / "added.rs").unlink()
            (docs / "second.txt").unlink()
        if step == 5:
            jsonl(files["codex"], *({"type": "unknown", "x": n} for n in range(2005)))
        if step == 6:
            with files["codex"].open("ab") as handle:
                handle.write(b'{"type":"unknown"')
        if step == 8:
            for name in ("opencode", "gemini", "other-hook"):
                os.utime(files[name], (1, 1))
        if step == 9:
            jsonl(
                files["codex"],
                {
                    "type": "response_item",
                    "timestamp": now(),
                    "payload": {
                        "type": "function_call",
                        "name": "mcp__turnbook__brain_forget",
                        "arguments": "{}",
                    },
                },
            )
            jsonl(
                files["claude"],
                {
                    "type": "assistant",
                    "sessionId": "s",
                    "timestamp": now(),
                    "message": {
                        "content": [{"type": "tool_use", "name": "brain_forget", "input": {}}]
                    },
                },
            )

    try:
        import fasteners

        path = PROFILE / "cross-language.lock"
        lock = fasteners.InterProcessLock(str(path))
        with lock:
            assert not native.ask(op="hold_lock", path=str(path))["plan"]["acquired"]
        assert native.ask(op="hold_lock", path=str(path))["plan"]["acquired"]
        assert not lock.acquire(blocking=False)
        native.ask(op="release_lock", path=str(path))
        assert lock.acquire(blocking=False)
        lock.release()
        print("native/Python locks exclude each other in both directions", flush=True)
        if vector_mode:

            class Model:
                def alive(self):
                    return True

                def embed(self, texts, query=False):
                    return native.ask(op="embed", texts=list(texts), **model_args)["plan"][
                        "vectors"
                    ]

            LocalEmbedder.CORE = Model()
            py_embedder = default_embedder(db, model=model)
            py_embedder.verify = lambda _texts: False  # fresh cache; avoid a second model
            rs_cache = default_embedder(rsdb, model=model).cache.dir
            service.embed_new_turns = warm
        else:
            service.embed_new_turns = lambda: 0
        service.run_once = compare_pass
        with (
            mock.patch("time.monotonic", side_effect=lambda: clocks[tick[0]]),
            mock.patch("time.sleep", side_effect=advance),
        ):
            service.run_forever(max_iterations=len(clocks))
        assert tick[0] == len(clocks) - 1
        if vector_mode:
            assert cache(py_embedder.cache.dir) == cache(rs_cache)
            print(f"vector cache: {len(py_embedder.cache)} exact float32 rows equal", flush=True)
        print(f"loop: {len(clocks)} passes, {row_count} complete table rows equal", flush=True)
    finally:
        if vector_mode:
            LocalEmbedder.CORE = None
        native.close()
        companion.listener.close()


if __name__ == "__main__":
    main()
