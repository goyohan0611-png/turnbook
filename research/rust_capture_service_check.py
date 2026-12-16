"""Exercise the authenticated native loop, lock, priority and real cache writer."""

from pathlib import Path
from unittest import mock
import json
import os
import sqlite3
import subprocess
import sys
import time

from rust_capture_loop_check import cache, clocked, restore, snapshot, status
from rust_watchers_check import PROFILE, ROOT, tables

from turnbook import associative_memory
from turnbook.associative_memory import AssociativeMemoryIndex
from turnbook.automatic_capture import AutomaticCaptureService, make_config
from turnbook.coding_memory import CodingMemoryStore
from turnbook.conversation_memory import ConversationMemoryStore
from turnbook.core import Core
from turnbook.local_brain import LocalBrainStore
from turnbook.local_embedder import LocalEmbedder, chosen_model, default_embedder, model_paths
from turnbook.paths import turnbook_home


def main():
    import fasteners
    import onnxruntime
    import psutil

    fixture = PROFILE / "service-fixture"
    fixture.mkdir()
    pydb, rsdb = (fixture / n for n in ("py.sqlite", "rs.sqlite"))
    with (
        ConversationMemoryStore(pydb),
        CodingMemoryStore(pydb),
        LocalBrainStore(pydb),
        AssociativeMemoryIndex(pydb),
    ):
        pass
    with sqlite3.connect(pydb) as py, sqlite3.connect(rsdb) as rs:
        py.backup(rs)
    source = fixture / "opencode"
    source.mkdir()
    text = "Native capture keeps this conversation searchable. 한글."
    (source / "session.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "s",
                "timestamp": "2026-11-05T12:00:00",
                "uuid": "u",
                "message": {"content": text},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    state = fixture / "state"
    state.mkdir()
    config = make_config(
        workspace=fixture,
        project_id="p",
        session_id="s",
        sessions_root=fixture / "missing-codex",
        db_path=rsdb,
    )
    config.update(
        code_workspaces=[],
        opencode_root=str(source),
        poll_seconds=0.2,
        claude_projects_root=str(fixture / "missing-claude"),
        claude_cowork_root=str(fixture / "missing-cowork"),
        copilot_root=str(fixture / "missing-copilot"),
        cursor_root=str(fixture / "missing-cursor"),
        hooks_root=str(fixture / "missing-hooks"),
    )
    model = chosen_model()
    tokenizer, graph = model_paths(model)
    capi = Path(onnxruntime.__file__).parent / "capi"
    library = (
        "onnxruntime.dll"
        if os.name == "nt"
        else next(p.name for p in capi.iterdir() if p.name.startswith("libonnxruntime"))
    )
    executable = (
        ROOT
        / "native/core/target/release"
        / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
    )
    process = subprocess.Popen(
        [
            str(executable),
            "--db",
            str(rsdb),
            "--model",
            model,
            "--tokenizer",
            tokenizer,
            "--onnx",
            graph,
            "--utc-offset",
            str(time.localtime().tm_gmtoff),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "ORT_DYLIB_PATH": str(capi / library)},
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    )
    info = turnbook_home() / "core.json"
    try:
        deadline = time.monotonic() + 60
        while not info.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert info.exists(), f"core did not start: {process.poll()}"
        core = Core(process, info)
        request = dict(
            op="capture_start", db=str(rsdb), config=config, state_dir=str(state), max_iterations=2
        )
        assert core.ask(op="capture_support")["capture_loop"] == 1
        lock = fasteners.InterProcessLock(str(state / "service.lock"))
        with lock:
            try:
                core.ask(**request)
            except RuntimeError as error:
                assert "CAPTURE_ALREADY_RUNNING" in str(error)
            else:
                raise AssertionError("native loop ran beside the legacy service lock")
        before = snapshot(state)
        assert core.ask(**request)["started"]
        try:
            core.ask(**request)
        except RuntimeError as error:
            assert "CAPTURE_ALREADY_RUNNING" in str(error)
        else:
            raise AssertionError("duplicate loop accepted")
        assert len(core.embed(["search while capturing"])) == 1
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            progress = core.ask(op="capture_status")["capture"]
            if progress["finished"]:
                break
            time.sleep(0.05)
        assert progress["finished"] and progress["error"] is None, progress
        assert not (state / "service.pid").exists()
        assert lock.acquire(blocking=False)
        lock.release()
        priority = psutil.Process(process.pid).nice()
        assert priority == psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else priority >= 10
        actual_status = json.loads((state / "status.json").read_text(encoding="utf-8"))
        actual_files = snapshot(state)
        restore(state, before)
        LocalEmbedder.CORE = core
        embedder = default_embedder(pydb, model=model)
        service = AutomaticCaptureService(
            {**config, "db_path": str(pydb)},
            state_dir=state,
            now=lambda: actual_status["started_at"],
        )
        service._embedder = embedder
        with mock.patch.object(
            associative_memory, "datetime", clocked(actual_status["started_at"])
        ):
            service.run_forever(max_iterations=2)
        with sqlite3.connect(pydb) as py, sqlite3.connect(rsdb) as rs:
            left, right = tables(py), tables(rs)
        for name, rows in left.items():
            assert rows == right[name], (name, rows, right[name])
        assert left.keys() == right.keys()
        assert cache(embedder.cache.dir) == cache(default_embedder(rsdb, model=model).cache.dir)
        expected_files = snapshot(state)
        assert actual_files.keys() == expected_files.keys()
        for name, value in actual_files.items():
            a, b = json.loads(value), json.loads(expected_files[name])
            if name.name == "status.json":
                assert a["completed_at"] >= a["started_at"]
                a.pop("completed_at")
                b.pop("completed_at")
            assert status(a) == status(b) if name.name == "status.json" else a == b, name
        print("native run_forever: auth/locks/priority/pid cleanup/live embedding pass")
        print(f"runtime parity: {sum(map(len, left.values()))} rows and exact vector cache equal")
        if "--switch" in sys.argv:
            from turnbook.brain_service import BrainService

            selected = AutomaticCaptureService(config, state_dir=fixture / "switch-on")
            selected._core, selected.brain = core, BrainService(rsdb)
            selected.run_once = mock.Mock(side_effect=AssertionError("Python capture loop ran"))
            selected.embed_new_turns = mock.Mock(side_effect=AssertionError("Python warm-up ran"))
            settings = Path(os.environ["TURNBOOK_CONFIG"])
            settings.write_text('{"core":true}', encoding="utf-8")
            selected.run_forever(max_iterations=2)
            selected.run_once.assert_not_called()
            selected.embed_new_turns.assert_not_called()
            live_status = json.loads(selected.status_path.read_text(encoding="utf-8"))
            assert live_status["pid"] == process.pid
            reference = AutomaticCaptureService(
                {**config, "db_path": str(pydb)}, state_dir=fixture / "switch-off"
            )
            reference.run_once = mock.Mock(wraps=reference.run_once)
            reference.embed_new_turns = mock.Mock(return_value=0)
            settings.write_text('{}', encoding="utf-8")
            with mock.patch("turnbook.core.start", side_effect=AssertionError("core started")):
                reference.run_forever(max_iterations=2)
            assert reference.run_once.call_count == 2
            print("core switch: enabled owns both loops in Rust; disabled runs the reference loop")
    finally:
        LocalEmbedder.CORE = None
        process.stdin.close()
        process.wait(15)


if __name__ == "__main__":
    main()
