"""Native supervisor lifecycle parity, using disposable profiles exclusively.

Pass --tokenizer, --onnx and --ort to files supplied outside the profile. No
Python service is started: Python is the test driver and protocol reference.
"""

from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def isolate(prefix="rust-startup-"):
    root = Path(tempfile.mkdtemp(prefix=prefix))
    for key in (
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_CONFIG_DIRS",
        "XDG_DATA_DIRS",
        "TURNBOOK_HOME",
    ):
        p = root / key
        p.mkdir()
        os.environ[key] = str(p)
    for key in (
        "TURNBOOK_DB",
        "TURNBOOK_CONFIG",
        "TURNBOOK_FOLDER",
        "TURNBOOK_PYTHON",
        "TURNBOOK_MODEL",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TURNBOOK_MODEL_DIR",
        "TURNBOOK_MODEL_BASE_URL",
        "CODEX_HOME",
        "COPILOT_HOME",
        "CLAUDE_CONFIG_DIR",
        "GEMINI_CLI_HOME",
        "TURNBOOK_UNDERSTAND",
        "GRAPH_MIND_HOME",
        "GRAPH_MIND_CONFIG",
        "GRAPH_MIND_DB",
        "GRAPH_MIND_FOLDER",
    ):
        os.environ.pop(key, None)
    return root


def wait_for(fn, seconds=120):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            value = fn()
            if value:
                return value
        except (OSError, ValueError, ConnectionError, KeyError):
            pass
        time.sleep(0.05)
    raise AssertionError("timed out")


def main():
    parser = argparse.ArgumentParser()
    for name in ("tokenizer", "onnx", "ort"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--model", default="onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx"
    )
    opts = parser.parse_args()
    root = isolate()
    sys.path.insert(0, str(ROOT / "src"))
    import fasteners
    import psutil

    from turnbook.automatic_capture import AutomaticCaptureService
    from turnbook.brain_service import Client
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.local_brain import LocalBrainStore

    home = Path(os.environ["TURNBOOK_HOME"])
    db = home / "development.sqlite"
    with ConversationMemoryStore(db), LocalBrainStore(db):
        pass
    config = {
        "service_version": "automatic-capture-v0.2",
        "db_path": str(db),
        "code_workspaces": [],
        "codex_sessions_root": str(root / "no-sessions"),
        "poll_seconds": 0.1,
    }
    (home / "automatic-capture.json").write_text(json.dumps(config), encoding="utf-8")
    (home / "config.json").write_text('{"core":true,"librarian":false}', encoding="utf-8")
    os.environ["ORT_DYLIB_PATH"] = str(opts.ort.resolve())
    exe = (
        ROOT
        / "native/core/target/release"
        / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
    )
    command = [
        str(exe),
        "--service",
        "run",
        "--model",
        opts.model,
        "--tokenizer",
        str(opts.tokenizer.resolve()),
        "--onnx",
        str(opts.onnx.resolve()),
    ]
    child = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    )

    def info():
        return json.loads((home / "core.json").read_text(encoding="utf-8"))

    def ask(**request):
        client = Client(path=home / "core.json")
        try:
            return client.ask(**request)
        finally:
            client.close()

    try:
        first = wait_for(info)["pid"]
        wait_for(lambda: ask(op="capture_status")["capture"]["running"])
        # The Python lock and the native supervisor exclude each other.
        lock = fasteners.InterProcessLock(str(home / "automatic-capture/service.lock"))
        assert not lock.acquire(blocking=False)
        duplicate = subprocess.run(command, capture_output=True, timeout=10)
        assert duplicate.returncode == 0 and b"ALREADY_RUNNING" in duplicate.stdout, duplicate
        assert info()["pid"] == first
        assert psutil.Process(first).ppid() == child.pid
        psutil.Process(first).kill()
        second = wait_for(lambda: v if (v := info())["pid"] != first else None)["pid"]
        assert ask(op="service_restart")["ok"]
        third = wait_for(lambda: v if (v := info())["pid"] != second else None)["pid"]
        wait_for(lambda: ask(op="capture_status")["capture"]["running"])
        assert (home / "automatic-capture/service.pid").read_text().strip() == str(child.pid)
        assert ask(op="service_stop")["ok"]
        stdout, stderr = child.communicate(timeout=15)
        assert child.returncode == 0, (stdout, stderr)
        assert not psutil.pid_exists(third)
        assert not (home / "automatic-capture/service.pid").exists()
        assert lock.acquire(blocking=False)
        lock.release()
        # Legacy reference makes the same duplicate-start decision without capture.
        service = AutomaticCaptureService(config, state_dir=home / "automatic-capture")
        assert lock.acquire(blocking=False)
        try:
            assert service.run_forever(max_iterations=0) is None
        finally:
            lock.release()
        print(
            "PASS: native start, Python-compatible lock, duplicate exclusion, "
            "crash supervision, restart, stop and PID cleanup"
        )
    finally:
        if child.poll() is None:
            try:
                ask(op="service_stop")
                child.wait(10)
            except Exception:
                child.kill()
                child.wait()
        print("profile:", root)


if __name__ == "__main__":
    main()
