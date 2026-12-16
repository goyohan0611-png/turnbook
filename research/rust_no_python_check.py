"""Black-box acceptance: installed native product with no reachable Python runtime.

The Python process is solely the comparison driver. Child PATH contains a native
failure sentinel under Python launcher names, copied product binaries and OS
utilities; TURNBOOK_PYTHON is absent. Every profile/app/store path is temporary.
"""

from pathlib import Path
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading

from rust_startup_check import ROOT, isolate, wait_for


def main():
    parser = argparse.ArgumentParser()
    for name in ("tokenizer", "onnx", "ort", "sqlite", "zlib"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--sentinel", type=Path)
    parser.add_argument("--librarian-source", type=Path)
    opts = parser.parse_args()
    root = isolate("rust-no-python-")
    sys.path.insert(0, str(ROOT / "src"))
    import psutil

    from turnbook import install
    from turnbook.brain_service import Client
    from turnbook.conversation_memory import ConversationMemoryStore, OpenCodeConversationCapture

    home = Path(os.environ["TURNBOOK_HOME"])
    profile = Path(os.environ["USERPROFILE"])
    binaries = root / "native bin 한글"
    binaries.mkdir()
    suffix = ".exe" if os.name == "nt" else ""

    def copy(source, dest):
        source = source.resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, dest)
        except OSError:
            shutil.copy2(source, dest)

    for name in (
        "turnbook-brain",
        "turnbook-install",
        "turnbook-uninstall",
        "turnbook-view",
        "turnbook-hub",
    ):
        copy((opts.native_dir or ROOT / "native/core/target/release") / (name + suffix),
             binaries / (name + suffix))
    for name in ("turnbook-mcp", "turnbook-hook"):
        copy((opts.native_dir or ROOT / "native/target/release") / (name + suffix),
             binaries / (name + suffix))
    sentinel = opts.sentinel or ROOT / "native/core/target/release/examples" / ("python_sentinel" + suffix)
    for name in ("python", "python3", "pythonw", "py"):
        copy(sentinel, binaries / (name + suffix))
    for path in (opts.ort, opts.sqlite, opts.zlib):
        copy(path, binaries / path.name)
    for lib in opts.ort.parent.glob("onnxruntime*shared*.dll"):
        if not (binaries / lib.name).exists():
            copy(lib, binaries / lib.name)
    model_dir = root / "models"
    if opts.librarian_source:
        pinned = home / "models/librarian-round3"
        for name in ("model.int8.onnx", "sentencepiece.bpe.model"):
            copy(opts.librarian_source / name, pinned / name)
    copy(opts.tokenizer, model_dir / "tokenizer.json")
    copy(opts.onnx, model_dir / "onnx/model_q4.onnx")
    data = opts.onnx.with_name(opts.onnx.name + "_data")
    if data.exists():
        copy(data, model_dir / "onnx/model_q4.onnx_data")
    env = dict(os.environ)
    env["TURNBOOK_MODEL_DIR"] = str(model_dir)
    env["TURNBOOK_DEVICE"] = "stage5-sender"
    env["TURNBOOK_ZLIB"] = str(binaries / opts.zlib.name)
    env["TURNBOOK_PYTHON_SENTINEL"] = str(root / "python-spawned.txt")
    env["HF_HOME"] = str(root / "empty-huggingface")
    for key in (
        "TURNBOOK_PYTHON",
        "ORT_DYLIB_PATH",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "HUGGINGFACE_HUB_CACHE",
    ):
        env.pop(key, None)
    if os.name == "nt":
        system = Path(os.environ["SystemRoot"]) / "System32"
        env["PATH"] = os.pathsep.join(
            map(str, (binaries, system, system / "WindowsPowerShell/v1.0"))
        )
    else:
        env["PATH"] = os.pathsep.join((str(binaries), "/usr/bin", "/bin"))
        # Unix system paths may contain Python: use an allow-list of OS utilities.
        utilities = root / "os-tools"
        utilities.mkdir()
        for command in ("curl", "tar", "unzip", "ps", "sh"):
            found = shutil.which(command)
            if found:
                (utilities / command).symlink_to(found)
        env["PATH"] = os.pathsep.join((str(binaries), str(utilities)))
    assert not env.get("TURNBOOK_PYTHON")
    for name in ("python", "python3", "pythonw", "py"):
        found = shutil.which(name, path=env["PATH"])
        assert found and Path(found).parent == binaries, (name, found)
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    # Prove the sentinel fails and records an attempted interpreter launch.
    probe = subprocess.run([str(binaries / ("python" + suffix)), "-c", "pass"], env=env)
    assert probe.returncode == 97
    Path(env["TURNBOOK_PYTHON_SENTINEL"]).unlink()
    spawned_python = []
    stop_monitor = threading.Event()
    native_pids = set()

    def monitor():
        while not stop_monitor.wait(0.01):
            for pid in tuple(native_pids):
                try:
                    for child in psutil.Process(pid).children(recursive=True):
                        if child.name().lower().startswith(("python", "py.exe")):
                            spawned_python.append((child.pid, child.name()))
                except psutil.Error:
                    pass

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()

    def run(name, *args, input=None, timeout=120, extra_env=None):
        child = subprocess.Popen(
            [str(binaries / (name + suffix)), *map(str, args)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**env, **(extra_env or {})},
            cwd=profile,
            text=True,
            encoding="utf-8",
            creationflags=flags,
        )
        native_pids.add(child.pid)
        try:
            out, error = child.communicate(input, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"native invocation timeout: {name}; parent_exit={child.poll()}", flush=True)
            raise
        assert child.returncode == 0, (name, args, out, error)
        return out

    def ask(**request):
        client = Client(path=home / "core.json")
        try:
            return client.ask(**request)
        finally:
            client.close()

    def tool(name, **args):
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
        result = json.loads(run("turnbook-mcp", input=json.dumps(request) + "\n"))["result"]
        assert not result.get("isError"), (name, result)
        return result["structuredContent"]

    def info():
        return json.loads((home / "core.json").read_text(encoding="utf-8"))

    db = home / "development.sqlite"
    try:
        # Create only fake application roots; exercise the installer's normal app discovery.
        for _, folder, path, _, _ in install._other_apps(profile):
            folder.mkdir(parents=True, exist_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
        for folder in (
            profile / ".claude",
            profile / ".codex",
            *install._desktop_roots(profile),
            install._opencode_dir(profile),
        ):
            folder.mkdir(parents=True, exist_ok=True)
        (home / "config.json").write_text('{"core":true,"librarian":false}', encoding="utf-8")
        source = home / "opencode"
        source.mkdir()
        print("installing isolated native product", flush=True)
        installed = json.loads(run("turnbook-install", timeout=300))
        assert installed["apps"] and not installed["skipped"], installed
        assert installed["native_service"]["status"] == "READY", installed
        installed_pid = wait_for(info)["pid"]
        installed_owner = psutil.Process(installed_pid).ppid()
        native_pids.add(installed_owner)
        wait_for(lambda: ask(op="capture_status")["capture"]["running"])
        wait_for(lambda: (home / "automatic-capture/status.json").is_file())
        if opts.librarian_source:
            assert not ask(op="rank", question="release?", texts=["Friday"])["ok"]
            (home / "config.json").write_text(
                '{"core":true,"librarian":true,"librarian_save":false}', encoding="utf-8")
            def ranked():
                result = ask(op="rank", question="When is the release?",
                             texts=["Date: 2026-01-01\\nUser: Release is Friday.\\nAssistant: Confirmed."])
                return result if result.get("ok") else None
            scored = wait_for(ranked, seconds=120)
            assert len(scored["scores"]) == 1 and __import__("math").isfinite(scored["scores"][0])
            assert ask(op="librarian_status")["resident"]["ready"]
            (home / "config.json").write_text('{"core":true,"librarian":false}', encoding="utf-8")
            assert not ask(op="rank", question="release?", texts=["Friday"])["ok"]
            print("public pinned librarian native load/inference/on/off: PASS", flush=True)
        run("turnbook-brain", "--service", "stop", timeout=15)
        wait_for(lambda: not psutil.pid_exists(installed_owner), seconds=15)
        print("native install/apps/model/ORT bootstrap: PASS", flush=True)
        capture_config = json.loads((home / "automatic-capture.json").read_text(encoding="utf-8"))
        assert capture_config["code_workspaces"] == []
        capture_config["poll_seconds"] = 0.1
        (home / "automatic-capture.json").write_text(json.dumps(capture_config), encoding="utf-8")
        shared = root / "synced folder"
        configured = json.loads(run("turnbook-brain", "--folder", shared))
        assert configured["folder"] == str(shared)
        assert (shared / "sealed.json").exists()
        run("turnbook-brain", "--service", "start", timeout=15)
        first = wait_for(info)["pid"]
        native_pids.add(psutil.Process(first).ppid())
        wait_for(lambda: ask(op="capture_status")["capture"]["running"])
        wait_for(lambda: (home / "automatic-capture/status.json").is_file())
        assert json.loads(run("turnbook-brain", "--service", "run"))["status"] == "ALREADY_RUNNING"
        source = home / "opencode"
        source.mkdir(exist_ok=True)
        record = {
            "type": "user",
            "sessionId": "stage5",
            "uuid": "u1",
            "cwd": str(profile),
            "timestamp": "2026-11-09T12:00:00",
            "message": {
                "content": "I planted cobalt hydrangeas in my garden. 한국어. "
                "<private>hidden address</private> password=secret99"
            },
        }
        transcript = source / "session.jsonl"
        transcript.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

        def captured():
            with sqlite3.connect(db) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    "SELECT * FROM conversation_turns WHERE client='opencode'"
                ).fetchone()
                return dict(row) if row else None

        stored = wait_for(captured)
        assert "hidden address" not in stored["content_redacted"]
        assert "secret99" not in stored["content_redacted"]
        reference_db = root / "reference.sqlite"
        with ConversationMemoryStore(reference_db) as store:
            capture = OpenCodeConversationCapture(
                source,
                store,
                state_path=root / "reference-cursor.json",
                now=lambda: stored["known_at"],
            )
            capture._write_state({})
            capture._scan_python()
        with sqlite3.connect(reference_db) as reference:
            reference.row_factory = sqlite3.Row
            expected = dict(reference.execute("SELECT * FROM conversation_turns").fetchone())
        # Compression is tested separately: compare the logical record and exact fingerprint.
        from turnbook.packing import unpack

        for row in (stored, expected):
            row["content_redacted"] = unpack(row["content_redacted"], row.pop("content_z"))
        assert stored == expected, (stored, expected)
        print("native session capture and exact Python record/fingerprint: PASS", flush=True)
        recalled = tool("brain_recall", query="cobalt hydrangeas")
        assert any("hydrangeas" in item["content"] for item in recalled["conversation_turns"]), (
            recalled
        )
        context = tool("brain_context", query="cobalt hydrangeas")
        assert "hydrangeas" in json.dumps(context), context
        remembered = tool(
            "brain_remember",
            content="Always answer me in Korean.",
            memory_type="RULE",
            memory_id="stage5-rule",
        )
        assert remembered["disposition"] == "RECORDED", remembered
        wait_for(
            lambda: (
                "Always answer me in Korean."
                in (home / "brain-meta.json").read_text(encoding="utf-8")
            )
        )
        with sqlite3.connect(db) as connection:
            wait_for(
                lambda: connection.execute(
                    "SELECT 1 FROM associative_engrams WHERE source_id='stage5-rule'"
                ).fetchone()
            )
        packet = run("turnbook-hook", "opencode", "recall", input="What did I plant in my garden?")
        assert "Always answer me in Korean." in packet and "hydrangeas" in packet, packet
        checkpoint = tool("brain_checkpoint", action="projects")
        assert isinstance(checkpoint, dict), checkpoint
        folder = tool("brain_folder")
        assert folder["folder"] == str(shared), folder
        activity = tool("code_activity", project_id="stage5", limit=5)
        assert activity["status"] == "UNKNOWN", activity
        logs = list((shared / "log").glob("*.jsonl"))
        assert logs and all("hydrangeas" not in p.read_text(encoding="utf-8") for p in logs)
        assert any(p.stat().st_size for p in logs)
        receiver_env = {"TURNBOOK_DEVICE": "stage5-receiver"}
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
            directory = root / "receiver" / key
            directory.mkdir(parents=True)
            receiver_env[key] = str(directory)
        joined = json.loads(
            run(
                "turnbook-brain",
                "--folder",
                shared,
                "--folder-password-stdin",
                input=configured["folder_password"] + "\n",
                extra_env=receiver_env,
            )
        )
        assert joined["imported_from_other_devices"] > 0, joined
        receiver_db = Path(receiver_env["TURNBOOK_HOME"]) / "development.sqlite"
        with sqlite3.connect(receiver_db) as received:
            assert received.execute(
                "SELECT content FROM local_brain_memories WHERE memory_id='stage5-rule'"
            ).fetchone() == ("Always answer me in Korean.",)
            assert received.execute("SELECT count(*) FROM conversation_turns").fetchone()[0] > 0
        print("native MCP/hook and sealed folder delivery to a second profile: PASS", flush=True)
        view = root / "viewer.html"
        run("turnbook-view", "--db", db, "--out", view, "--no-open")
        assert view.exists() and "<html" in view.read_text(encoding="utf-8").lower()
        psutil.Process(first).kill()
        second = wait_for(lambda: v if (v := info())["pid"] != first else None)["pid"]
        run("turnbook-brain", "--service", "restart")
        third = wait_for(lambda: v if (v := info())["pid"] != second else None)["pid"]
        wait_for(lambda: ask(op="capture_status")["capture"]["running"])
        forgotten = tool("brain_forget", ids=["stage5-rule"])
        assert forgotten["status"] == "FORGOTTEN", forgotten
        assert not any(
            m["memory_id"] == "stage5-rule"
            for m in tool("brain_recall", query="Always answer me in Korean.")["matches"]
        )
        previous_owner = psutil.Process(third).ppid()
        run("turnbook-brain", "--service", "stop", timeout=15)
        wait_for(lambda: not psutil.pid_exists(previous_owner), seconds=15)
        auto_started = tool("brain_recall", query="cobalt hydrangeas")
        assert auto_started["conversation_turns"], auto_started
        third = info()["pid"]
        native_pids.add(psutil.Process(third).ppid())
        wait_for(lambda: ask(op="capture_status")["capture"]["running"])
        print("native default install/start/supervision/restart/MCP auto-start: PASS", flush=True)
        removed = json.loads(run("turnbook-uninstall"))
        assert removed["removed"] and not removed["skipped"], removed
        wait_for(lambda: not psutil.pid_exists(third), seconds=15)
        assert not (home / "automatic-capture/service.pid").exists()
        assert not Path(env["TURNBOOK_PYTHON_SENTINEL"]).exists()
        assert not spawned_python, spawned_python
        print(
            "PASS: native install/apps, bootstrap, service lock/supervision/restart, "
            "capture parity, hook packet, MCP recall/context/remember/forget/checkpoint/"
            "folder/code_activity, sealed sharing, viewer and uninstall with no Python child"
        )
    finally:
        try:
            ask(op="service_stop")
        except Exception:
            pass
        stop_monitor.set()
        watcher.join(timeout=2)
        # A failed assertion/timeout must not leave a model or supervisor running.
        # Only executables copied into this test's unique temporary bin qualify.
        owned = []
        for process in psutil.process_iter(["exe"]):
            try:
                executable = process.info["exe"]
                if executable and Path(executable).resolve().parent == binaries.resolve():
                    owned.append(process)
            except (psutil.Error, OSError):
                pass
        for process in owned:
            try:
                process.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(owned, timeout=5)
        print("profile:", root)


if __name__ == "__main__":
    main()
