"""The Rust core (docs/design/rust.md, stage 2 cutover): with "core": true in
~/.turnbook/config.json the capture service starts `turnbook-brain`, which holds the one copy of
the embedder and the librarian, and asks it for vectors, the librarian's scores and the hook's
packet. Off, missing, or failing: everything stays in Python, as before.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import subprocess
import threading
import time

START_WAIT = 60.0         # the model loads before core.json appears (~3 s here)


def enabled() -> bool:
    try:
        from turnbook.sharing import _config
        return _config().get("core") is True
    except Exception:
        return False


def binary():
    from turnbook.install import native
    return native("turnbook-brain")


class Core:
    """One running turnbook-brain for one store; every call is one short connection."""

    def __init__(self, process, info):
        self.process, self.info = process, info
        self._lock = threading.Lock()

    def ask(self, timeout=30.0, **request):
        from turnbook.brain_service import Client
        client = Client(timeout=timeout, path=self.info)
        try:
            answer = client.ask(**request)
        finally:
            client.close()
        if not answer.get("ok"):
            raise RuntimeError(answer.get("error") or "core failed")
        return answer

    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self):
        """End this owned child and await it before another capture loop can start."""
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)
        try:
            if json.loads(self.info.read_text(encoding="utf-8")).get("pid") == self.process.pid:
                self.info.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def embed(self, texts, query=False):
        return self.ask(op="embed", texts=list(texts), query=bool(query))["vectors"]

    def rank(self, question, texts, timeout):
        return self.ask(timeout=timeout, op="rank", question=question, texts=list(texts))["scores"]

    def context(self, message, now, timeout):
        return self.ask(timeout=timeout, op="context", message=message, now=now)["text"]


def start(db_path, *, capture_config=None):
    """turnbook-brain for this store, or None (not enabled, not shipped, no model, no start)."""
    exe = binary()
    if exe is None or not enabled():
        return None
    try:
        import onnxruntime

        from turnbook import librarian

        # opened once here first: an older store's tables are brought up to date (the core only
        # reads; it does not migrate)
        from turnbook.conversation_memory import ConversationMemoryStore
        from turnbook.local_brain import LocalBrainStore
        from turnbook.local_embedder import chosen_model, model_paths
        from turnbook.paths import turnbook_home
        with ConversationMemoryStore(db_path), LocalBrainStore(db_path):
            pass
        model = chosen_model()
        tokenizer, onnx = model_paths(model)
        info = turnbook_home() / "core.json"
        info.unlink(missing_ok=True)
        env = {**os.environ, "ORT_DYLIB_PATH": str(
            Path(onnxruntime.__file__).parent / "capi" /
            ("onnxruntime.dll" if os.name == "nt" else
             next(p.name for p in (Path(onnxruntime.__file__).parent / "capi").iterdir()
                  if p.name.startswith("libonnxruntime"))))}
        command = [str(exe), "--db", str(db_path), "--model", model, "--tokenizer", tokenizer,
                   "--onnx", onnx, "--utc-offset", str(time.localtime().tm_gmtoff)]
        from turnbook import sharing, sharing_folder

        read_root = sharing_folder.startup_read_root(capture_config or {}, sharing._config())
        if read_root is not None:
            command += ["--sharing-read-root", read_root]
        if librarian.enabled():
            command += ["--librarian", str(librarian.folder())]
        # its stdin stays open while this process lives: when it closes, the core ends
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, env=env, cwd=str(Path.home()),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        began = time.monotonic()
        while time.monotonic() - began < START_WAIT and process.poll() is None:
            if info.exists():
                return Core(process, info)
            time.sleep(0.05)
        process.kill()
    except Exception:
        pass
    return None
