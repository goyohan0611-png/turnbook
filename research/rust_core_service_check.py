"""turnbook-brain (native/core, stage 2) as a running service on a throwaway store: the handshake,
embed as Python's model, the hook's packet as inject.context, a turn stored after it started is
found, a forgotten one is gone, a wrong key gets nothing, and it ends when its parent's pipe
closes (core.json removed).

    python research/rust_core_service_check.py
"""
from pathlib import Path
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["TURNBOOK_HOME"] = tempfile.mkdtemp(prefix="core-check-")
os.environ["TURNBOOK_DB"] = str(Path(os.environ["TURNBOOK_HOME"]) / "brain.sqlite")
import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
from turnbook import inject, mcp_server  # noqa: E402
from turnbook.brain_service import Client, proof  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.local_embedder import chosen_model, default_embedder, model_paths  # noqa: E402
from turnbook.warmup import warm_turns  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / ("turnbook-brain" + (".exe" if os.name == "nt" else ""))
HOME = Path(os.environ["TURNBOOK_HOME"])


def record(db, i, text, role="user"):
    when = f"2026-10-{1 + i:02d}T10:00:00"
    with ConversationMemoryStore(db) as store:
        store.record({"turn_id": f"t{i}", "client": "claude-code", "client_session_id": "s",
                      "scope": "global", "role": role, "content_redacted": text,
                      "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "source_path": "p/s.jsonl", "source_ordinal": i, "happened_at": when,
                      "known_at": when, "cwd": "C:/p"})


def check(name, ok, results):
    results.append((name, bool(ok)))
    print(f"{'ok ' if ok else 'BAD'} {name}")


def main():
    model = chosen_model()
    db = Path(os.environ["TURNBOOK_DB"])
    record(db, 0, "우리 강아지 콩이는 골든 리트리버야")
    record(db, 1, "The launch moved to Friday after the design review.")
    embedder = default_embedder(db)
    warm_turns(db, limit=1000, embedder=embedder)
    embedder.flush()
    tokenizer, onnx = model_paths(model)
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll")}
    began = time.monotonic()
    core = subprocess.Popen([str(EXE), "--db", str(db), "--model", model, "--tokenizer", tokenizer,
                             "--onnx", onnx], stdin=subprocess.PIPE, env=env)
    info = HOME / "core.json"
    while not info.exists() and time.monotonic() - began < 60:
        time.sleep(0.05)
    results = []
    check(f"core.json written ({time.monotonic() - began:.1f} s after start)", info.exists(), results)
    client = Client(path=info)
    texts = ["콩이는 골든 리트리버", "launch on Friday"]
    vectors = np.array(client.ask(op="embed", texts=texts, query=False)["vectors"])
    ours = np.array(embedder._encode(texts) if embedder._model else
                    (embedder._load(), embedder._encode(texts))[1])
    check("embed: Python's vectors", np.allclose(vectors, ours, atol=1e-5), results)
    now = mcp_server._now()

    def packets(question):
        rust = client.ask(op="context", message=question, now=now)["text"]
        python = inject.context(question, database=db, embedder=embedder)
        strip = lambda x: x.split("\n", 3)[-1] if x else x
        return strip(rust), strip(python)

    rust, python = packets("반려견 품종이 뭐였지?")
    check("context: inject.context's packet", rust == python and "골든" in rust, results)
    record(db, 2, "제주도 여행은 다음 달로 미뤘어, 비행기 표가 비싸서")
    warm_turns(db, limit=1000, embedder=embedder)
    embedder.flush()
    time.sleep(0.05)
    rust, python = packets("여행 계획 어떻게 됐어")
    check("a turn stored after start is found", rust == python and "제주도" in rust, results)
    with ConversationMemoryStore(db) as store:
        store.db.execute("DELETE FROM conversation_turns WHERE turn_id='t2'")
        store.db.commit()
    rust, python = packets("여행 계획 어떻게 됐어")
    check("a forgotten turn is gone", "제주도" not in rust and rust == python, results)
    client.close()
    data = json.loads(info.read_text(encoding="utf-8"))
    with socket.create_connection(("127.0.0.1", data["port"]), timeout=5) as sock:
        reader = sock.makefile("rb")
        hello = json.loads(reader.readline())
        sock.sendall(json.dumps({"auth": proof(b"wrong", "client", hello["nonce"]),
                                 "nonce": "n"}).encode() + b"\n")
        check("a wrong key gets nothing", reader.readline() == b"", results)
    core.stdin.close()
    try:
        core.wait(10)
    except subprocess.TimeoutExpired:
        core.kill()
    check("ends with its parent's pipe, core.json removed", core.returncode == 0 and not info.exists(),
          results)
    print(f"{sum(ok for _, ok in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
