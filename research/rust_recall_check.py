"""Compare Rust's MCP context/recall with BrainService, using only disposable data.

Raw semantic-memory similarities allow 1e-6 (float32 reduction); all other fields and
packet text must match. With --librarian, a core deadline fallback must match Python with
reordering disabled. Python's reference scoring waits to finish, so heavy jobs never overlap.
"""
from pathlib import Path
from unittest import mock
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
HOME = Path(tempfile.mkdtemp(prefix="rust-recall-check-"))
os.environ.update(TURNBOOK_HOME=str(HOME), TURNBOOK_DB=str(HOME / "brain.sqlite"))
for key in ("TURNBOOK_FOLDER", "TURNBOOK_CONFIG"):
    os.environ.pop(key, None)
CONFIG = HOME / "test-settings.json"
os.environ["TURNBOOK_CONFIG"] = str(CONFIG)
import onnxruntime  # noqa: E402

from turnbook import librarian, mcp_server  # noqa: E402
from turnbook.brain_service import BrainService, Client  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.local_brain import LocalBrainStore  # noqa: E402
from turnbook.local_embedder import chosen_model, default_embedder, model_paths  # noqa: E402
from turnbook.warmup import warm_turns  # noqa: E402

EXE = ROOT / "native/core/target/release" / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")


def seed(db):
    with LocalBrainStore(db) as store:
        for i, (text, scope, effective, known, entities, supersedes) in enumerate([
            ("Kongi is a golden retriever.", "global", "2026-01-01", "2026-01-01", ["Kongi"], None),
            ("JWT expiry set to 24h", "project:calc", "2026-03-12", "2026-03-12", ["auth module"], None),
            ("Refresh tokens added", "project:calc", "2026-03-20", "2026-03-20", ["Auth Module", "mobile"], None),
            ("JWT expiry cut to 1h", "project:calc", "2026-04-02", "2026-04-02", ["auth  module."], "m1"),
            ("사는 곳: 서울", "global", "2026-01-01", "2026-01-01", ["사는 곳"], None),
            ("사는 곳: 부산", "global", "2026-09-01", "2026-10-01", ["사는 곳"], None),
            ("제주 여행은 다음 달로 미뤘어", "project:travel", "2026-10-12", "2026-10-12", ["제주"], None),
            ("A note summarising guitar lessons", "global", "2026-10-20", "2026-10-20", ["Mina"], None),
        ]):
            profile = dict(attributes={"fact": "user|city"}) if i in (4, 5) else {}
            if i == 7:
                profile = dict(attributes={"from_turns": ["t4"]}, modality="MANUAL", confidence=.8,
                               importance=.9, related_memory_ids=["m0"])
            store.remember(dict(memory_id=f"m{i}", scope=scope, memory_type="FACT", title=text,
                                content=text, effective_at=effective + "T10:00:00",
                                known_at=known + "T10:00:00", actor="user", tags=[entities[0]],
                                entities=entities, provenance={"source_type": "fixture", "source_ref": "test"},
                                supersedes_memory_id=supersedes, **profile))
    texts = [
        ("user", "우리 강아지 콩이는 골든 리트리버야. 산책을 좋아해."),
        ("assistant", "콩이 산책은 하루에 두 번 정도가 좋아요."),
        ("user", "The launch moved to Friday after the design review."),
        ("user", "제주도 여행은 다음 달로 미뤘어, 비행기 표가 비싸서"),
        ("user", "I started guitar lessons on Tuesdays with a teacher named Mina."),
        ("user", "Rust 로 전부 바꿀까? 설치도 빨라지잖아"),
        ("assistant", "Rust로 바꾸면 설치가 단순해지지만 검색 속도는 거의 그대로입니다."),
        ("user", "회의록: 예산은 3천만원으로 확정, 디자인은 다음 주 수요일까지"),
        ("user", "long notes " * 120 + "the hidden detail is the blue whale codeword at the very end"),
        ("user", "콩이 사료는 로얄캐닌으로 바꿨어"),
        ("assistant", "Here is the full answer. " * 250),
        ("document", "Project document: launch timeline and budget"),
    ]
    with ConversationMemoryStore(db) as store:
        for i, (role, text) in enumerate(texts):
            when = f"2026-10-{1 + i:02d}T10:00:00"
            store.record(dict(turn_id=f"t{i}", client="claude-code", client_session_id=f"s{i // 3}",
                              scope="project:calc" if i % 2 else "global", role=role,
                              content_redacted=text, raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                              source_path="C:/fixtures/s.jsonl", source_ordinal=i, happened_at=when,
                              known_at=when, cwd="C:/fixtures"))


def same(a, b, key=""):
    if key == "similarity" and isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, abs_tol=1e-6)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], k) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y, key) for x, y in zip(a, b))
    return a == b


def main():
    db = HOME / "brain.sqlite"
    seed(db)
    CONFIG.write_text(json.dumps({"librarian": "--librarian" in sys.argv}))
    embedder = default_embedder(db)
    warm_turns(db, limit=1000, embedder=embedder)
    with LocalBrainStore(db) as store:
        embedder.embed([m["title"] + "\n" + m["content"] for m in store.newest(as_of=mcp_server._now())])
    embedder.flush()
    model = chosen_model()
    tokenizer, onnx = model_paths(model)
    command = [str(EXE), "--db", str(db), "--model", model, "--tokenizer", tokenizer, "--onnx", onnx,
               "--utc-offset", str(int(__import__('datetime').datetime.now().astimezone().utcoffset().total_seconds()))]
    if "--librarian" in sys.argv:
        folder = librarian.folder()
        folder.mkdir(parents=True)
        for name in ("model.int8.onnx", "tokenizer.json"):
            shutil.copyfile(ROOT / "research/runs/librarian-model/round2-onnx" / name, folder / name)
        librarian.IN_SERVICE = True
        librarian._session()
        librarian.LOCAL_WAIT = 60
        command += ["--librarian", str(folder)]
    service = BrainService(db, embedder=embedder).start()
    python = None
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi/onnxruntime.dll")}
    core = subprocess.Popen(command, stdin=subprocess.PIPE, env=env)
    rust = None
    checks = []
    deadline_fallbacks = []
    cases = []
    for query in ("Kongi", "콩이 뭐 먹어?", "when is the launch?", "예산 얼마로 정했지?",
                  "what instrument am I learning?", "where do I live now?", "제주 여행", "blue whale codeword"):
        for opts in ({}, {"recent": True}, {"since": "2026-10-06"}, {"around": "2026-10-04"},
                     {"about_assistant": True}, {"scopes": ["project:calc"]}):
            for tool in ("brain_context", "brain_recall"):
                cases.append((tool, dict(query=query, **opts)))
    for opts in ({"as_of": "2026-10-05T10:00:00"}, {"knowledge_cutoff": "2026-09-15T10:00:00"},
                 {"as_of": "2026-10-06T10:00:00", "knowledge_cutoff": "2026-10-02T10:00:00"},
                 {"around": "2026-10-01..2026-10-03"}, {"around": "unresolved last week"},
                 {"since": "2026-10-06T01:00:00Z"}, {"scopes": ["missing"]},
                 {"scopes": []}, {"scopes": ["global", "project:calc"]}, {"limit": 1},
                 {"limit": 100}, {"recent": True, "since": "2026-10-06", "scopes": ["global"]}):
        for tool in ("brain_context", "brain_recall"):
            cases.append((tool, dict(query="Kongi", **opts)))
    for query in ("Explain photosynthesis", "이전 작업", "how many launches?", "몇 번 갔어?",
                  "PREVİOUS work", "my\u001cwork"):
        for policy in ("auto", "always", "never"):
            cases.append(("brain_context", dict(query=query, policy=policy)))
    for opts in ({"policy": "never", "recent": True}, {"max_chars": 256}, {"max_chars": 600},
                 {"recent": True, "max_chars": 1000}):
        cases.append(("brain_context", dict(query="Kongi", **opts)))
    for opts in ({}, {"entity": "AUTH MODULE"}, {"entity": "사는 곳"}, {"entity": "missing"},
                 {"entity": "module"}, {"source": "bad format"},
                 {"source": "C:/fixtures/s.jsonl:8"}, {"source": "C:/fixtures/s.jsonl:0", "limit": 1},
                 {"source": "C:/fixtures/s.jsonl:10", "scopes": ["global"]},
                 {"source": "missing:2"}, {"entity": "AUTH MODULE", "scopes": ["missing"]}):
        cases.append(("brain_recall", opts))
    try:
        began = time.monotonic()
        while not (HOME / "core.json").exists():
            if core.poll() is not None or time.monotonic() - began > 60:
                raise RuntimeError("core did not start")
            time.sleep(.05)
        rust = Client(path=HOME / "core.json", timeout=60)
        python = Client(timeout=60)

        def compare(tool, args):
            expected = python.ask(op="tool", name=tool, args=args)["result"]
            answer = rust.ask(op="tool", name=tool, args=args)
            actual = answer.get("result", answer)
            def matches(reference):
                if not same(reference.get("structuredContent"), actual.get("structuredContent")):
                    return False
                return (same(json.loads(reference["content"][0]["text"]), json.loads(actual["content"][0]["text"]))
                        and {k: v for k, v in reference.items() if k not in ("content", "structuredContent")} == {
                            k: v for k, v in actual.items() if k not in ("content", "structuredContent")})

            ok = matches(expected)
            if not ok and "--librarian" in sys.argv and "result" in answer:
                with mock.patch("turnbook.librarian.reorder", lambda q, turns: turns):
                    plain = python.ask(op="tool", name=tool, args=args)["result"]
                if matches(plain):
                    deadline_fallbacks.append(len(checks) + 1)
                    ok = True
            checks.append(ok)
            print(f"{len(checks)} {tool} {json.dumps(args, ensure_ascii=True)} {'same' if ok else 'DIFF'}", flush=True)
            if not ok:
                (HOME / f"diff-{len(checks)}.json").write_text(json.dumps({"python": expected, "rust": actual}, ensure_ascii=False, indent=2), encoding="utf-8")

        for tool, args in cases:
            compare(tool, args)
        status = HOME / "automatic-capture/status.json"
        status.parent.mkdir()
        for content in ({"warnings": ["fixture source stopped"]},
                        {"completed_at": "2026-01-01T12:30:00", "warnings": ["source unavailable"]},
                        {"completed_at": "2026-01-01"},
                        {"completed_at": "bad date"}):
            status.write_text(json.dumps(content), encoding="utf-8")
            compare("brain_context", {"query": "Kongi"})
        status.unlink()
        # Unsupported shapes retain the Python SDK's validation/coercion and ISO handling.
        front = ROOT / "native/target/release" / ("turnbook-mcp.exe" if os.name == "nt" else "turnbook-mcp")
        for tool, args in [
            ("brain_work_status", {}),
            ("brain_work_status", {"workspace": 42}),
            ("brain_work_status", {"workspace": "C:/fixtures", "task": 42}),
            ("brain_context", {"query": ""}),
            ("brain_context", {"query": "Kongi", "policy": "AUTO"}),
            ("brain_context", {"query": "Kongi", "max_chars": 255}),
            ("brain_recall", {"query": "Kongi", "limit": 0}),
            ("brain_recall", {"query": "Kongi", "scopes": [" "]}),
            ("brain_recall", {"source": "C:/fixtures/s.jsonl:٨"}),
            ("brain_recall", {"query": "Kongi", "since": "20261006"}),
            ("brain_context", {"query": "Kongi", "around": "2026-W40-4"}),
            ("brain_context", {"query": "Kongi", "as_of": "2026-10-01"}),
        ]:
            refused = rust.ask(op="tool", name=tool, args=args)
            expected = python.ask(op="tool", name=tool, args=args)["result"]
            done = subprocess.run([str(front)], input=json.dumps({"jsonrpc": "2.0", "id": 1,
                "method": "tools/call", "params": {"name": tool, "arguments": args}}).encode() + b"\n",
                capture_output=True, env={**env, "TURNBOOK_PYTHON": ""}, timeout=40)
            actual = json.loads(done.stdout)["result"]
            ok = refused.get("error") == "unsupported_tool" and same(expected, actual)
            checks.append(ok)
            print(f"{len(checks)} fallback {tool} {json.dumps(args)} {'same' if ok else 'DIFF'}", flush=True)
        CONFIG.write_text(json.dumps({"librarian": False}))
        compare("brain_context", {"query": "Kongi"})
        # Stage 4 pulls configured sharing and still answers when a hub is offline.
        # Real local-hub initialization/reuse is compared in rust_sharing_pg_check.py.
        for config in ({"memory_folder": str(HOME / "shared")},
                       {"memory_folder": str(HOME / "other-empty-shared")},
                       {"memory_folder": "postgresql://127.0.0.1:1/offline"}):
            CONFIG.write_text(json.dumps(config))
            for tool in ("brain_recall", "brain_context"):
                compare(tool, {"query": "Kongi"})
        CONFIG.write_text("{}")
        other = rust.ask(op="tool", db=str(HOME / "other.sqlite"), name="brain_context", args={"query": "Kongi"})
        checks.append(other.get("error") == "other_store")
    finally:
        if python:
            python.close()
        if rust:
            rust.close()
        core.stdin.close()
        core.wait(10)
        service.listener.close()
    print(f"{sum(checks)}/{len(checks)} equal; deadline fallbacks: {deadline_fallbacks}; artifacts: {HOME}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
