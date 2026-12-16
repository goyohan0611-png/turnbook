"""The whole hook packet in Rust (native/core, stage 2) against inject.context as the capture
service builds it: a throwaway store with conversations (Korean, English, long turns, the
assistant's turns) and saved memories (facts that changed, rules), embedded by the real model;
the same packet text for every question, without and with the librarian.

    python research/rust_packet_check.py
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["TURNBOOK_HOME"] = tempfile.mkdtemp(prefix="packet-check-")
os.environ["TURNBOOK_DB"] = str(Path(os.environ["TURNBOOK_HOME"]) / "brain.sqlite")
import onnxruntime  # noqa: E402
from turnbook import inject, librarian, mcp_server  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.local_embedder import chosen_model, default_embedder, model_paths  # noqa: E402
from turnbook.warmup import warm_turns  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / "examples" / ("packet_check" + (".exe" if os.name == "nt" else ""))
LIBRARIAN = ROOT / "research" / "runs" / "librarian-model" / "round2-onnx"
TURNS = [
    ("user", "우리 강아지 콩이는 골든 리트리버야. 산책을 좋아해."),
    ("assistant", "콩이가 골든 리트리버군요! 산책은 하루에 두 번 정도가 좋아요."),
    ("user", "The launch moved to Friday after the design review."),
    ("user", "제주도 여행은 다음 달로 미뤘어, 비행기 표가 비싸서"),
    ("user", "I started guitar lessons on Tuesdays with a teacher named Mina."),
    ("user", "Rust 로 전부 바꿀까? 설치도 빨라지고 실행도 빨라지잖아"),
    ("assistant", "Rust로 바꾸면 설치가 단순해지지만 검색 속도는 거의 그대로입니다."),
    ("user", "회의록: 예산은 3천만원으로 확정, 디자인 시안은 다음 주 수요일까지"),
    ("user", "long notes " * 120 + "the hidden detail is the blue whale codeword at the very end"),
    ("user", "콩이 사료는 로얄캐닌으로 바꿨어"),
    ("user", "my sister's birthday dinner is at the Italian place downtown on the 14th"),
    ("user", "예산 얼마로 정했지?"),
]
MEMORIES = [
    {"content": "모든 답변은 한국어로 해.", "memory_type": "rule"},
    {"content": "User lives in Seoul.", "about": "user", "attribute": "city",
     "effective_at": "2026-01-01T00:00:00"},
    {"content": "User moved to Busan.", "about": "user", "attribute": "city",
     "effective_at": "2026-09-01T00:00:00"},
    {"content": "Kongi is a golden retriever, born 2021.", "title": "Kongi"},
    {"content": "Project Turnbook moves to Rust stage by stage.", "memory_type": "decision"},
]
QUESTIONS = ["반려견 품종이 뭐였지?", "when is the launch?", "여행 계획 어떻게 됐어",
             "what instrument am I learning?", "예산 얼마로 정했지?", "blue whale codeword",
             "where do I live now?", "Kongi", "Rust로 바꾸면 빨라져?", "콩이 뭐 먹어?",
             "오늘 날씨 어때?", "", "   ", "x" * 1500 + " 예산"]


def store(db):
    from turnbook.brain_service import BrainService, Client
    with ConversationMemoryStore(db) as conversations:
        for i, (role, text) in enumerate(TURNS):
            when = f"2026-10-{1 + i:02d}T10:00:00"
            conversations.record({
                "turn_id": f"t{i}", "client": "claude-code", "client_session_id": f"s{i // 3}",
                "scope": "global", "role": role, "content_redacted": text,
                "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "source_path": "C:/Users/x/.claude/projects/p/s.jsonl", "source_ordinal": i,
                "happened_at": when, "known_at": when, "cwd": "C:/p"})
    service = BrainService(db).start()
    client = Client()
    for memory in MEMORIES:
        client.ask(op="tool", name="brain_remember", args=memory)
    client.close()
    service.listener.close()


def main():
    model = chosen_model()
    db = Path(os.environ["TURNBOOK_DB"])
    store(db)
    embedder = default_embedder(db)
    warm_turns(db, limit=1000, embedder=embedder)
    # the memories' vectors as the service would have them after a first question
    texts = []
    from turnbook.local_brain import LocalBrainStore
    with LocalBrainStore(db) as brain:
        texts = [m["title"] + "\n" + m["content"] for m in brain.newest(as_of=mcp_server._now())]
    embedder.embed(texts)
    embedder.flush()
    tokenizer, onnx = model_paths(model)
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll"),
           "TURNBOOK_LIBRARIAN_WAIT": "60"}
    total = same = 0
    for arm in ("plain", "librarian"):
        if arm == "librarian":
            folder = librarian.folder()
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("model.int8.onnx", "tokenizer.json"):
                (folder / name).write_bytes((LIBRARIAN / name).read_bytes())
            librarian.IN_SERVICE = True
            librarian._session()
            librarian.LOCAL_WAIT = 60            # here: always its answer, never "too slow"
        now = mcp_server._now()
        python = [inject.context(q, database=db, embedder=embedder) for q in QUESTIONS]
        done = subprocess.run([str(EXE), str(db), tokenizer, onnx, model,
                               str(librarian.folder()) if arm == "librarian" else "-", now],
                              input=json.dumps(QUESTIONS).encode(), capture_output=True, env=env,
                              timeout=600)
        if done.returncode:
            print(done.stderr.decode("utf-8", "replace")[-2000:])
            sys.exit(1)
        rust = json.loads(done.stdout)
        for q, p, r in zip(QUESTIONS, python, rust):
            # the "Now:" line is the minute each side read the clock
            p, r = (x.split("\n", 3)[-1] if x else x for x in (p, r))
            total += 1
            same += p == r
            print(f"{arm:9} {q[:28]!r:32} {'same' if p == r else 'DIFF'}  ({len(p)} chars)")
            if p != r:
                print("  python:", p[:600].replace("\n", " | "))
                print("  rust:  ", r[:600].replace("\n", " | "))
    print(f"{same}/{total} packets the same")


if __name__ == "__main__":
    main()
