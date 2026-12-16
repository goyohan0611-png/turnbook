"""The Rust search by meaning (native/core, stage 2) against mcp_server.semantic_turns on a
throwaway store embedded by the real model: the same turns, order and similarities.

    python research/rust_meaning_check.py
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
os.environ["TURNBOOK_HOME"] = tempfile.mkdtemp(prefix="meaning-check-")
import onnxruntime  # noqa: E402
from turnbook import mcp_server  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.local_embedder import chosen_model, default_embedder, model_paths  # noqa: E402
from turnbook.warmup import warm_turns  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / "examples" / ("meaning_check" + (".exe" if os.name == "nt" else ""))
TURNS = ["우리 강아지 콩이는 골든 리트리버야. 산책을 좋아해.",
         "The launch moved to Friday after the design review.",
         "제주도 여행은 다음 달로 미뤘어, 비행기 표가 비싸서",
         "I started guitar lessons on Tuesdays with a teacher named Mina.",
         "Rust 로 전부 바꿀까? 설치도 빨라지고 실행도 빨라지잖아",
         "My sister's birthday dinner is at the Italian place downtown.",
         "회의록: 예산은 3천만원으로 확정, 디자인 시안은 다음 주 수요일까지",
         "long " * 300 + "the hidden detail is the blue whale codeword at the very end"]
QUESTIONS = ["반려견 품종이 뭐였지?", "when is the launch?", "여행 계획 어떻게 됐어",
             "what instrument am I learning?", "예산 얼마로 정했지?", "blue whale codeword"]


def main():
    model = chosen_model()
    db = Path(os.environ["TURNBOOK_HOME"]) / "brain.sqlite"
    with ConversationMemoryStore(db) as store:
        for i, text in enumerate(TURNS):
            when = f"2026-10-{1 + i:02d}T10:00:00Z"
            store.record({"turn_id": f"t{i}", "client": "claude-code", "client_session_id": "s",
                          "scope": "global", "role": "user", "content_redacted": text,
                          "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
                          "source_path": "check", "source_ordinal": i, "happened_at": when,
                          "known_at": when, "cwd": "C:/p"})
    embedder = default_embedder(db)
    warm_turns(db, limit=1000, embedder=embedder)
    embedder.flush()
    tokenizer, onnx = model_paths(model)
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll")}
    same = True
    for q in QUESTIONS:
        python = [(t["turn_id"], t["similarity"], t["span"][0])
                  for t in mcp_server.semantic_turns(db, q, limit=50, embedder=embedder)]
        done = subprocess.run([str(EXE), str(db), tokenizer, onnx, model, q],
                              capture_output=True, env=env, timeout=300)
        if done.returncode:
            print(done.stderr.decode("utf-8", "replace")[-1500:])
            sys.exit(1)
        rust = [(t, round(s, 4), start) for t, s, start in json.loads(done.stdout)]
        order = [t for t, _, _ in python] == [t for t, _, _ in rust]
        gap = max(abs(a[1] - b[1]) for a, b in zip(python, rust))
        # the same piece, or two pieces with the same text (an exact tie: numpy's BLAS breaks
        # it by rounding noise, Rust by the earlier piece)
        text = dict((f"t{i}", t) for i, t in enumerate(TURNS))
        close = gap < 1.5e-4 and all(
            a[2] == b[2] or text[a[0]][a[2]:a[2] + 500] == text[b[0]][b[2]:b[2] + 500]
            for a, b in zip(python, rust))                       # 4-digit rounding
        same &= order and close
        if not close:
            print("   ", [(a, b) for a, b in zip(python, rust) if a != b])
        print(f"{q!r:30} top {python[0][0]}/{rust[0][0]}  order {'same' if order else 'DIFF'}"
              f"  scores {'same' if close else 'DIFF'}  max gap {gap:.5f}")
    print("all the same" if same else "DIFFERENT")


if __name__ == "__main__":
    main()
