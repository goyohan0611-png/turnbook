"""The Rust word handling and re-ranker (native/core, stage 2) against Python's: search_terms on
Korean/English/mixed questions, and rerank on random pools drawn from a mixed set of turns.

    python research/rust_rerank_check.py
"""
from pathlib import Path
import json
import os
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from turnbook import mcp_server  # noqa: E402
from turnbook.local_embedder import LOCAL_MODEL  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / "examples" / ("rerank_check" + (".exe" if os.name == "nt" else ""))
QUESTIONS = ["콩이 어디 갔지?", "Caroline은 모임에 언제 갔어?", "When did Melanie paint a sunrise?",
             "제주도에서 뭐 먹었지", "Rust로 바꾸면 설치가 빨라져?", "STRASSE straße 주소",
             "what's my sister's favourite café?", "모임에서 이랑 처럼 보다", "x", "2026년 예산은?", "किताब कहाँ है", "naïve café ½ ²"]
TEXTS = ["우리 강아지 콩이를 데리고 제주도에 갔어", "콩이는 골든 리트리버야", "Caroline went to the "
         "LGBTQ support group on 7 May", "Melanie painted a sunrise in 2022", "제주도에서 흑돼지를 먹었어",
         "Rust 로 바꾸면 설치도 빨라지고 실행도 빨라져", "my sister loves the café on Straße 5",
         "모임에는 늦게 갔어", "2026년 예산은 3천만원", "the meeting moved to Friday", "Café au lait",
         "모임이 끝나고 집에 왔어", "support group meeting notes", "sunrise sunset painting class",
         "मेरी किताब मेज़ पर है", "unrelated words here"]


def pool(rng, n):
    picks = rng.sample(range(len(TEXTS)), n)
    return [{"turn_id": f"t{i}", "client_session_id": f"s{i % 4}", "content": TEXTS[i][:30],
             "full": TEXTS[i], "similarity": round(rng.random(), 4)} for i in picks]


def main():
    rng = random.Random(11)
    cases = []
    for q in QUESTIONS:
        for _ in range(20):
            meaning = pool(rng, rng.randint(0, 9))
            words = [{k: v for k, v in t.items() if k != "similarity"}
                     for t in pool(rng, rng.randint(0, 9))]
            cases.append({"query": q, "meaning": meaning, "words": words,
                          "limit": rng.randint(1, 12), "model": LOCAL_MODEL})
    import os
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"]}
    done = subprocess.run([str(EXE)], input=json.dumps(cases).encode(), capture_output=True,
                          timeout=120, env=env)
    rust = json.loads(done.stdout)
    from turnbook.conversation_memory import search_terms
    terms_same = order_same = 0
    for case, got in zip(cases, rust):
        terms_same += search_terms(case["query"]) == got["terms"]
        python = [t["turn_id"] for t in mcp_server.rerank(case["query"], case["meaning"],
                                                         case["words"], limit=case["limit"])]
        if python == got["order"]:
            order_same += 1
        else:
            print("DIFF", case["query"], python, got["order"])
    print(f"search_terms same {terms_same}/{len(cases)}, rerank order same {order_same}/{len(cases)}")
    sys.exit(0 if terms_same == order_same == len(cases) else 1)


if __name__ == "__main__":
    main()
