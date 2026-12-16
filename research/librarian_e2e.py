"""End to end: does the librarian's packet answer more questions? LongMemEval_S, the shipped
pipeline's packets (runs/graph-v9.14-full500-mpnet8-gemma/spans.jsonl, the 91.8% run).

Two arms, the same reader and judge (the Codex CLI, isolated: state_layer_eval.codex), the same
answer prompt (longmemeval_retrieval_executor.ANSWER_PROMPT) and the official judge prompt:
  shipped    the packet's first PACKET passages, in the shipped order
  librarian  its first 10 put in the librarian's order (the product's int8 ONNX model, as
             turnbook.librarian runs it), then the first PACKET
Abstention questions are in: with no answer, the arm that hands over less noise can say so.

    python research/librarian_e2e.py answer [--n 100] [--jobs 3]
    python research/librarian_e2e.py judge  [--jobs 3]
    python research/librarian_e2e.py report
Output: runs/librarian-e2e/{answers,judged}.jsonl, report.json
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import random
import re
import sys
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
OUT = HERE / "runs/librarian-e2e"
PACKET = 5
ONNX = HERE / "runs/librarian-model/round2-onnx"
_write = threading.Lock()


def load(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split(chr(10)) if x.strip()]


def append(path, row):
    with _write, open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def questions(n):
    from state_layer_eval import DATA
    rows = {r["question_id"]: r for r in json.loads(DATA.read_text(encoding="utf-8"))}
    spans = HERE / "runs/graph-v9.14-full500-mpnet8-gemma/spans.jsonl"
    packets = [p for p in load(spans) if p["question_id"] in rows]
    random.Random(0).shuffle(packets)
    return [(rows[p["question_id"]], p) for p in packets[:n]]


def _librarian():
    from turnbook import librarian
    librarian.folder = lambda: ONNX                    # the exported model, not ~/.turnbook
    librarian.IN_SERVICE = True
    librarian.LOCAL_WAIT = 30.0                        # an evaluation: never cut short
    librarian._session()
    return librarian


def _turns(passages, keep_session=True):
    return [{"content": p["text"], "role": p.get("speaker", "user"),
             "happened_at": p.get("session_date", ""), "p": p,
             # without a session every turn counts as its own: the first, unspread arm
             **({"session_id": p["session_id"]} if keep_session else {})} for p in passages]


def librarian_order(question, passages):
    """The first 10 in the librarian's order, one per passage (no spreading: the first arm)."""
    return [t["p"] for t in _librarian().reorder(question, _turns(passages, False))]


def answer(args):
    from state_layer_eval import codex
    import longmemeval_retrieval_executor as pipe
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "answers.jsonl"
    done = {(r["question_id"], r["arm"]) for r in load(path)}
    jobs = []
    for row, packet in questions(args.n):
        arms = {"shipped": packet["passages"][:PACKET],
                "librarian": librarian_order(row["question"], packet["passages"])[:PACKET],
                "shipped10": packet["passages"][:10],
                "librarian10": librarian_order(row["question"], packet["passages"])[:10]}
        arms = {a: p for a, p in arms.items() if a in args.arms.split(",")}
        jobs += [(row, arm, passages) for arm, passages in arms.items()
                 if (row["question_id"], arm) not in done]

    def work(job):
        row, arm, passages = job
        supplied = {"question_date": row["question_date"], "question": row["question"],
                    "evidence_passages": passages}
        prompt = (pipe.ANSWER_PROMPT + "\n\nReply with one JSON object {\"answer\": \"...\", "
                  "\"abstained\": true|false} and nothing else.\n\n"
                  + json.dumps(supplied, ensure_ascii=False))
        try:
            reply = codex(prompt, effort="low")
        except Exception as error:
            print(row["question_id"], arm, "failed:", str(error)[:200], flush=True)
            return
        match = re.search(r"\{.*\}", reply, re.S)
        try:
            parsed = json.loads(match[0]) if match else {"answer": reply}
        except ValueError:
            parsed = {"answer": reply}
        append(path, {"question_id": row["question_id"], "arm": arm,
                      "answer": parsed.get("answer", ""), "abstained": parsed.get("abstained"),
                      "passages": len(passages)})
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(work, jobs))


def judge(args):
    from official_judge_v073 import get_anscheck_prompt
    from state_layer_eval import codex, rows
    data = rows()
    path = OUT / "judged.jsonl"
    done = {(r["question_id"], r["arm"]) for r in load(path)}
    todo = [a for a in load(OUT / "answers.jsonl") if (a["question_id"], a["arm"]) not in done]

    def work(item):
        row = data[item["question_id"]]
        kind = row["question_type"] + ("_abs" if row["question_id"].endswith("_abs") else "")
        try:
            reply = codex(get_anscheck_prompt(kind, row["question"], row["answer"],
                                              item["answer"]), effort="low")
        except Exception as error:
            print(item["question_id"], "judge failed:", str(error)[:200], flush=True)
            return
        append(path, {"question_id": item["question_id"], "arm": item["arm"],
                      "type": row["question_type"], "label": "yes" in reply.lower()})
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(work, todo))


def report(args):
    judged = {(r["question_id"], r["arm"]): r for r in load(OUT / "judged.jsonl")}
    arms = [a for a in ("shipped", "librarian", "shipped10", "librarian10")
            if any(k[1] == a for k in judged)]
    every = sorted({q for q, _ in judged if all((q, a) in judged for a in arms)})
    result = {"questions": len(every), "packet": PACKET}
    sizes = {}
    for answer in load(OUT / "answers.jsonl"):
        sizes.setdefault(answer["arm"], []).append(answer.get("passages", PACKET))
    for arm in arms:
        result[arm] = {"right": round(sum(judged[(q, arm)]["label"] for q in every)
                                      / max(len(every), 1), 3),
                       "passages_mean": round(sum(sizes.get(arm, [PACKET]))
                                              / max(len(sizes.get(arm, [1])), 1), 1)}
        if arm != "shipped":
            result[arm]["gained"] = sorted(q for q in every if judged[(q, arm)]["label"]
                                           and not judged[(q, "shipped")]["label"])
            result[arm]["lost"] = sorted(q for q in every if judged[(q, "shipped")]["label"]
                                         and not judged[(q, arm)]["label"])
    (OUT / "report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["answer", "judge", "report"])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--arms", default="shipped,librarian,shipped10,librarian10")
    arguments = parser.parse_args()
    globals()[arguments.stage](arguments)
