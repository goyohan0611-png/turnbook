"""The first stage under the librarian: how often the answer is among the candidates it gets,
and how the librarian does on the product's own candidates instead of a word-only pool.

LoCoMo (never trained on): every turn of a conversation is embedded once (EmbeddingGemma, the
shipped model); per question three candidate lists: words, meaning, and both fused by reciprocal
rank (as the product's search). LongMemEval_S: the shipped pipeline's own 30 candidates per
question, in its order (runs/graph-v9.14-full500-mpnet8-gemma/spans.jsonl, the 91.8% run), the
answer marked where a candidate is a has_answer turn of that session.
Measured: answer among the first 10 / 20 / 30 candidates, then the librarian re-ordering the first
10 / 20 of the fused (or shipped) list: answer first / in 3 / in 5. Below normal priority.

    python research/librarian_pool_probe.py [--model runs/librarian-model/round2]
Output: runs/librarian-probe/pool.json
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import os
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "runs/librarian-probe"
CHARS = 800


def recall(lists, k):
    return round(sum(any(g for _, g in items[:k]) for items in lists) / len(lists), 3)


def first(orders, k):
    return round(sum(any(g for _, g in o[:k]) for o in orders) / len(orders), 3)


def fuse(*rankings, c=60, weights=None):
    """Reciprocal-rank fusion of lists of (text, gold): high in both beats high in one.
    weights: one per ranking (default all 1)."""
    score, keep = {}, {}
    for ranking, weight in zip(rankings, weights or [1] * len(rankings)):
        for rank, (text, gold) in enumerate(ranking):
            score[text] = score.get(text, 0) + weight / (c + rank + 1)
            keep[text] = gold
    return [(t, keep[t]) for t in sorted(score, key=score.get, reverse=True)]


def sweep(items, librarian, out):
    """The word list's weight in the fusion, chosen on LoCoMo's first five conversations and
    reported on the other five (never chosen on): a weight fitted to the whole set would be
    fitted to the benchmark."""
    halves = {"choose": [i for i in items if i["conv"] < 5],
              "report": [i for i in items if i["conv"] >= 5]}
    weights = [0, 0.25, 0.5, 0.75, 1]
    choose = {w: recall([fuse(i["words"], i["meaning"], weights=[w, 1])
                         for i in halves["choose"]], 10) for w in weights}
    best = max(weights, key=lambda w: (choose[w], -w))
    result = {"choose_answer_in_10": choose, "chosen_word_weight": best}
    for w in sorted({best, 1}):                 # chosen and the shipped equal weights
        part = halves["report"]
        pools = [fuse(i["words"], i["meaning"], weights=[w, 1])[:10] for i in part]
        orders = []
        for item, pool in zip(part, pools):
            scores = librarian.predict([(item["question"], t) for t, _ in pool], batch_size=8)
            orders.append([pool[j] for j in sorted(range(len(pool)), key=lambda j: -scores[j])])
        result[f"report_word_weight_{w}"] = {"answer_in_10": recall(pools, 10),
                                             "first_stage": first(pools, 1),
                                             "librarian": {k: first(orders, k)
                                                           for k in (1, 3, 5)}}
        print(json.dumps({w: result[f"report_word_weight_{w}"]}), flush=True)
    (out / "pool-sweep.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


def locomo_lists(embedder):
    from librarian_probe import words
    path = Path(__file__).resolve().parent / "external/locomo/locomo10.json"
    if not path.exists():
        path = HERE / "external/locomo/locomo10.json"
    out = []
    for n, c in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        conv = c["conversation"]
        turns = [(f"[{conv.get(key + '_date_time', '')}] {t['speaker']}: {t['text']}"[:CHARS],
                  t["dia_id"]) for key in conv if re.fullmatch(r"session_[0-9]+", key)
                 for t in conv[key]]
        vectors = embedder.embed([t for t, _ in turns])
        bags = [set(words(t)) for t, _ in turns]
        for qa in c["qa"]:
            evidence = set(qa.get("evidence") or [])
            if not evidence or "question" not in qa:
                continue
            marked = [(t, d in evidence) for t, d in turns]
            asked = set(words(qa["question"]))
            df = {w: sum(w in b for b in bags) for w in asked}
            by_words = sorted(range(len(turns)), key=lambda i: -sum(
                math.log(len(turns) / df[w]) for w in asked & bags[i] if df[w]))
            q = embedder.embed_query(qa["question"])
            by_meaning = sorted(range(len(turns)), key=lambda i: -sum(
                a * b for a, b in zip(q, vectors[i])))
            w_list = [marked[i] for i in by_words[:100]]
            m_list = [marked[i] for i in by_meaning[:100]]
            out.append({"conv": n, "question": qa["question"], "words": w_list,
                        "meaning": m_list,
                        "fused": fuse(w_list, m_list)})
    return out


def longmemeval_lists():
    from state_layer_eval import DATA
    rows = {r["question_id"]: r for r in json.loads(DATA.read_text(encoding="utf-8"))}
    spans = HERE / "runs/graph-v9.14-full500-mpnet8-gemma/spans.jsonl"
    out = []
    for line in spans.read_text(encoding="utf-8").split(chr(10)):
        if not line.strip():
            continue
        packet = json.loads(line)
        row = rows.get(packet["question_id"])
        if row is None or row["question_id"].endswith("_abs"):
            continue
        answers = {}
        for sid, session in zip(row["haystack_session_ids"], row["haystack_sessions"]):
            answers[sid] = [" ".join(t["content"].split()) for t in session if t.get("has_answer")]

        def gold(p):
            text = " ".join(p["text"].split())[:200]
            return any(text and text in a for a in answers.get(p["session_id"], []))
        out.append({"question": row["question"],
                    "shipped": [(p["text"][:CHARS], gold(p)) for p in packet["passages"]]})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/librarian-model/round2")
    parser.add_argument("--sweep", action="store_true", help="LoCoMo word weight, halves")
    args = parser.parse_args()
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    import tempfile

    from sentence_transformers import CrossEncoder
    import torch
    torch.set_num_threads(3)
    from turnbook.local_embedder import LocalEmbedder
    embedder = LocalEmbedder(Path(tempfile.mkdtemp()) / "pool.json")   # a throwaway cache
    report = {"model": args.model}
    if args.sweep:
        librarian = CrossEncoder(str(HERE / args.model), max_length=256, device="cpu")
        OUT.mkdir(parents=True, exist_ok=True)
        sweep(locomo_lists(embedder), librarian, OUT)
        return
    lists = {"locomo": locomo_lists(embedder), "longmemeval": longmemeval_lists()}
    for data, items in lists.items():
        names = ["words", "meaning", "fused"] if data == "locomo" else ["shipped"]
        report[data] = {"questions": len(items), "answer_in_candidates": {
            n: {k: recall([i[n] for i in items], k) for k in (10, 20, 30)} for n in names}}
        print(data, json.dumps(report[data]), flush=True)
    librarian = CrossEncoder(str(HERE / args.model), max_length=256, device="cpu")
    for data, items in lists.items():
        base = "fused" if data == "locomo" else "shipped"
        report[data]["first_stage_order"] = {k: first([i[base] for i in items], k)
                                             for k in (1, 3, 5)}
        for top in (10, 20):
            orders = []
            for item in items:
                pool = item[base][:top]
                scores = librarian.predict([(item["question"], t) for t, _ in pool],
                                           batch_size=8)
                orders.append([pool[i] for i in sorted(range(len(pool)),
                                                       key=lambda i: -scores[i])])
            report[data][f"librarian@{top}"] = {k: first(orders, k) for k in (1, 3, 5)}
            print(data, top, json.dumps(report[data][f"librarian@{top}"]), flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "pool.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
