"""Which local re-ranking model could be the librarian? docs/design/librarian.md (to come).

LongMemEval_S marks the turns that hold each answer (has_answer). Per question: a pool of the
30 turns sharing the most words with it (a cheap first stage, as the hook's word search), then
each model orders that pool. Measured: the answer turn in the first 1 / 3 / 5 (of questions whose
pool holds one), seconds per question (30 pairs, this PC's CPU, below normal priority) and the
process's memory. Baselines: the word order itself and EmbeddingGemma's similarity (the meaning
signal the shipped re-ranker leans on).

    python research/librarian_probe.py [--n 60] [--models mmarco@10,bge@10:int8,qwen]
Output: runs/librarian-probe/report.json
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import os
import random
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
OUT = HERE / "runs/librarian-probe"
POOL, CHARS = 30, 800
MODELS = {   # all Apache-2.0, multilingual (Korean included)
    "mmarco": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "bge": "BAAI/bge-reranker-v2-m3",
    "qwen": "Qwen/Qwen3-Reranker-0.6B",
}
WORD = re.compile(r"[^\W_]{2,}")
STOP = set("the a an of to in on at for and or is are was were be do did what when where who "
           "which how that this with from by as it my i me you your have has had".split())


def words(text):
    return [w for w in WORD.findall(text.casefold()) if w not in STOP]


def pools(n, seed=0):
    from state_layer_eval import DATA
    rows = [r for r in json.loads(DATA.read_text(encoding="utf-8"))
            if not r["question_id"].endswith("_abs")]
    random.Random(seed).shuffle(rows)
    out = []
    for row in rows[:n]:
        turns = [(t["content"][:CHARS], bool(t.get("has_answer")))
                 for s in row["haystack_sessions"] for t in s if t["content"].strip()]
        out.append(pool(row["question_id"], row["question_type"], row["question"], turns))
    return out


def pool(qid, kind, question, turns):
    """The POOL turns sharing the most (rare) words with the question, gold marks kept."""
    asked = set(words(question))
    df = {}
    for text, _ in turns:
        for w in set(words(text)) & asked:
            df[w] = df.get(w, 0) + 1

    def score(text):
        return sum(math.log(len(turns) / df[w]) for w in asked & set(words(text)))
    ranked = sorted(turns, key=lambda t: score(t[0]), reverse=True)[:POOL]
    return {"id": qid, "type": kind, "question": question, "texts": [t for t, _ in ranked],
            "gold": [g for _, g in ranked]}


def pools_locomo(n):
    """LoCoMo (never trained on): each question's evidence dialogue ids are the gold turns,
    the pool comes from its whole conversation. Questions without evidence are left out."""
    path = Path(__file__).resolve().parent / "external/locomo/locomo10.json"
    if not path.exists():
        path = HERE / "external/locomo/locomo10.json"
    out = []
    for c in json.loads(path.read_text(encoding="utf-8")):
        conv = c["conversation"]
        turns = [(f"[{conv.get(key + '_date_time', '')}] {t['speaker']}: {t['text']}"[:CHARS],
                  t["dia_id"]) for key in conv if re.fullmatch(r"session_\d+", key)
                 for t in conv[key]]
        for i, qa in enumerate(c["qa"]):
            evidence = set(qa.get("evidence") or [])
            if evidence and "question" in qa:
                out.append(pool(f"{c['sample_id']}-{i}", qa.get("category"), qa["question"],
                                [(text, dia in evidence) for text, dia in turns]))
    return out[:n] if n else out


def hits(orders, items):
    """Of every question (an answer outside the pool counts as a miss)."""
    return {f"at{k}": round(sum(any(it["gold"][i] for i in o[:k]) for o, it in
                                zip(orders, items)) / len(items), 3) for k in (1, 3, 5)}


def int8(model):
    """Linear layers in 8 bits (torch dynamic quantization): smaller and faster on a CPU."""
    import torch
    return torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def cross_encoder(name, small=False):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(MODELS.get(name, str(HERE / name)), max_length=256,   # or a trained
                         device="cpu")                                          # folder
    if small:
        model = int8(model)          # the whole wrapper: setting .model adds a second module
    return lambda q, texts: list(model.predict([(q, t) for t in texts], batch_size=8))


def qwen(small=False):
    """Qwen3-Reranker: a yes/no judgement of a causal LM (its model card's prompt)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(MODELS["qwen"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODELS["qwen"]).eval()
    if small:
        model = int8(model)
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    head = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
            "Query and the Instruct provided. Note that the answer can only be \"yes\" or "
            "\"no\".<|im_end|>\n<|im_start|>user\n")
    tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    task = "Given a question about the user's past conversations, find the turn that answers it"

    def score(q, texts):
        out = []
        for i in range(0, len(texts), 8):
            # the document is cut, never the prompt's end: the answer is read at the last token
            cut = [tok.decode(tok(t, add_special_tokens=False)["input_ids"][:200])
                   for t in texts[i:i + 8]]
            batch = [f"{head}<Instruct>: {task}\n<Query>: {q}\n<Document>: {t}{tail}"
                     for t in cut]
            enc = tok(batch, padding=True, return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, no], logits[:, yes]], dim=1)
            out += torch.log_softmax(pair, dim=1)[:, 1].exp().tolist()
        return out
    return score


def gemma():
    import tempfile

    from turnbook.local_embedder import LocalEmbedder
    embedder = LocalEmbedder(Path(tempfile.mkdtemp()) / "probe.json")   # a throwaway cache

    def score(q, texts):
        asked, vectors = embedder.embed_query(q), embedder.embed(texts)
        return [sum(a * b for a, b in zip(asked, v)) for v in vectors]
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="0: every question")
    parser.add_argument("--data", choices=["longmemeval", "locomo"], default="longmemeval")
    parser.add_argument("--no-gemma", action="store_true",
                        help="skip the EmbeddingGemma baseline (14 s a question here)")
    parser.add_argument("--models", default="mmarco,bge,qwen",
                        help="name[@pool][:int8], e.g. bge@10:int8; pool 30 by default")
    args = parser.parse_args()
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    import torch
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    items = pools_locomo(args.n) if args.data == "locomo" else pools(args.n or 10**6)
    report = {"questions": len(items), "pool": POOL,
              "answer_in_pool": {p: round(sum(any(i["gold"][:p]) for i in items) / len(items), 3)
                                 for p in (10, 15, 30)},
              "words": {p: hits([list(range(p))] * len(items), items) for p in (10, 30)}}
    path = OUT / ("report.json" if args.data == "longmemeval" else "report-locomo.json")
    if path.exists():                # scores kept only for the same questions
        kept = json.loads(path.read_text(encoding="utf-8"))
        if kept.get("questions") == report["questions"] and kept.get("pool") == POOL:
            report = {**kept, **report}
    for spec in [*([] if args.no_gemma else ["gemma@30"]), *args.models.split(",")]:
        if spec in report.get("models", {}):
            continue
        name, _, rest = spec.partition("@")
        pool, _, mode = (rest or str(POOL)).partition(":")
        pool, small = int(pool), mode == "int8"
        rss = psutil.Process().memory_info().rss
        began = time.time()
        try:
            score = (gemma() if name == "gemma" else qwen(small) if name == "qwen"
                     else cross_encoder(name, small))
        except Exception as error:
            print(spec, "could not load:", error, flush=True)
            continue
        load = round(time.time() - began, 1)
        orders, seconds = [], []
        for item in items:
            began = time.time()
            scores = score(item["question"], item["texts"][:pool])
            seconds.append(time.time() - began)
            orders.append(sorted(range(len(scores)), key=lambda i: -scores[i]))
        seconds.sort()
        report.setdefault("models", {})[spec] = {
            "model": MODELS.get(name, "EmbeddingGemma (shipped)"), **hits(orders, items),
            "seconds_median": round(seconds[len(seconds) // 2], 2),
            "seconds_p90": round(seconds[int(len(seconds) * 0.9)], 2), "load_seconds": load,
            "memory_mb": round((psutil.Process().memory_info().rss - rss) / 2**20)}
        print(spec, json.dumps(report["models"][spec]), flush=True)
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        del score
        import gc
        gc.collect()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
