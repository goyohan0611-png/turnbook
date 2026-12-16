"""The librarian at save time: does a small local model shelve related conversations together?

Per LongMemEval_S multi-session question, its history's sessions arrive in date order. For each,
a small instruct model (Qwen3-0.6B, local, CPU) is shown the shelves so far and the session's
user turns, and answers with one shelf: an existing one or a new short topic. The question is
never shown. Measured: of the pairs of sessions that hold one question's answer, the share put on
the same shelf, against the share of random session pairs on one shelf (what chance gives), the
number of shelves, and seconds per session.

    python research/librarian_shelve_probe.py [--n 10]
Output: runs/librarian-probe/shelve.json
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import argparse
import json
import os
import random
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "runs/librarian-probe"
MODEL = "Qwen/Qwen3-0.6B"
SESSION_CHARS, SHELVES_SHOWN = 900, 40
PROMPT = """You keep a library of one person's conversations. Put the new conversation on one
shelf: the existing shelf for the same topic in their life or work, or a new shelf (a short topic,
2-4 words, like "home cooking" or "car maintenance"). Answer with the shelf name only.

Shelves: {shelves}

New conversation (the person's words):
{text}

Shelf:"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    torch.set_num_threads(3)
    from state_layer_eval import DATA
    rows = [r for r in json.loads(DATA.read_text(encoding="utf-8"))
            if r["question_type"] == "multi-session" and len(r["answer_session_ids"]) >= 2]
    random.Random(0).shuffle(rows)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()

    def shelve(shelves, text):
        prompt = PROMPT.format(shelves=", ".join(shelves[-SHELVES_SHOWN:]) or "(none yet)",
                               text=text)
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        enc = tok(chat, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=12, do_sample=False)
        name = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        name = re.sub(r"[^\w &/-]", "", name.strip().splitlines()[0] if name.strip() else "")
        name = name.strip().lower()[:40] or "misc"
        for shelf in shelves:                       # the same shelf, written slightly differently
            if shelf == name or shelf.rstrip("s") == name.rstrip("s"):
                return shelf
        return name

    results, seconds = [], []
    for row in rows[:args.n]:
        order = sorted(range(len(row["haystack_sessions"])), key=lambda i: row["haystack_dates"][i])
        shelves, placed = [], {}
        for i in order:
            text = "\n".join(t["content"] for t in row["haystack_sessions"][i]
                             if t["role"] == "user")[:SESSION_CHARS]
            began = time.time()
            shelf = shelve(shelves, text)
            seconds.append(time.time() - began)
            if shelf not in shelves:
                shelves.append(shelf)
            placed[row["haystack_session_ids"][i]] = shelf
        answer = [s for s in row["answer_session_ids"] if s in placed]
        pairs = list(combinations(answer, 2))
        together = sum(placed[a] == placed[b] for a, b in pairs) / max(len(pairs), 1)
        every = list(combinations(placed, 2))                 # chance: all pairs, exactly
        chance = sum(placed[a] == placed[b] for a, b in every) / max(len(every), 1)
        results.append({"id": row["question_id"], "question": row["question"],
                        "sessions": len(placed), "shelves": len(shelves),
                        "answer_sessions": len(answer), "together": round(together, 3),
                        "chance": round(chance, 3),
                        "answer_shelves": sorted({placed[a] for a in answer})})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    seconds.sort()
    report = {"model": MODEL, "questions": len(results),
              "together_mean": round(sum(r["together"] for r in results) / len(results), 3),
              "chance_mean": round(sum(r["chance"] for r in results) / len(results), 3),
              "shelves_mean": round(sum(r["shelves"] for r in results) / len(results), 1),
              "seconds_median": round(seconds[len(seconds) // 2], 2), "results": results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shelve.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                     encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=1))


if __name__ == "__main__":
    main()
