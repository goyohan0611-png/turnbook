"""The shipped signals on the librarian's synthetic splits, the same scoring as
librarian_train.first_right: the answer ranked first among each question's rows.
Words (question words found, weighted by rarity in the question's rows) and EmbeddingGemma's
similarity. One thread, below normal priority: it can run beside training.

    python research/librarian_baseline.py
Output: runs/librarian-model/baseline.json
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from librarian_probe import gemma, words
    from librarian_train import rows
    meaning = gemma()

    def by_words(query, texts):
        asked = set(words(query))
        df = {w: sum(w in set(words(t)) for t in texts) for w in asked}
        return [sum(math.log((len(texts) + 1) / (df[w] + 0.5)) for w in asked & set(words(t)))
                for t in texts]

    report = {}
    for split in ("dev", "test", "unseen"):
        groups = {}
        for r in rows(split):
            groups.setdefault(r["qid"], []).append(r)
        right = {"words": 0, "gemma": 0}
        for group in groups.values():
            texts = [r["text"] for r in group]
            for name, score in (("words", by_words), ("gemma", meaning)):
                scores = score(group[0]["query"], texts)
                right[name] += group[max(range(len(group)), key=lambda i: scores[i])]["label"]
        report[split] = {k: round(v / len(groups), 3) for k, v in right.items()}
        print(split, report[split], flush=True)
    out = HERE / "runs/librarian-model"
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
