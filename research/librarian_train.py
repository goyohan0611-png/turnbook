"""Fine-tune a re-ranker into the librarian on the synthetic pairs (research/librarian_data.py).

Plain PyTorch, no extra packages: binary cross-entropy on (question, turn) pairs, AdamW, the
model's own tokenizer, below normal priority with few threads (the PC stays usable). After every
epoch the dev split is scored (the answer ranked first among each question's rows) and the best
epoch is kept. The test split and LongMemEval are never seen here.

    python research/librarian_train.py --base cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
Output: runs/librarian-model/<name>/ (a sentence-transformers CrossEncoder folder), train.json
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import os
import random
import time

HERE = Path(__file__).resolve().parent
DATA = HERE / "runs/librarian-data/pairs.jsonl"
OUT = HERE / "runs/librarian-model"


def rows(split):
    lines = DATA.read_text(encoding="utf-8").split(chr(10))     # not splitlines: U+2028
    return [r for r in map(json.loads, (x for x in lines if x.strip())) if r["split"] == split]


def first_right(model, items):
    """Share of questions whose best-scored row is an answer."""
    groups = {}
    for r in items:
        groups.setdefault(r["qid"], []).append(r)
    right = 0
    for group in groups.values():
        scores = model.predict([(r["query"], r["text"]) for r in group], batch_size=16)
        right += group[max(range(len(group)), key=lambda i: scores[i])]["label"]
    return round(right / max(len(groups), 1), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--name", default="", help="output folder (a round: round2)")
    parser.add_argument("--eval-only", action="store_true",
                        help="a finished round stopped before its evaluation: measure it only")
    args = parser.parse_args()
    if args.eval_only:
        folder = OUT / (args.name or args.base.split("/")[-1] + "-librarian")
        evaluate(args.base, folder, {"base": args.base, "evaluated_only": True})
        return
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    from sentence_transformers import CrossEncoder
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    train, dev = rows("train"), rows("dev")
    model = CrossEncoder(args.base, max_length=args.max_length, num_labels=1, device="cpu")
    name = args.name or args.base.split("/")[-1] + "-librarian"
    folder = OUT / name
    log = {"base": args.base, "train_rows": len(train), "dev_rows": len(dev),
           "dev_before": first_right(model, dev), "epochs": []}
    print(json.dumps(log), flush=True)
    net, tok = model.model, model.tokenizer
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = log["dev_before"]
    model.save(str(folder))          # the base until an epoch beats it: the folder always loads
    for epoch in range(args.epochs):
        random.Random(epoch).shuffle(train)
        net.train()
        began, total = time.time(), 0.0
        steps = math.ceil(len(train) / args.batch)
        for step, i in enumerate(range(0, len(train), args.batch), 1):
            batch = train[i:i + args.batch]
            enc = tok([r["query"] for r in batch], [r["text"] for r in batch], padding=True,
                      truncation=True, max_length=args.max_length, return_tensors="pt")
            logits = net(**enc).logits.view(-1)
            loss = loss_fn(logits, torch.tensor([float(r["label"]) for r in batch]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            if step % 200 == 0:          # progress, and a checkpoint a stop cannot take away
                left = (time.time() - began) / step * (steps - step) / 60
                print(json.dumps({"epoch": epoch + 1, "step": f"{step}/{steps}",
                                  "loss": round(total / step, 4),
                                  "minutes_left": round(left)}), flush=True)
                model.save(str(folder / "partial"))
        net.eval()
        score = first_right(model, dev)
        log["epochs"].append({"epoch": epoch + 1, "loss": round(total / max(1, len(train)
                                                                          // args.batch), 4),
                              "dev_first_right": score, "minutes": round((time.time() - began)
                                                                         / 60, 1)})
        print(json.dumps(log["epochs"][-1]), flush=True)
        model.save(str(folder / f"epoch-{epoch + 1}"))     # every epoch, measured on its own
        if score > best:
            best = score
            model.save(str(folder))
    log["dev_best"] = best
    del model, optimizer
    evaluate(args.base, folder, log)


def evaluate(base_name, folder, log):
    """Before and after, one model in memory at a time: the train split (memorised: never a
    claim, shown against the rest), held-out histories (test) and whole domains (unseen)."""
    import gc

    from sentence_transformers import CrossEncoder
    splits = {"train": rows("train"), "test": rows("test"), "unseen": rows("unseen")}
    sample = sorted({r["qid"] for r in splits["train"]})[::5]       # a fifth of the questions
    splits["train"] = [r for r in splits["train"] if r["qid"] in set(sample)]
    for when, source in (("before", base_name), ("after", str(folder))):
        model = CrossEncoder(source, max_length=256, num_labels=1, device="cpu")
        for split, items in splits.items():
            entry = log.setdefault(split, {})
            entry[when] = first_right(model, items)
            for language in sorted({r["language"] for r in items}):
                entry.setdefault(language, {})[when] = first_right(
                    model, [r for r in items if r["language"] == language])
        del model
        gc.collect()
    for split in splits:
        print(split, json.dumps(log[split], ensure_ascii=False), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
