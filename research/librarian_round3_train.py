"""Train/select round three only on fresh synthetic groups and new validation domains.

No LongMemEval or LoCoMo loader is imported. Two epochs and all settings are fixed in the
protocol, rather than chosen from benchmark failures. Run after round3_data pairs succeeds.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from librarian_gap_eval import competing_jobs, limits, read_jsonl, sha, wait_for_cpu, write_json

PROTOCOL = HERE / "librarian_round3_protocol.json"
DATA = HERE / "runs/librarian-round3/data"
OUT = HERE / "runs/librarian-model/round3"


def metric(model, groups, batch):
    from collections import defaultdict
    result = defaultdict(lambda: {"n": 0, "first_right": 0, "in3": 0, "in5": 0,
                                  "all_positives_in5": 0})
    for group in groups:
        wait_for_cpu(OUT)
        candidates = group["candidates"]
        scores = model.predict([(group["query"], c["text"]) for c in candidates], batch_size=batch,
                               show_progress_bar=False)
        order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        labels = [candidates[i]["label"] for i in order]
        for key in ("all", f"top{group['top']}", group["language"], group["domain"]):
            count = result[key]
            count["n"] += 1
            count["first_right"] += labels[0]
            count["in3"] += int(any(labels[:3]))
            count["in5"] += int(any(labels[:5]))
            count["all_positives_in5"] += int(sum(labels[:5]) == sum(labels))
    return {key: {"n": count["n"], **{k: v / count["n"] for k, v in count.items() if k != "n"}}
            for key, count in result.items()}


def validate_source(protocol):
    gate = json.loads((HERE / "runs/librarian-round3/step-a/entry-gate.json").read_text(encoding="utf-8"))
    if not gate.get("complete") or gate.get("step_b") != "run_new_synthetic_only":
        raise RuntimeError("STEP_A_GATE_NOT_MET")
    source_report = json.loads((DATA / "report.json").read_text(encoding="utf-8"))
    if source_report["protocol_sha256"] != sha(PROTOCOL):
        raise RuntimeError("PROTOCOL_CHANGED_AFTER_SYNTHESIS")
    if source_report["groups_sha256"] != sha(DATA / "groups.jsonl"):
        raise RuntimeError("SYNTHETIC_GROUPS_CHANGED_AFTER_AUDIT")
    groups = read_jsonl(DATA / "groups.jsonl")
    split = {name: [g for g in groups if g["split"] == name]
             for name in ("train", "dev", "test", "unseen", "old_heldout")}
    if any(not rows for rows in split.values()):
        raise RuntimeError("MISSING_REQUIRED_SYNTHETIC_SPLIT")
    trained = set(protocol["data"]["train_domains"])
    for name in ("dev", "unseen", "old_heldout"):
        if trained & {g["domain"] for g in split[name]}:
            raise RuntimeError("TRAIN_HELDOUT_DOMAIN_OVERLAP")
    if {g["domain"] for g in split["dev"]} & {g["domain"] for g in split["unseen"]}:
        raise RuntimeError("VALIDATION_TEST_DOMAIN_OVERLAP")
    return split


def train(args):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    settings = protocol["training"]
    split = validate_source(protocol)
    wait_for_cpu(OUT)
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(3003)
    batch = args.batch or settings["batch"]
    if batch not in (1, 2, 4) or batch > settings["batch"]:
        raise RuntimeError("ONLY_RESOURCE_DRIVEN_BATCH_REDUCTIONS_ALLOWED")
    # Load a recoverable epoch checkpoint if requested, never a benchmark-selected checkpoint.
    base = HERE.parent / settings["base"]
    source = OUT / f"epoch-{args.resume_epoch}" if args.resume_epoch else base
    model = CrossEncoder(str(source), max_length=settings["max_tokens"], num_labels=1,
                         device="cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "train.json"
    recovering_base = (not args.resume_epoch and log_path.exists() and args.batch and
                       args.batch < json.loads(log_path.read_text(encoding="utf-8"))["batch"])
    if args.resume_epoch or recovering_base:
        log = json.loads(log_path.read_text(encoding="utf-8"))
        if log["protocol_sha256"] != sha(PROTOCOL) or log["groups_sha256"] != sha(DATA / "groups.jsonl"):
            raise RuntimeError("RECOVERY_PROVENANCE_CHANGED")
        log.setdefault("resource_restarts", []).append({"from_epoch": args.resume_epoch,
                                                        "batch": batch})
    else:
        if log_path.exists():
            raise RuntimeError("EXISTING_TRAINING_LOG_USE_RESUME_EPOCH")
        dev = metric(model, split["dev"], batch)
        log = {"complete": False, "protocol_sha256": sha(PROTOCOL),
               "groups_sha256": sha(DATA / "groups.jsonl"), "base": str(base),
               "selection_split": "dev: new held-out validation domains only",
               "dev_before": dev, "best_epoch": 0, "best_validation": dev["all"]["first_right"],
               "epochs": [], "batch": batch, "threads": 2}
        model.save(str(OUT))
        write_json(log_path, log)
    net, tok = model.model, model.tokenizer
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    if args.resume_epoch and args.resume_epoch < settings["epochs"]:
        checkpoint = OUT / f"epoch-{args.resume_epoch}" / "optimizer.pt"
        optimizer.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    pairs = [(g["query"], c["text"], c["label"]) for g in split["train"] for c in g["candidates"]]
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss = logits = enc = None
    for epoch in range(args.resume_epoch, settings["epochs"]):
        wait_for_cpu(OUT)
        random.Random(3003 + epoch).shuffle(pairs)
        net.train()
        loss_sum, began = 0.0, time.monotonic()
        next_resource_check = began
        for step, at in enumerate(range(0, len(pairs), batch)):
            if time.monotonic() >= next_resource_check:
                wait_for_cpu(OUT)
                next_resource_check = time.monotonic() + 20
            rows = pairs[at:at + batch]
            enc = tok([q for q, _, _ in rows], [t for _, t, _ in rows], padding=True,
                      truncation=True, max_length=settings["max_tokens"], return_tensors="pt")
            logits = net(**enc).logits.reshape(-1)
            loss = loss_fn(logits, torch.tensor([float(y) for _, _, y in rows]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            if step % 100 == 99:
                print(json.dumps({"epoch": epoch + 1, "step": step + 1,
                                  "of": (len(pairs) + batch - 1) // batch,
                                  "loss": loss_sum / (step + 1)}), flush=True)
        net.eval()
        dev = metric(model, split["dev"], batch)
        score = dev["all"]["first_right"]
        checkpoint = OUT / f"epoch-{epoch + 1}"
        model.save(str(checkpoint))
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        log["epochs"].append({"epoch": epoch + 1, "validation": dev, "batch": batch,
                              "minutes": (time.monotonic() - began) / 60})
        if score > log["best_validation"]:
            model.save(str(OUT))
            log.update(best_epoch=epoch + 1, best_validation=score)
        write_json(log_path, log)
    del model, net, optimizer, loss, logits, enc
    gc.collect()
    # All requested reporting tiers run on the actual int8 before/after models in export.
    # Only fresh dev domains select the fp32 checkpoint here; no duplicate full fp32 sweep.
    log["tier_metrics_location"] = "round3-onnx/export.json: quantized_tiers (before/after)"
    log["complete"] = True
    write_json(log_path, log)
    print(json.dumps({"selected_epoch": log["best_epoch"],
                      "validation": log["best_validation"], "complete": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--resume-epoch", type=int, default=0)
    args = parser.parse_args()
    with limits():
        train(args)


if __name__ == "__main__":
    main()
