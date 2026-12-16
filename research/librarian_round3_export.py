"""Export round three locally, check int8 on synthetic validation, never publish weights."""
from __future__ import annotations

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from librarian_gap_eval import limits, read_jsonl, sha, wait_for_cpu, write_json
from librarian_validation_identity import validation_identity

SOURCE = HERE / "runs/librarian-model/round3"
OUT = SOURCE.with_name("round3-onnx")
DATA = HERE / "runs/librarian-round3/data/groups.jsonl"
INFERENCE_BATCH = 4


def scores(session, tokenizer, pairs):
    import numpy as np
    values = []
    for at in range(0, len(pairs), INFERENCE_BATCH):
        encoded = tokenizer.encode_batch(pairs[at:at + INFERENCE_BATCH])
        feed = {"input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64)}
        if "token_type_ids" in {i.name for i in session.get_inputs()}:
            feed["token_type_ids"] = np.asarray([e.type_ids for e in encoded], dtype=np.int64)
        values.append(session.run(None, feed)[0].reshape(-1))
    return np.concatenate(values) if values else np.asarray([])


def runtime(model, tokenizer_path):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"]), tokenizer


def tier_metrics(session, tokenizer, groups):
    from collections import defaultdict
    import numpy as np
    counts = defaultdict(lambda: {"n": 0, "first_right": 0, "in3": 0, "in5": 0,
                                  "all_positives_in5": 0})
    for group in groups:
        wait_for_cpu(OUT)
        candidates = group["candidates"]
        values = scores(session, tokenizer, [(group["query"], c["text"]) for c in candidates])
        labels = [candidates[int(i)]["label"] for i in np.argsort(-values, kind="stable")]
        for name in ("all", f"top{group['top']}", group["language"], group["domain"]):
            row = counts[name]
            row["n"] += 1
            row["first_right"] += labels[0]
            row["in3"] += int(any(labels[:3]))
            row["in5"] += int(any(labels[:5]))
            row["all_positives_in5"] += int(sum(labels[:5]) == sum(labels))
    return {name: {"n": row["n"], **{k: v / row["n"] for k, v in row.items() if k != "n"}}
            for name, row in counts.items()}


def run():
    log = json.loads((SOURCE / "train.json").read_text(encoding="utf-8"))
    if not log.get("complete"):
        raise RuntimeError("COMPLETE_SYNTHETIC_TRAINING_REQUIRED")
    OUT.mkdir(parents=True, exist_ok=True)
    wait_for_cpu(OUT)
    import torch
    from sentence_transformers import CrossEncoder
    import numpy as np
    from tokenizers import Tokenizer
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    all_groups = read_jsonl(DATA)
    validation = validation_identity(all_groups)
    groups = [g for g in all_groups if g["split"] == "dev"]
    # Only fresh synthetic validation examples determine parity diagnostics.
    pairs = [(g["query"], c["text"]) for g in groups[:2] for c in g["candidates"][:2]][:INFERENCE_BATCH]
    model = CrossEncoder(str(SOURCE), max_length=256, device="cpu")
    net, tok = model.model.eval(), model.tokenizer
    encoded = tok([q for q, _ in pairs], [t for _, t in pairs], padding=True, truncation=True,
                  max_length=256, return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in encoded]
    torch.onnx.export(net, tuple(encoded[n] for n in names), str(OUT / "model.onnx"),
                      input_names=names, output_names=["logits"], opset_version=17,
                      dynamic_axes={**{n: {0: "batch", 1: "tokens"} for n in names},
                                    "logits": {0: "batch"}}, dynamo=False)
    # ONNX emits raw logits. CrossEncoder.predict may apply sigmoid for a single label;
    # compare the same raw output rather than reporting an artificial scale mismatch.
    with torch.no_grad():
        reference = net(**encoded).logits.reshape(-1).detach().cpu().numpy()
    del model, net, encoded
    gc.collect()
    wait_for_cpu(OUT)
    quantize_dynamic(str(OUT / "model.onnx"), str(OUT / "model.int8.onnx"),
                     weight_type=QuantType.QInt8)
    shutil.copyfile(SOURCE / "tokenizer.json", OUT / "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    tokenizer.enable_truncation(256)
    tokenizer.enable_padding()
    report = {"complete": False, "source_train_log_sha256": sha(SOURCE / "train.json"),
              "validation_only": True, "score_parity_scale": "raw logits",
              "threads": 2, "parallel_jobs": 1, "inference_batch": INFERENCE_BATCH,
              "published": False, "model_sha256": sha(OUT / "model.int8.onnx"),
              "groups_sha256": sha(DATA), "validation_identity": validation,
              "tokenizer_sha256": sha(OUT / "tokenizer.json"), "models": {}}
    for name in ("model.onnx", "model.int8.onnx"):
        wait_for_cpu(OUT)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(str(OUT / name), options, providers=["CPUExecutionProvider"])
        parity = scores(session, tokenizer, pairs)
        entry = {"max_score_difference": float(np.max(np.abs(parity - reference))),
                 "parity_example_order_equal": bool(list(np.argsort(-parity)) ==
                                                     list(np.argsort(-reference))),
                 "size_bytes": (OUT / name).stat().st_size, "validation": {}}
        totals = {10: [0, 0], 30: [0, 0]}
        timing = {10: [], 30: []}
        for group in groups:
            wait_for_cpu(OUT)
            candidates = group["candidates"]
            began = time.monotonic()
            values = scores(session, tokenizer, [(group["query"], c["text"]) for c in candidates])
            timing[group["top"]].append(time.monotonic() - began)
            totals[group["top"]][0] += candidates[int(np.argmax(values))]["label"]
            totals[group["top"]][1] += 1
        for top in (10, 30):
            right, count = totals[top]
            entry["validation"][str(top)] = {"first_right": right / count,
                "first_right_count": int(right), "n": count,
                "mean_seconds": float(np.mean(timing[top])),
                "p95_seconds": float(np.percentile(timing[top], 95))}
        report["models"][name] = entry
        write_json(OUT / "export.json", report)
        del session
        gc.collect()
    # These are reporting-only tests after selection. Measure the requested tiers with
    # the actual int8 runtime as well as the training script's fp32 diagnostics.
    all_groups = read_jsonl(DATA)
    report["quantized_tiers"] = {}
    for when, folder in (("before", HERE / "runs/librarian-model/round2-onnx"), ("after", OUT)):
        wait_for_cpu(OUT)
        session, tokenizer = runtime(folder / "model.int8.onnx", folder / "tokenizer.json")
        for split in ("train", "test", "unseen", "old_heldout"):
            report["quantized_tiers"].setdefault(split, {})[when] = tier_metrics(
                session, tokenizer, [g for g in all_groups if g["split"] == split])
            write_json(OUT / "export.json", report)
        del session, tokenizer
        gc.collect()
    report["complete"] = True
    write_json(OUT / "export.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with limits():
        run()
