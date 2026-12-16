"""One multilingual cross-encoder, recall + four-way save, strictly gated CPU work.

All neural imports follow stage5-done verification. Two threads, BelowNormal,
batch<=4. Selection reads synthetic dev only; unseen/probe metrics are reporting.
Weights are local research artifacts and must never enter git.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time

from librarian_gap_eval import read_jsonl, sha, write_json
from librarian_units_data import OUT, ROOT, HERE, LABELS, lower_priority, tokenizer, preparation_identity
from librarian_units import prepared_pair

GATE = ROOT / ".turnbook-handoff/stage5-done"
WEIGHTS = OUT / "weights"


def require_gate():
    if not GATE.is_file():
        raise RuntimeError("STAGE5_DONE_REQUIRED_BEFORE_ANY_NEURAL_IMPORT_OR_MODEL_LOAD")


def verified_data():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"]
    assert manifest["protocol_sha256"] == sha(OUT / "protocol.json")
    assert manifest["builder_sha256"] == sha(HERE / "librarian_units.py")
    assert manifest["preparation_identity"] == preparation_identity()
    for name in ("units", "recall", "save"):
        assert manifest["files"][name] == sha(OUT / f"{name}.jsonl")
    for source in manifest["sources"]:
        assert source.get("input_audit_sha256"), "PREPARED_INPUT_AUDIT_REQUIRED"
    return read_jsonl(OUT / "recall.jsonl"), read_jsonl(OUT / "save.jsonl")


def batch_tensors(pairs, tok, torch):
    encoded = tok.encode_batch(pairs)
    assert max(len(e.ids) for e in encoded) <= 128
    return {"input_ids": torch.tensor([e.ids for e in encoded], dtype=torch.long),
            "attention_mask": torch.tensor([e.attention_mask for e in encoded], dtype=torch.long)}


def torch_predict(net, pairs, tok, torch, batch=4):
    outputs = []
    net.eval()
    with torch.no_grad():
        for at in range(0, len(pairs), batch):
            enc = batch_tensors(pairs[at:at + batch], tok, torch)
            logits = net(**enc).logits
            if not torch.isfinite(logits).all():
                raise RuntimeError("NONFINITE_MODEL_LOGITS")
            outputs.extend(logits.detach().numpy().tolist())
    return outputs


def recall_metrics(groups, values):
    counts = defaultdict(Counter)
    for group, scores in zip(groups, values):
        cs = group["candidates"]
        order = sorted(range(len(cs)), key=lambda i: -scores[i])
        labels = [cs[i]["label"] for i in order]
        for key in ("all", group["language"], "domain:" + group["domain"]):
            c = counts[key]
            c["n"] += 1
            for k in (1, 3, 5):
                c[f"@{k}"] += int(any(labels[:k]))
            c["all_answers@5"] += int(sum(labels[:5]) == sum(labels))
            c["input_insufficient"] += int(group.get("input_sufficient") is False)
    return {k: {"n": c["n"], "input_insufficient_n": c["input_insufficient"],
                **{n: v / c["n"] for n, v in c.items() if n not in ("n", "input_insufficient")}}
            for k, c in counts.items()}


def save_metrics(rows, predictions, majority):
    result = {}
    keys = (["all"] + sorted({r["language"] for r in rows}) +
            ["domain:" + d for d in sorted({r["domain"] for r in rows if r.get("domain")})])
    for key in keys:
        entries = [(r, p) for r, p in zip(rows, predictions) if key == "all" or r["language"] == key
                   or (key.startswith("domain:") and r.get("domain") == key[7:])]
        if not entries:
            continue
        counts = Counter(r["label"] for r, _ in entries)
        confusion = {a: {b: sum(r["label"] == a and p == b for r, p in entries) for b in LABELS}
                     for a in LABELS}
        per = {a: {"n": counts[a], "accuracy": confusion[a][a] / counts[a] if counts[a] else None,
                   "majority_baseline": float(a == majority) if counts[a] else None} for a in LABELS}
        for label in LABELS:
            tp = confusion[label][label]
            fp = sum(confusion[other][label] for other in LABELS if other != label)
            tn = len(entries) - counts[label] - fp
            per[label].update(binary_n=len(entries), one_vs_rest_accuracy=(tp + tn) / len(entries),
                binary_majority_baseline=max(counts[label], len(entries) - counts[label]) / len(entries))
        result[key] = {"n": len(entries), "accuracy": sum(r["label"] == p for r, p in entries) / len(entries),
                       "input_insufficient_n": sum(r.get("input_sufficient") is False for r, _ in entries),
                       "majority_label_from_train": majority,
                       "majority_baseline": counts[majority] / len(entries),
                       "oracle_split_majority": max(counts.values()) / len(entries),
                       "per_relation": per, "confusion": confusion}
        supported = [v["accuracy"] for v in per.values() if v["n"]]
        result[key]["macro_relation_accuracy"] = statistics.mean(supported)
    return result


def dev_torch(net, recall, saves, tok, torch):
    groups = [r for r in recall if r["split"] == "dev"]
    ps = [r for r in saves if r["split"] == "dev"]
    flat = [(c["first"], c["second"]) for g in groups for c in g["candidates"]]
    vals = torch_predict(net, flat, tok, torch)
    grouped, offset = [], 0
    for g in groups:
        grouped.append([v[0] for v in vals[offset:offset + len(g["candidates"])]])
        offset += len(g["candidates"])
    rm = recall_metrics(groups, grouped)
    sv = torch_predict(net, [(p["first"], p["second"]) for p in ps], tok, torch)
    preds = [LABELS[max(range(4), key=lambda j: v[j + 1])] for v in sv]
    majority = Counter(p["label"] for p in saves if p["split"] == "train").most_common(1)[0][0]
    sm = save_metrics(ps, preds, majority)
    return {"recall": rm, "save": sm, "selection_score":
            (rm["all"]["@1"] + sm["all"]["accuracy"]) / 2}


def train(args):
    require_gate()
    recall, saves = verified_data()
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    settings = protocol["training"]
    assert 1 <= args.batch <= 4
    import torch
    from transformers import AutoModelForSequenceClassification
    from huggingface_hub import try_to_load_from_cache
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(settings["seed"])
    tok = tokenizer()
    tok.enable_truncation(128)
    base_weight = try_to_load_from_cache(protocol["base"], "model.safetensors")
    assert isinstance(base_weight, str) and Path(base_weight).is_file(), "BASE_WEIGHT_NOT_CACHED"
    base = Path(base_weight).parent
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = OUT / "train.json"
    recovering = args.resume_epoch >= 0
    if recovering:
        log = json.loads(path.read_text(encoding="utf-8"))
        assert log["manifest_sha256"] == sha(OUT / "manifest.json")
        net = AutoModelForSequenceClassification.from_pretrained(
            WEIGHTS / f"epoch-{args.resume_epoch}", local_files_only=True)
        log.setdefault("resource_restarts", []).append({"epoch": args.resume_epoch, "batch": args.batch,
                   "at": time.time(), "training_script_sha256": sha(Path(__file__)),
                   "optimizer": "CPU fused AdamW"})
    else:
        assert not path.exists(), "USE_RESUME_EPOCH_FOR_EXISTING_RUN"
        net = AutoModelForSequenceClassification.from_pretrained(base, local_files_only=True)
        original = net.classifier.out_proj
        head = torch.nn.Linear(original.in_features, 5)
        torch.nn.init.normal_(head.weight, std=0.02)
        torch.nn.init.zeros_(head.bias)
        with torch.no_grad():
            head.weight[0].copy_(original.weight[0])
            head.bias[0].copy_(original.bias[0])
        net.classifier.out_proj = head
        net.num_labels = 5
        net.config.num_labels = 5
        net.config.id2label = {0: "recall_relevant", **{i + 1: label for i, label in enumerate(LABELS)}}
        net.config.label2id = {v: k for k, v in net.config.id2label.items()}
        net.config.problem_type = None
        dev = dev_torch(net, recall, saves, tok, torch)
        net.save_pretrained(WEIGHTS / "epoch-0")
        log = {"complete": False, "manifest_sha256": sha(OUT / "manifest.json"),
               "training_script_sha256": sha(Path(__file__)), "python_version": sys.version,
               "versions": {p: __import__("importlib.metadata", fromlist=["version"]).version(p)
                            for p in ("torch", "transformers", "sentencepiece")},
               "base": protocol["base"], "base_weight_sha256": sha(Path(base_weight)),
               "stage5_gate_sha256": sha(GATE), "batch": args.batch, "threads": 2,
               "initial_dev": dev, "epochs": [], "selected_epoch": 0,
               "best_dev_score": dev["selection_score"], "selection": settings["selection"],
               "task_loss": "recall BCEWithLogits, save CrossEntropy; masked five-logit shared head",
               "started": time.time()}
        write_json(path, log)
    rows = []
    for g in recall:
        if g["split"] != "train":
            continue
        # All labelled hard negatives and positives + two deterministic easy negatives.
        easy = [c for c in g["candidates"] if not c["label"] and not c["hard_negative"]][:2]
        chosen = [c for c in g["candidates"] if c["label"] or c["hard_negative"]] + easy
        rows.extend((c["first"], c["second"], 0, c["label"]) for c in chosen)
    save_rows = [(p["first"], p["second"], 1, LABELS.index(p["label"]))
                 for p in saves if p["split"] == "train"]
    # Equal exposure to the two jobs without letting ten recall negatives drown saving.
    repeated = (save_rows * ((len(rows) + len(save_rows) - 1) // len(save_rows)))[:len(rows)]
    rows.extend(repeated)
    log["training_examples_per_epoch"] = len(rows)
    log["task_example_counts"] = dict(Counter("save" if r[2] else "recall" for r in rows))
    # Same AdamW update, fewer CPU temporaries; independently checked on synthetic tensors.
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings["lr"],
                                  weight_decay=settings["weight_decay"], fused=True)
    log["optimizer_implementation"] = "torch.optim.AdamW(fused=True), CPU"
    if args.resume_epoch > 0:
        optimizer.load_state_dict(torch.load(WEIGHTS / f"epoch-{args.resume_epoch}" / "optimizer.pt",
                                              map_location="cpu", weights_only=True))
    for epoch in range(max(0, args.resume_epoch), settings["epochs"]):
        rng = random.Random(settings["seed"] + epoch)
        rng.shuffle(rows)
        began, total_loss = time.monotonic(), 0.0
        net.train()
        for step, at in enumerate(range(0, len(rows), args.batch)):
            part = rows[at:at + args.batch]
            encoded = batch_tensors([(r[0], r[1]) for r in part], tok, torch)
            logits = net(**encoded).logits
            mask = torch.tensor([bool(r[2]) for r in part])
            targets = torch.tensor([r[3] for r in part])
            loss = torch.tensor(0.0)
            if (~mask).any():
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
                    logits[~mask, 0], targets[~mask].float())
            if mask.any():
                loss = loss + torch.nn.functional.cross_entropy(logits[mask, 1:], targets[mask])
            if not torch.isfinite(loss):
                raise RuntimeError("NONFINITE_TRAINING_LOSS")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            if step % 100 == 0:
                print(json.dumps({"epoch": epoch + 1, "step": step,
                    "of": (len(rows) + args.batch - 1) // args.batch,
                    "loss": total_loss / (step + 1), "seconds": time.monotonic() - began}), flush=True)
        checkpoint = WEIGHTS / f"epoch-{epoch + 1}"
        net.save_pretrained(checkpoint)
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        dev = dev_torch(net, recall, saves, tok, torch)
        log["epochs"].append({"epoch": epoch + 1, "dev": dev,
                              "seconds": time.monotonic() - began,
                              "loss": total_loss / (step + 1)})
        if dev["selection_score"] > log["best_dev_score"]:
            log.update(selected_epoch=epoch + 1, best_dev_score=dev["selection_score"])
        write_json(path, log)
    log.update(complete=True, finished=time.time())
    write_json(path, log)
    print(json.dumps({"training_complete": True, "selected_epoch": log["selected_epoch"]}), flush=True)


def export(args):
    require_gate()
    import torch
    import numpy as np
    from transformers import AutoModelForSequenceClassification
    from onnxruntime.quantization import QuantType, quantize_dynamic
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    log = json.loads((OUT / "train.json").read_text(encoding="utf-8"))
    assert log["complete"]
    recall, saves = verified_data()
    tok = tokenizer()
    tok.enable_truncation(128)
    source = WEIGHTS / f"epoch-{log['selected_epoch']}"
    net = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True,
                                                             attn_implementation="eager").eval()
    folder = WEIGHTS / "onnx"
    folder.mkdir(exist_ok=True)
    examples = [(c["first"], c["second"]) for g in recall if g["split"] == "dev"
                for c in g["candidates"]][:2]
    examples += [(p["first"], p["second"]) for p in saves if p["split"] == "dev"][:2]
    enc = batch_tensors(examples, tok, torch)
    with torch.no_grad():
        reference = net(**enc).logits.numpy()
    torch.onnx.export(net, tuple(enc.values()), str(folder / "model.onnx"),
          input_names=list(enc), output_names=["logits"], opset_version=17,
          dynamic_axes={**{k: {0: "batch", 1: "tokens"} for k in enc}, "logits": {0: "batch"}},
          dynamo=False)
    del net, enc
    gc.collect()
    quantize_dynamic(str(folder / "model.onnx"), str(folder / "model.int8.onnx"), weight_type=QuantType.QInt8)
    sp = HERE / "runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model"
    shutil.copyfile(sp, folder / sp.name)
    report = {"complete": True, "selected_epoch": log["selected_epoch"],
              "parity_inputs": "two recall and two save pairs, synthetic dev only",
              "model_path": str((folder / "model.int8.onnx").relative_to(ROOT)),
              "sentencepiece_path": str((folder / sp.name).relative_to(ROOT)),
              "output_name": "logits", "output_schema": {0: "recall_relevant", **{
                  i + 1: label for i, label in enumerate(LABELS)}},
              "max_tokens_including_specials": 128, "recall_top": 10,
              "prepared_tokens": {"recall_unit": 96, "save_each_unit": 62},
              "train_log_sha256": sha(OUT / "train.json"), "threads": 2, "published": False,
              "model_sha256": sha(folder / "model.int8.onnx"),
              "model_bytes": (folder / "model.int8.onnx").stat().st_size,
              "sentencepiece_sha256": sha(folder / sp.name), "parity": {}}
    for name in ("model.onnx", "model.int8.onnx"):
        engine = Runtime(folder / name, threads=2)
        scores = engine.predict(examples)
        if scores.shape != reference.shape:
            raise RuntimeError("EXPORTED_OUTPUT_SHAPE_MISMATCH")
        if name == "model.onnx" and not np.allclose(scores, reference, rtol=1e-4, atol=1e-3):
            raise RuntimeError("FP32_ONNX_PYTORCH_PARITY_FAILED")
        report["parity"][name] = {"max_abs_logits_difference": float(np.max(np.abs(scores - reference))),
              "recall_order_equal": bool(list(np.argsort(-scores[:, 0])) == list(np.argsort(-reference[:, 0]))),
              "save_argmax_equal": bool(np.array_equal(scores[:, 1:].argmax(1), reference[:, 1:].argmax(1)))}
        del engine
        gc.collect()
    write_json(OUT / "export.json", report)


class Runtime:
    def __init__(self, path, threads=2):
        require_gate()
        import onnxruntime as ort
        self.tok = tokenizer()
        self.tok.enable_truncation(128)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.session.get_inputs()}

    def predict(self, pairs, batch=1):
        import numpy as np
        result = []
        for at in range(0, len(pairs), batch):
            es = self.tok.encode_batch(pairs[at:at + batch])
            assert max(len(e.ids) for e in es) <= 128
            feed = {"input_ids": np.asarray([e.ids for e in es], dtype=np.int64),
                    "attention_mask": np.asarray([e.attention_mask for e in es], dtype=np.int64),
                    "token_type_ids": np.asarray([e.type_ids for e in es], dtype=np.int64)}
            result.extend(self.session.run(None, {k: v for k, v in feed.items() if k in self.names})[0])
        values = np.asarray(result)
        if not np.all(np.isfinite(values)):
            raise RuntimeError("NONFINITE_ONNX_LOGITS")
        return values


RELATION_QUERIES = {
    "newer_value": "Does the new record replace the value of the same fact in the existing record? New record: ",
    "same_task": "Does the new work continue the same specific task as the existing record? New work: ",
    "throwaway": "Is this exchange only an acknowledgement with no new fact, decision, schedule or work worth saving?"}
RELATION_QUERIES_KO = {
    "newer_value": "새 기록이 기존 기록의 같은 사실을 새 값으로 정정하나요? 새 기록: ",
    "same_task": "새 작업이 기존 기록과 같은 구체적인 작업의 후속인가요? 새 작업: ",
    "throwaway": "이 교환은 새 사실·결정·일정·작업 없는 단순한 맞장구인가요?"}


def round2_relations(engine, rows):
    result = []
    for row in rows:
        prompts = RELATION_QUERIES if row["language"] in ("English", "en") else RELATION_QUERIES_KO
        pairs = [prepared_pair(prompts[label] + (row["first"] if label != "throwaway" else ""),
                 row["second"] if label != "throwaway" else row["first"], engine.tok) for label in LABELS[:3]]
        result.append([float(v[0]) for v in engine.predict(pairs)])
    return result


def thresholds_from_dev(rows, values):
    from librarian_base_compare import threshold_fit
    return [threshold_fit([{"score": v[i], "label": int(r["label"] == label)}
                            for r, v in zip(rows, values)]) for i, label in enumerate(LABELS[:3])]


def baseline_predictions(values, thresholds):
    result = []
    for vs in values:
        margins = [v - t for v, t in zip(vs, thresholds)]
        best = max(range(3), key=lambda i: margins[i])
        result.append(LABELS[best] if margins[best] >= 0 else "unrelated")
    return result


def evaluate(args):
    require_gate()
    recall, saves = verified_data()
    majority = Counter(r["label"] for r in saves if r["split"] == "train").most_common(1)[0][0]
    name = args.model
    model = (WEIGHTS / "onnx/model.int8.onnx" if name == "round3" else
             HERE / "runs/librarian-model/round2-onnx/model.int8.onnx")
    engine = Runtime(model)
    target = OUT / f"evaluation-{name}.json"
    record = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {
          "complete": False, "model": name, "model_sha256": sha(model),
          "evaluation_script_sha256": sha(Path(__file__)),
          "manifest_sha256": sha(OUT / "manifest.json"), "top": 10, "max_tokens": 128,
          "threads": 2, "batch": 1, "tokenizer": "original SentencePiece", "splits": {}}
    assert record["manifest_sha256"] == sha(OUT / "manifest.json")
    assert record["model_sha256"] == sha(model), "EVALUATION_MODEL_CHANGED_ARCHIVE_AND_RESTART"
    assert record["evaluation_script_sha256"] == sha(Path(__file__)), "EVALUATOR_CHANGED_ARCHIVE_AND_RESTART"
    if name == "round2":
        dev = [r for r in saves if r["split"] == "dev"]
        if "save_thresholds" not in record:
            values = round2_relations(engine, dev)
            record["save_thresholds"] = thresholds_from_dev(dev, values)
            record["save_calibration"] = "Only synthetic dev; three relation margins; otherwise unrelated"
            write_json(target, record)
    for split in ("dev", "train", "test", "unseen", "old_heldout", "probe"):
        if split in record["splits"]:
            continue
        began = time.monotonic()
        groups = [g for g in recall if g["split"] == split]
        ps = [r for r in saves if r["split"] == split]
        ranked = []
        for i, group in enumerate(groups):
            ranked.append(engine.predict([(c["first"], c["second"]) for c in group["candidates"]])[:, 0].tolist())
            if i % 50 == 0:
                print(json.dumps({"model": name, "split": split, "recall_done": i, "total": len(groups)}), flush=True)
        if name == "round3" and ps:
            values = engine.predict([(r["first"], r["second"]) for r in ps])
            preds = [LABELS[int(v[1:].argmax())] for v in values]
        elif ps:
            values = round2_relations(engine, ps)
            preds = baseline_predictions(values, record["save_thresholds"])
        else:
            preds = []
        record["splits"][split] = {"recall": recall_metrics(groups, ranked),
              "save": save_metrics(ps, preds, majority), "seconds": time.monotonic() - began}
        write_json(target, record)
    record["complete"] = True
    write_json(target, record)


def speed(args):
    require_gate()
    import psutil
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    recall, saves = verified_data()
    # Measure resident delta independently of storing all synthetic records in memory.
    examples = {}
    for lang in ("Korean", "English", "Korean with English technical terms"):
        examples[lang] = [g for g in recall if g["split"] == "dev" and g["language"] == lang][:3]
    save_examples = [r for r in saves if r["split"] == "dev"][:30]
    del recall, saves
    gc.collect()
    before = process.memory_info().rss
    name = args.model
    path = WEIGHTS / "onnx/model.int8.onnx" if name == "round3" else HERE / "runs/librarian-model/round2-onnx/model.int8.onnx"
    engine = Runtime(path, threads=2)
    after_load = process.memory_info().rss
    times = {}
    peak_rss = after_load
    for lang, groups in examples.items():
        pairs = [(c["first"], c["second"]) for c in groups[0]["candidates"]]
        engine.predict(pairs)
        measured = []
        for repeat in range(3):
            for group in groups:
                began = time.perf_counter()
                engine.predict([(c["first"], c["second"]) for c in group["candidates"]])
                measured.append(time.perf_counter() - began)
                peak_rss = max(peak_rss, process.memory_info().rss)
        times[lang] = {"n": len(measured), "median_seconds": statistics.median(measured),
                       "p95_seconds": statistics.quantiles(measured, n=100, method="inclusive")[94]}
    idle_cpu, idle_wall = process.cpu_times(), time.perf_counter()
    time.sleep(3)
    after_cpu = process.cpu_times()
    idle = ((after_cpu.user + after_cpu.system) - (idle_cpu.user + idle_cpu.system)) / (time.perf_counter() - idle_wall)
    del engine
    gc.collect()
    engine = Runtime(path, threads=1)
    save_times = []
    save_wall_start = time.perf_counter()
    save_cpu_start = sum(process.cpu_times()[:2])
    for row in save_examples:
        cpu_before = sum(process.cpu_times()[:2])
        began = time.perf_counter()
        if name == "round3":
            engine.predict([(row["first"], row["second"])])
        else:
            round2_relations(engine, [row])
        save_times.append(time.perf_counter() - began)
        peak_rss = max(peak_rss, process.memory_info().rss)
        cpu_used = sum(process.cpu_times()[:2]) - cpu_before
        time.sleep(max(0.0, cpu_used / 0.36 - (time.perf_counter() - began)))
    save_wall = time.perf_counter() - save_wall_start
    save_cpu = sum(process.cpu_times()[:2]) - save_cpu_start
    write_json(OUT / f"speed-{name}.json", {"model": name, "model_sha256": sha(path),
        "top": 10, "max_tokens": 128, "batch": 1, "recall_threads": 2, "save_threads": 1,
        "priority": str(process.nice()), "tokenizer": "original SentencePiece",
        "resident_before_model_bytes": before, "resident_after_load_bytes": after_load,
        "resident_peak_bytes": peak_rss, "resident_delta_peak_bytes": peak_rss - before,
        "resident_total_includes_python_runtime": True, "recall": times,
        "idle_core_fraction": idle, "save": {"n": len(save_times),
        "median_seconds": statistics.median(save_times),
         "p95_seconds": statistics.quantiles(save_times, n=100, method="inclusive")[94],
         "pacing_target_core_fraction": 0.36, "paced_core_fraction": save_cpu / save_wall,
         "paced_seconds_per_pair": save_wall / len(save_examples)},
        "weights_bytes": path.stat().st_size, "isolated_process_baseline_bytes": baseline_rss,
        "versions": {p: __import__("importlib.metadata", fromlist=["version"]).version(p)
                     for p in ("onnxruntime", "sentencepiece", "numpy", "psutil")}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "export", "evaluate", "speed"))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--resume-epoch", type=int, default=-1)
    p.add_argument("--model", choices=("round2", "round3"), default="round3")
    args = p.parse_args()
    lower_priority()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()
