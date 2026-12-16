"""Synthetic-only, CPU librarian base comparison (no benchmark-content loaders).

prepare: network/disk work only, legal while Step A is running.
run: requires Step A's 500 questions in both arms and its recorded PID exited,
unless the coordinator explicitly stopped Step A and authorized this comparison.
All processes use BelowNormal priority; recall uses two CPU threads and save one.
Weights stay untracked.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research"
OUT = HERE / "runs/librarian-base-compare"
STEP_A = HERE / "runs/librarian-round3/step-a"
MODELS = {
    "minilm": {
        "upstream": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "weight": "onnx/model_quint8_avx2.onnx",
        "precision": "uint8",
        "reference_only": False,
    },
    "round2": {
        "upstream": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "local": "research/runs/librarian-model/round2-onnx",
        "weight": "model.int8.onnx",
        "precision": "int8",
        "reference_only": True,
    },
    "gte": {
        "upstream": "Alibaba-NLP/gte-multilingual-reranker-base",
        "repo": "onnx-community/gte-multilingual-reranker-base",
        "weight": "onnx/model_int8.onnx",
        "precision": "int8",
        "reference_only": False,
    },
    "bge": {
        "upstream": "BAAI/bge-reranker-v2-m3",
        "repo": "onnx-community/bge-reranker-v2-m3-ONNX",
        "weight": "onnx/model_int8.onnx",
        "precision": "int8",
        "reference_only": False,
    },
    "qwen": {
        "upstream": "Qwen/Qwen3-Reranker-0.6B",
        "repo": "onnx-community/Qwen3-Reranker-0.6B-ONNX",
        "weight": "onnx/model_quantized.onnx",
        "precision": "int8",
        "reference_only": False,
    },
}


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def limits():
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HOME"] = str(OUT / "hf-cache")
    import psutil

    process = psutil.Process()
    if sys.platform == "win32":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        process.nice(10)


def step_a_status():
    """Read only question IDs/arm names for coverage, never answers or judge labels."""
    import re

    import psutil

    path = STEP_A / "judged.jsonl"
    coverage = defaultdict(set)
    count = 0
    with path.open("rb") as f:
        for line in f:
            count += bool(line.strip())
            question = re.search(rb'"question_id"\s*:\s*"([^"]+)"', line)
            arm = re.search(rb'"arm"\s*:\s*"([^"]+)"', line)
            if question and arm:
                coverage[question[1]].add(arm[1])
    active = read(STEP_A / "active-run.json")
    pid = int(active["pid"])
    alive = psutil.pid_exists(pid)
    # A reused PID is not the recorded evaluator. Keep its actual identity in evidence.
    same_process = alive
    if alive and active.get("create_time"):
        try:
            same_process = abs(psutil.Process(pid).create_time() - active["create_time"]) < 1
        except psutil.NoSuchProcess:
            alive = same_process = False
    stopped_path = STEP_A / "stopped.json"
    return {
        "checked_at": now(),
        "judged_rows": count,
        "distinct_question_ids": len(coverage),
        "questions_with_both_arms": sum(len(arms) == 2 for arms in coverage.values()),
        "required_questions": 500,
        "stop_record": read(stopped_path) if stopped_path.exists() else None,
        "recorded_pid": pid,
        "pid_exists": alive,
        "recorded_process_alive": same_process,
        "required_rows_for_two_arms": 1000,
        "complete": len(coverage) == 500
        and all(len(arms) == 2 for arms in coverage.values())
        and not same_process,
        "note": (
            "Judged rows are per arm, not distinct questions; stop-record"
            " question count is reported separately"
        ),
        "benchmark_content_used_for_model_selection": False,
    }


def require_gate(wait=False):
    authorization = OUT / "step-a-stop-authorization.json"
    if authorization.exists():
        state = step_a_status()
        if state["recorded_process_alive"]:
            raise RuntimeError("STOP_AUTHORIZED_BUT_STEP_A_PROCESS_STILL_ALIVE")
        state.update(complete=False, benchmark_authorized=True, gate_override=read(authorization))
        write(OUT / "step-a-gate.json", state)
        return state
    while True:
        state = step_a_status()
        write(OUT / "step-a-gate.json", state)
        if state["complete"]:
            return state
        if not wait:
            raise RuntimeError("STEP_A_NOT_FINISHED: " + json.dumps(state))
        print(json.dumps({"waiting_for_step_a": state}), flush=True)
        time.sleep(30)


def fetch(url):
    import requests

    response = requests.get(url, timeout=90)
    response.raise_for_status()
    return response


def prepare(args):
    """Download exactly one ONNX variant per model, plus tokenizer and model cards."""
    import requests

    metadata = read(OUT / "downloads.json") if (OUT / "downloads.json").exists() else {}
    for key in args.models:
        spec = MODELS[key]
        result = metadata.setdefault(key, {"spec": spec, "started_at": now()})
        try:
            upstream = spec["upstream"]
            card_url = f"https://huggingface.co/{upstream}/raw/main/README.md"
            card = fetch(card_url).text
            import re

            license_name = re.search(r"^license:\s*(\S+)", card, re.M)
            if not license_name or license_name[1].lower() != "apache-2.0":
                raise RuntimeError("COMMERCIAL_LICENSE_NOT_VERIFIED")
            card_path = OUT / "licenses" / (key + "-upstream.md")
            card_path.parent.mkdir(parents=True, exist_ok=True)
            card_path.write_text(card, encoding="utf-8")
            result["license"] = {
                "spdx": license_name[1],
                "card_url": card_url,
                "verified_at": now(),
                "card_sha256": digest(card_path),
                "commercial_use": True,
                "obligations": (
                    "Retain Apache-2.0 license, copyright and NOTICE where "
                    "applicable; mark modifications."
                ),
            }
            if "local" in spec:
                folder = ROOT / spec["local"]
                required = [folder / spec["weight"], folder / "tokenizer.json"]
                if not all(p.exists() for p in required):
                    raise FileNotFoundError(str(required))
                result.update(
                    folder=str(folder.relative_to(ROOT)),
                    status="ready",
                    download_bytes=sum(p.stat().st_size for p in required),
                    download_note="Existing local reference: artifact size, no transfer this run",
                    files=[
                        {
                            "path": str(p.relative_to(ROOT)),
                            "bytes": p.stat().st_size,
                            "sha256": digest(p),
                        }
                        for p in required
                    ],
                )
            else:
                repo = spec["repo"]
                pinned = result.get("revision")
                revision_path = "/revision/" + pinned if pinned else ""
                info = fetch(
                    "https://huggingface.co/api/models/" + repo + revision_path + "?blobs=true"
                ).json()
                result["revision"] = revision = info["sha"]
                onnx_card = fetch(f"https://huggingface.co/{repo}/raw/{revision}/README.md").text
                (OUT / "licenses" / (key + "-onnx.md")).write_text(onnx_card, encoding="utf-8")
                result["license"]["onnx_card_url"] = (
                    f"https://huggingface.co/{repo}/blob/{revision}/README.md"
                )
                result["license"]["onnx_card_sha256"] = hashlib.sha256(
                    onnx_card.encode()
                ).hexdigest()
                result["license"]["onnx_metadata_license"] = info.get("cardData", {}).get("license")
                # GTE/BGE converted cards omit license metadata; their explicit links to
                # Apache-2.0 upstream is recorded, not misrepresented as a separate grant.
                available = {f["rfilename"]: f for f in info["siblings"]}
                names = [
                    n
                    for n in available
                    if "/" not in n and (n.endswith(".json") or n in ("merges.txt", "vocab.txt"))
                ]
                names += [spec["weight"]]
                folder = OUT / "models" / key
                files = []
                for name in names:
                    target = folder / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    expected = available[name].get("size")
                    if not target.exists() or (expected and target.stat().st_size != expected):
                        print(
                            json.dumps({"download": key, "file": name, "bytes": expected}),
                            flush=True,
                        )
                        temporary = target.with_suffix(target.suffix + ".partial")
                        with requests.get(
                            f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                            stream=True,
                            timeout=(30, 120),
                        ) as response:
                            response.raise_for_status()
                            with temporary.open("wb") as f:
                                for chunk in response.iter_content(1024 * 1024):
                                    f.write(chunk)
                        if expected and temporary.stat().st_size != expected:
                            raise RuntimeError("DOWNLOAD_SIZE_MISMATCH: " + name)
                        temporary.replace(target)
                    sha = digest(target)
                    remote_sha = available[name].get("lfs", {}).get("sha256")
                    if remote_sha and sha != remote_sha:
                        raise RuntimeError("DOWNLOAD_HASH_MISMATCH: " + name)
                    files.append({"path": name, "bytes": target.stat().st_size, "sha256": sha})
                result.update(
                    folder=str(folder.relative_to(ROOT)),
                    status="ready",
                    files=files,
                    download_bytes=sum(f["bytes"] for f in files),
                )
            result.pop("error", None)
            result["finished_at"] = now()
        except Exception as error:
            result.update(status="failed", error=repr(error))
        write(OUT / "downloads.json", metadata)
        print(
            json.dumps({"prepared": key, "status": result["status"], "error": result.get("error")}),
            flush=True,
        )


def language(text):
    import re

    return "ko" if re.search("[가-힣]", text) else "en"


def original_recall(maximum):
    """Audited, unseen-domain synthetic histories only; shuffle fixed candidate pools."""
    from librarian_data import HELD_OUT

    folder = HERE / "runs/librarian-data"
    buckets = defaultdict(list)
    sources = []
    for path in sorted((folder / "raw").glob("*.json"), key=lambda p: int(p.stem)):
        history = read(path)
        if history["domain"] not in HELD_OUT:
            continue
        audit = folder / "audit" / path.name
        if not audit.exists():
            continue
        sources.append(
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": digest(path),
                "audit_sha256": digest(audit),
                "domain": history["domain"],
            }
        )
        bad = set(read(audit)["bad"])
        turns = {
            (s, t): f"[{session['date']}] {turn['role']}: {turn['text']}"[:800]
            for s, session in enumerate(history["sessions"])
            for t, turn in enumerate(session["turns"])
        }
        for qi, q in enumerate(history["questions"]):
            if qi in bad:
                continue
            positive = {tuple(ref) for ref in q["answers"]}
            hard = {tuple(ref) for ref in q.get("hard_negatives", [])} - positive
            rng = random.Random(91009 + int(path.stem) * 100 + qi)
            other = sorted(set(turns) - positive - hard)
            rng.shuffle(other)
            refs = (sorted(positive) + sorted(hard) + other)[:30]
            rng.shuffle(refs)
            row = {
                "id": f"old-{path.stem}-{qi}",
                "source": "librarian_data.HELD_OUT",
                "domain": history["domain"],
                "history": path.stem,
                "language": language(q["q"]),
                "kind": q.get("kind"),
                "query": q["q"],
                "candidates": [
                    {"text": turns[ref], "label": int(ref in positive), "ref": list(ref)}
                    for ref in refs
                ],
            }
            buckets[row["language"]].append(row)
    rows = []
    # Sample without model scores, stratified by domain/history/kind through fixed shuffle.
    for lang, candidates in sorted(buckets.items()):
        random.Random(91009).shuffle(candidates)
        rows.extend(candidates[:maximum])
    return rows, sources, {lang: len(candidates) for lang, candidates in buckets.items()}


def data(args):
    from librarian_base_save_data import evaluation_rows

    protocol = HERE / "librarian_round3_protocol.json"
    save, save_pairs, save_sources = evaluation_rows()
    old, old_sources, old_counts = original_recall(args.recall_per_language_source)
    actual_status = {
        "status": "not_available_excluded_by_coordinator",
        "authority": "Coordinator msg_5138f57f49d2, 2026-11-09",
        "replacement": "Existing audited HELD_OUT recall; new Codex-generated save evaluation only",
    }
    result = {
        "created_at": now(),
        "seed": 91009,
        "protocol_sha256": digest(protocol),
        "benchmark_content_loaded": False,
        "model_training_performed": False,
        "recall": old,
        "save": save,
        "save_pairs": save_pairs,
        "speed": read(OUT / "speed-fixture.json"),
        "sources": old_sources,
        "save_sources": save_sources,
        "round3_actual_status": actual_status,
        "original_heldout_available_counts": old_counts,
        "save_evaluation_only": True,
        "save_training_use_forbidden": True,
        "limitations": [
            "Round2 is fine-tuned, so only a reference; all other candidates are zero-shot.",
            (
                "Official round3 split does not exist; coordinator explicitly"
                " replaced its evaluation scope."
            ),
            (
                "Recall is a score-independent fixed sample of the audited "
                "original HELD_OUT, not all available questions."
            ),
            (
                "Save histories were independently generated and audited "
                "through isolated Codex CLI; only two domains and six "
                "histories."
            ),
            "Save labels are binary relations, not a trained multi-class shelving head.",
            "Candidate content is capped at 800 characters, with token cap independently reported.",
            (
                "Synthetic questions sample existing audited unseen domains; "
                "prior base-selection on this subset is not claimed."
            ),
        ],
    }
    # Explicitly enforce history and whole-domain separation in the save task.
    dev = {r["history"] for r in save if r["split"] == "dev"}
    test = {r["history"] for r in save if r["split"] == "test"}
    assert not dev & test
    assert not (
        {r["domain"] for r in save if r["split"] == "dev"}
        & {r["domain"] for r in save if r["split"] == "test"}
    )
    assert all(len(r["candidates"]) == 30 for r in result["recall"])
    assert all(any(c["label"] for c in r["candidates"]) for r in result["recall"])
    assert all(len(t) == 800 for f in result["speed"].values() for t in f["candidates"])
    write(OUT / "dataset.json", result)
    summary = {
        "recall": dict(Counter(r["source"] + "/" + r["language"] for r in result["recall"])),
        "save": dict(Counter(r["split"] + "/" + r["task"] + "/" + r["language"] for r in save)),
        "round3_actual_status": actual_status,
        "save_pairs": dict(
            Counter(p["split"] + "/" + p["language"] + "/" + p["gold_relation"] for p in save_pairs)
        ),
        "save_pair_count": len(save_pairs),
        "save_evaluation_only": True,
        "speed_fixture_sha256": digest(OUT / "speed-fixture.json"),
        "dataset_sha256": digest(OUT / "dataset.json"),
    }
    write(OUT / "dataset-summary.json", summary)
    print(json.dumps(summary), flush=True)


class Engine:
    def __init__(
        self,
        key,
        maximum=512,
        batch=1,
        threads=2,
        low_memory=False,
        qwen_binary_head=False,
        tokenizer_backend="hf",
        arena_off=False,
    ):
        from tokenizers import Tokenizer
        import numpy as np
        import onnxruntime as ort

        self.np = np
        if key in ("bge", "qwen") and (OUT / "heavy-early-stop.json").exists():
            raise RuntimeError("HEAVY_MODEL_STOPPED_BY_COORDINATOR: " + key)
        self.key, self.maximum, self.batch = key, maximum, batch
        metadata = read(OUT / "downloads.json")[key]
        folder = ROOT / metadata["folder"]
        if tokenizer_backend == "sentencepiece":
            if key not in ("minilm", "round2"):
                raise ValueError("Compact tokenizer is validated only for MiniLM and round2")
            from librarian_compact_tokenizer import CompactTokenizer

            self.tok = CompactTokenizer(
                ROOT / read(OUT / "downloads.json")["minilm"]["folder"] / "sentencepiece.bpe.model"
            )
        else:
            self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        import psutil

        self.rss_after_tokenizer = psutil.Process().memory_info().rss
        config = read(folder / "config.json") if (folder / "config.json").exists() else {}
        self.config = config
        self.qwen = key == "qwen"
        self.qwen_binary_head = qwen_binary_head
        if self.qwen:
            self.tok.no_padding()
            self.tok.no_truncation()
            self.yes = self.tok.token_to_id("yes")
            self.no = self.tok.token_to_id("no")
        else:
            self.tok.enable_truncation(maximum)
            pad = config.get("pad_token_id", 1)
            self.tok.enable_padding(pad_id=pad, pad_token=self.tok.id_to_token(pad))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if arena_off:
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
        if low_memory:
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            options.add_session_config_entry("session.disable_prepacking", "1")
        weight = folder / MODELS[key]["weight"]
        if self.qwen and qwen_binary_head:
            weight = folder / "onnx/model_binary_head.onnx"
        self.session = ort.InferenceSession(
            str(weight), options, providers=["CPUExecutionProvider"]
        )
        self.rss_after_session = psutil.Process().memory_info().rss
        self.inputs = self.session.get_inputs()
        self.output = next(o.name for o in self.session.get_outputs() if "logits" in o.name)
        self.tokens_observed, self.truncated = [], 0

    def qwen_ids(self, query, text, task):
        instruction = (
            "Given a personal memory question, retrieve past records that answer the question"
            if task == "recall"
            else "Determine whether the Document satisfies the relationship requested in the Query"
        )
        prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based on "
            'the Query and the Instruct provided. Note that the answer can only be "yes" '
            'or "no".<|im_end|>\n<|im_start|>user\n'
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        head = self.tok.encode(prefix, add_special_tokens=False).ids
        tail = self.tok.encode(suffix, add_special_tokens=False).ids
        body = self.tok.encode(
            f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {text}",
            add_special_tokens=False,
        ).ids
        self.truncated += int(len(head) + len(body) + len(tail) > self.maximum)
        return head + body[: self.maximum - len(head) - len(tail)] + tail

    def scores(self, pairs, task="recall"):
        np = self.np
        scores = []
        for offset in range(0, len(pairs), self.batch if not self.qwen else 1):
            part = pairs[offset : offset + (self.batch if not self.qwen else 1)]
            if self.qwen:
                ids = self.qwen_ids(*part[0], task)
                array = np.asarray([ids], dtype=np.int64)
                feed = {
                    "input_ids": array,
                    "attention_mask": np.ones_like(array),
                    "position_ids": np.arange(len(ids), dtype=np.int64).reshape(1, -1),
                }
                for value in self.inputs:
                    if value.name in feed:
                        continue
                    if "past_key_values" in value.name or value.name.startswith("past."):
                        shape = [1, self.config["num_key_value_heads"], 0, self.config["head_dim"]]
                        feed[value.name] = np.zeros(shape, dtype=np.float32)
                    elif value.name == "use_cache_branch":
                        feed[value.name] = np.asarray([False])
                    elif value.name in ("past_sequence_length", "past_seqlen"):
                        feed[value.name] = np.asarray([0], dtype=np.int32)
                    else:
                        raise ValueError("UNKNOWN_QWEN_INPUT: " + value.name)
                self.tokens_observed.append(len(ids))
            else:
                encoded = self.tok.encode_batch(part)
                self.tokens_observed.extend(sum(e.attention_mask) for e in encoded)
                self.truncated += sum(sum(e.attention_mask) >= self.maximum for e in encoded)
                feed = {
                    "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": np.asarray(
                        [e.attention_mask for e in encoded], dtype=np.int64
                    ),
                    "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64),
                }
            output = self.session.run([self.output], {v.name: feed[v.name] for v in self.inputs})[0]
            if self.qwen:
                yes, no = (0, 1) if self.qwen_binary_head else (self.yes, self.no)
                scores.append(float(output[0, -1, yes] - output[0, -1, no]))
            else:
                if output.shape[-1] != 1:
                    raise ValueError("UNEXPECTED_CLASSIFIER_OUTPUT: " + str(output.shape))
                scores.extend(float(v) for v in output.reshape(-1))
        if not np.all(np.isfinite(scores)):
            raise ValueError("NONFINITE_SCORES")
        return scores


def timing(values):
    import numpy as np

    return {
        "median_seconds": statistics.median(values),
        "p95_seconds": float(np.percentile(values, 95)),
        "samples_seconds": values,
        "n": len(values),
    }


def threshold_fit(rows):
    """Single cutoff per binary save operation, selected exclusively on dev accuracy."""
    scores = sorted(set(r["score"] for r in rows))
    thresholds = (
        [scores[0] - 1] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1]
    )
    # Ties: threshold closest to zero; no held-out scores enter this choice.
    return max(
        thresholds,
        key=lambda t: (sum((r["score"] >= t) == bool(r["label"]) for r in rows), -abs(t)),
    )


def accuracy(rows, threshold):
    tp = sum(r["score"] >= threshold and r["label"] == 1 for r in rows)
    tn = sum(r["score"] < threshold and r["label"] == 0 for r in rows)
    fp = sum(r["score"] >= threshold and r["label"] == 0 for r in rows)
    fn = sum(r["score"] < threshold and r["label"] == 1 for r in rows)
    return {
        "n": len(rows),
        "accuracy": (tp + tn) / len(rows),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
    }


def recall_metrics(rows):
    buckets = defaultdict(list)
    for row in rows:
        for key in (row["source"] + "/" + row["language"], "all/" + row["language"]):
            buckets[key].append(row)
    result = {}
    for key, items in buckets.items():
        result[key] = {
            "n": len(items),
            **{f"at{k}": sum(r["rank"] <= k for r in items) / len(items) for k in (1, 3, 5)},
        }
    return result


def worker(args):
    require_gate()

    import psutil

    key = args.models[0]
    began = time.perf_counter()
    result = {
        "model": key,
        "started_at": now(),
        "status": "running",
        "spec": MODELS[key],
        "threads": 2,
        "priority": "BelowNormal",
        "max_tokens": args.max_tokens,
        "batch": args.batch,
        "zero_shot": not MODELS[key]["reference_only"],
        "source_sha256_at_worker_start": digest(Path(__file__).resolve()),
        "metadata": read(OUT / "downloads.json")[key],
    }
    result["tokenizer_backend"] = args.tokenizer_backend
    if args.tokenizer_backend == "sentencepiece":
        parity = read(OUT / "compact-tokenizer-parity.json")
        if parity["status"] != "pass" or parity["dataset_sha256"] != digest(OUT / "dataset.json"):
            raise RuntimeError("COMPACT_TOKENIZER_VALIDATION_REQUIRED")
        result["compact_tokenizer_validation"] = parity
        result["metadata"]["download_bytes"] += parity["model_file_bytes"]
        result["metadata"]["runtime_package_required_bytes"] = (
            sum(
                file["bytes"]
                for file in result["metadata"]["files"]
                if file["path"] != "tokenizer.json"
            )
            + parity["model_file_bytes"]
        )
        result["metadata"]["files"].append(
            {
                "path": "sentencepiece.bpe.model",
                "bytes": parity["model_file_bytes"],
                "sha256": parity["model_file_sha256"],
            }
        )
        result["metadata"]["download_note"] = (
            "Actual base download plus additional original SentencePiece file; "
            "a deployment can omit tokenizer.json, but that smaller package is not the "
            "actual transfer measured here."
        )
    variant_key = key + ("_sentencepiece" if args.tokenizer_backend == "sentencepiece" else "")
    output = OUT / "results" / (variant_key + ".json")
    prior = read(output) if args.reuse_resources and output.exists() else None
    if prior and (
        prior["status"] != "complete"
        or prior.get("max_tokens") != args.max_tokens
        or prior.get("batch") != args.batch
        or prior.get("resources", {}).get("low_memory_session") != args.low_memory
    ):
        prior = None
    write(output, result)
    try:
        binary_head = False
        if key == "qwen":
            transform_script = HERE / "librarian_qwen_head.py"
            for stage in ("convert", "raw", "binary"):
                checkpoint = (
                    OUT
                    / (
                        {
                            "convert": "qwen-binary-head-transform.json",
                            "raw": "qwen-head-check-raw.json",
                            "binary": "qwen-head-check-binary.json",
                        }[stage]
                    )
                )
                if not checkpoint.exists():
                    subprocess.run(
                        [sys.executable, str(transform_script), stage], cwd=ROOT, check=True
                    )
            raw = read(OUT / "qwen-head-check-raw.json")["scores"]
            binary = read(OUT / "qwen-head-check-binary.json")["scores"]
            error = max(abs(a - b) for a, b in zip(raw, binary))
            if error > 1e-4:
                raise RuntimeError("QWEN_BINARY_HEAD_PARITY_FAILED: " + str(error))
            result["qwen_binary_head"] = read(OUT / "qwen-binary-head-transform.json") | {
                "parity_max_abs_error": error,
                "parity_pairs": 2,
            }
            binary_head = True
        # Import the inference runtime before the baseline: measure the incremental
        # tokenizer+model/session cost, not the Python interpreter or runtime library.
        import gc

        import numpy  # noqa: F401 -- establish imported-runtime memory baseline
        import onnxruntime  # noqa: F401 -- establish imported-runtime memory baseline
        import tokenizers  # noqa: F401 -- establish imported-runtime memory baseline

        gc.collect()
        baseline = psutil.Process().memory_info()
        result["resources"] = {
            "baseline_rss_bytes": baseline.rss,
            "baseline_private_bytes": getattr(baseline, "private", None),
            "memory_definition": (
                "RSS increment over Python with numpy, ONNX Runtime and "
                "tokenizers imported; includes loaded tokenizer and model"
            ),
            "low_memory_session": args.low_memory,
            "spinning": {"intra_op": False, "inter_op": False},
        }
        load_start = time.perf_counter()
        engine = Engine(
            key,
            args.max_tokens,
            args.batch,
            low_memory=args.low_memory,
            qwen_binary_head=binary_head,
            tokenizer_backend=args.tokenizer_backend,
        )
        result["load_seconds"] = time.perf_counter() - load_start
        loaded = psutil.Process().memory_info()
        result["resources"].update(
            loaded_rss_bytes=loaded.rss,
            loaded_rss_increase_bytes=max(0, loaded.rss - baseline.rss),
            rss_after_tokenizer_bytes=engine.rss_after_tokenizer,
            rss_after_onnx_session_bytes=engine.rss_after_session,
            tokenizer_rss_increment_bytes=max(0, engine.rss_after_tokenizer - baseline.rss),
            session_rss_increment_over_tokenizer_bytes=max(
                0, engine.rss_after_session - engine.rss_after_tokenizer
            ),
        )
        result["onnx_inputs"] = [
            {"name": v.name, "shape": v.shape, "type": v.type} for v in engine.inputs
        ]
        dataset = read(OUT / "dataset.json")
        result["quality_dataset_sha256"] = digest(OUT / "dataset.json")
        result["speed_fixture_sha256"] = digest(OUT / "speed-fixture.json")
        # Warm up once, excluded from timed runs; include tokenizer work in timed runs.
        engine.scores([("What was decided?", "A fictional release was moved to April.")])
        warmed = psutil.Process().memory_info()
        result["resources"].update(
            warm_rss_bytes=warmed.rss, warm_rss_increase_bytes=max(0, warmed.rss - baseline.rss)
        )
        cpu_a = psutil.Process().cpu_times()
        idle_start = time.perf_counter()
        time.sleep(5)
        idle_seconds = time.perf_counter() - idle_start
        cpu_b = psutil.Process().cpu_times()
        idle_cpu = cpu_b.user + cpu_b.system - cpu_a.user - cpu_a.system
        result["resources"]["idle"] = {
            "wall_seconds": idle_seconds,
            "process_cpu_seconds": idle_cpu,
            "cpu_percent_one_core_basis": 100 * idle_cpu / idle_seconds,
            "cpu_percent_total_logical_capacity": 100
            * idle_cpu
            / idle_seconds
            / psutil.cpu_count(),
        }
        result["speed"] = prior["speed"] if prior else {}
        result["reused_prior_resource_measurements"] = bool(prior)
        result["phase"] = "recall_speed"
        write(output, result)
        # Recall uses 2 threads. Save is measured separately with 1 thread below.
        for task in () if prior else ("recall",):
            for lang in ("ko", "en"):
                fixture = dataset["speed"][lang]
                pairs = [(fixture[task], text) for text in fixture["candidates"]]
                samples = []
                name = task + "/" + lang
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    engine.scores(pairs, task)
                    samples.append(time.perf_counter() - start)
                    result["speed"][name] = timing(samples)
                    write(output, result)
                    print(f"{key}: recall {lang} repeat {len(samples)}/{args.repeats}", flush=True)
                result["speed"][name] = timing(samples)
                print(
                    json.dumps({"model": key, "speed": name, "median": statistics.median(samples)}),
                    flush=True,
                )
                write(output, result)
        # Actually measure candidate-count choices; do not infer TOP from throughput.
        result["top_budget"] = prior["top_budget"] if prior else {}
        for top in () if prior else (1, 3, 5, 10, 20):
            langs = {}
            for lang in ("ko", "en"):
                fixture = dataset["speed"][lang]
                pairs = [(fixture["recall"], text) for text in fixture["candidates"][:top]]
                samples = []
                for _ in range(3):
                    start = time.perf_counter()
                    engine.scores(pairs)
                    samples.append(time.perf_counter() - start)
                langs[lang] = timing(samples)
            result["top_budget"][str(top)] = langs
            write(output, result)
            # If even one warm candidate misses the deadline in both languages,
            # do not spend background CPU sweeping larger rejected TOPs.
            if top == 1 and all(v["p95_seconds"] > 1.0 for v in langs.values()):
                result["top_sweep_stopped_after_one"] = True
                break
        result["recall_rows"] = []
        result["phase"] = "recall_quality"
        for index, row in enumerate(dataset["recall"]):
            scores = engine.scores([(row["query"], c["text"]) for c in row["candidates"]])
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            rank = next(i + 1 for i, j in enumerate(order) if row["candidates"][j]["label"])
            result["recall_rows"].append(
                {k: row[k] for k in ("id", "source", "language", "kind")}
                | {"rank": rank, "scores": scores}
            )
            if (index + 1) % 8 == 0:
                print(
                    json.dumps(
                        {"model": key, "recall": index + 1, "total": len(dataset["recall"])}
                    ),
                    flush=True,
                )
                write(output, result)
        result["recall"] = recall_metrics(result["recall_rows"])
        hot = psutil.Process().memory_info()
        result["resources"].update(
            post_recall_rss_bytes=hot.rss,
            post_recall_rss_increase_bytes=max(0, hot.rss - baseline.rss),
        )
        result["recall_tokenization"] = {
            "pairs": len(engine.tokens_observed),
            "tokens_median": statistics.median(engine.tokens_observed),
            "tokens_max": max(engine.tokens_observed),
            "truncated_or_at_cap": engine.truncated,
        }
        del engine
        gc.collect()
        engine = Engine(
            key,
            args.max_tokens,
            args.batch,
            threads=1,
            low_memory=args.low_memory,
            qwen_binary_head=binary_head,
            tokenizer_backend=args.tokenizer_backend,
        )
        result["save_rows"] = []
        result["phase"] = "save_quality"
        for index, row in enumerate(dataset["save"]):
            score = engine.scores([(row["query"], row["text"])], "save")[0]
            result["save_rows"].append(
                {
                    k: row[k]
                    for k in (
                        "id",
                        "pair_id",
                        "split",
                        "task",
                        "language",
                        "label",
                        "gold_relation",
                    )
                }
                | {"score": score}
            )
            if (index + 1) % 32 == 0:
                write(output, result)
                print(f"{key}: save quality {index + 1}/{len(dataset['save'])}", flush=True)
        result["save"] = {}
        for task in sorted({r["task"] for r in result["save_rows"]}):
            rows = [r for r in result["save_rows"] if r["task"] == task]
            dev = [r for r in rows if r["split"] == "dev"]
            threshold = threshold_fit(dev)
            result["save"][task] = {
                "threshold_from_dev": threshold,
                "dev": accuracy(dev, threshold),
                "test": accuracy([r for r in rows if r["split"] == "test"], threshold),
                "test_by_language": {
                    lang: accuracy(
                        [r for r in rows if r["split"] == "test" and r["language"] == lang],
                        threshold,
                    )
                    for lang in sorted({r["language"] for r in rows})
                },
            }
        decisions = defaultdict(dict)
        for row in result["save_rows"]:
            decisions[row["pair_id"]][row["task"]] = row
        multiclass = []
        for pair_id, tasks in decisions.items():
            margins = {
                task: row["score"] - result["save"][task]["threshold_from_dev"]
                for task, row in tasks.items()
            }
            best = max(margins, key=margins.get)
            predicted = best if margins[best] >= 0 else "unrelated"
            example = next(iter(tasks.values()))
            multiclass.append(
                {
                    "pair_id": pair_id,
                    "predicted": predicted,
                    "gold": example["gold_relation"],
                    "language": example["language"],
                    "split": example["split"],
                }
            )
        result["save_four_way"] = {
            "rule": "Largest positive score-minus-dev-threshold margin; otherwise unrelated",
            "note": (
                "Three binary thresholds independently maximize dev accuracy,"
                " not four-way test accuracy"
            ),
            "by_split": {
                split: {
                    "n": sum(r["split"] == split for r in multiclass),
                    "accuracy": statistics.mean(
                        r["predicted"] == r["gold"] for r in multiclass if r["split"] == split
                    ),
                }
                for split in ("dev", "test")
            },
            "test_by_language": {
                lang: {
                    "n": sum(r["split"] == "test" and r["language"] == lang for r in multiclass),
                    "accuracy": statistics.mean(
                        r["predicted"] == r["gold"]
                        for r in multiclass
                        if r["split"] == "test" and r["language"] == lang
                    ),
                }
                for lang in ("ko", "en", "mixed")
            },
            "rows": multiclass,
        }
        result["save_four_way"]["test_confusion"] = {
            gold: dict(
                Counter(
                    r["predicted"] for r in multiclass if r["split"] == "test" and r["gold"] == gold
                )
            )
            for gold in ("newer_value", "same_task", "throwaway", "unrelated")
        }
        result["tokenization"] = {
            "pairs": len(engine.tokens_observed),
            "tokens_median": statistics.median(engine.tokens_observed),
            "tokens_max": max(engine.tokens_observed),
            "truncated_or_at_cap": engine.truncated,
        }
        # Save quality and timing both use this one-thread session. Never keep
        # two model sessions resident; pace small chunks after continuous timing.
        fixture_rows = dataset["speed"]
        result["phase"] = "save_speed"
        write(output, result)
        for lang in () if prior else ("ko", "en"):
            fixture = fixture_rows[lang]
            pairs = [(fixture["save"], text) for text in fixture["candidates"]]
            samples, cpu_samples = [], []
            for _ in range(args.repeats):
                cpu_a = psutil.Process().cpu_times()
                start = time.perf_counter()
                engine.scores(pairs, "save")
                duration = time.perf_counter() - start
                cpu_b = psutil.Process().cpu_times()
                samples.append(duration)
                cpu_samples.append(cpu_b.user + cpu_b.system - cpu_a.user - cpu_a.system)
                result["save_speed_progress"] = {"language": lang, "repeats": len(samples)}
                write(output, result)
                print(f"{key}: save {lang} repeat {len(samples)}/{args.repeats}", flush=True)
            result["speed"]["save/" + lang] = timing(samples) | {
                "threads": 1,
                "cpu_seconds": cpu_samples,
                "cpu_percent_total_logical_capacity": 100
                * sum(cpu_samples)
                / sum(samples)
                / psutil.cpu_count(),
                "cpu_percent_four_core_capacity": 100 * sum(cpu_samples) / sum(samples) / 4,
            }
            write(output, result)
        # Target 9% of four-core capacity, leaving accounting headroom below 10%.
        # Sleep is cooperative: no busy-wait/spinning loop.
        result["phase"] = "save_paced_cpu"
        write(output, result)
        fixture = fixture_rows["ko"]
        paced = [(fixture["save"], text) for text in fixture["candidates"][:10]]
        cpu_a = psutil.Process().cpu_times()
        start = time.perf_counter()
        chunk_seconds = []
        for pair in paced:
            chunk_start = time.perf_counter()
            before = psutil.Process().cpu_times()
            engine.scores([pair], "save")
            after = psutil.Process().cpu_times()
            work = after.user + after.system - before.user - before.system
            elapsed = time.perf_counter() - chunk_start
            chunk_seconds.append(elapsed)
            time.sleep(max(0.0, work / 0.36 - elapsed))
        paced_wall = time.perf_counter() - start
        cpu_b = psutil.Process().cpu_times()
        paced_cpu = cpu_b.user + cpu_b.system - cpu_a.user - cpu_a.system
        result["resources"]["save_paced_one_thread"] = {
            "pairs": len(paced),
            "wall_seconds": paced_wall,
            "cpu_seconds": paced_cpu,
            "cpu_percent_four_core_capacity": 100 * paced_cpu / paced_wall / 4,
            "cpu_percent_total_logical_capacity": 100 * paced_cpu / paced_wall / psutil.cpu_count(),
            "largest_uninterruptible_pair_seconds": max(chunk_seconds),
            "estimated_wall_seconds_for_30_pairs": paced_wall * 30 / len(paced),
            "method": (
                "One pair per chunk; sleep CPU_seconds/0.36 minus elapsed "
                "after each pair; whole-process CPU measured"
            ),
        }
        result["resources"]["resident_increase_bytes"] = max(
            result["resources"]["loaded_rss_increase_bytes"],
            result["resources"]["warm_rss_increase_bytes"],
            result["resources"]["post_recall_rss_increase_bytes"],
        )
        if prior:
            result["resources"]["resident_increase_bytes"] = max(
                result["resources"]["resident_increase_bytes"],
                prior["resources"]["resident_increase_bytes"],
            )
            result["resources"]["prior_resource_measurement"] = prior["resources"]
        result["status"] = "complete"
        result["phase"] = "complete"
    except Exception as error:
        import traceback

        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        print(result["traceback"], flush=True)
    memory = psutil.Process().memory_info()
    result["memory"] = {
        "scope": "Single isolated Python+ONNX+tokenizer worker; excludes other apps",
        "rss_bytes": memory.rss,
        "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss),
        "private_bytes": getattr(memory, "private", None),
        "peak_private_bytes": getattr(memory, "peak_pagefile", None),
    }
    if prior:
        result["memory"]["prior_worker_peak_rss_bytes"] = prior["memory"]["peak_rss_bytes"]
        result["memory"]["peak_rss_bytes"] = max(
            result["memory"]["peak_rss_bytes"], prior["memory"]["peak_rss_bytes"]
        )
    if result["status"] == "complete":
        resources = result["resources"]
        resources["post_save_rss_bytes"] = memory.rss
        resources["post_save_rss_increase_bytes"] = max(
            0, memory.rss - resources["baseline_rss_bytes"]
        )
        resources["resident_increase_bytes"] = max(
            resources["resident_increase_bytes"], resources["post_save_rss_increase_bytes"]
        )
    result.update(finished_at=now(), wall_seconds=time.perf_counter() - began)
    write(output, result)
    if result["status"] != "complete":
        sys.exit(1)


def run(args):
    require_gate(args.wait_step_a)
    if not (OUT / "dataset.json").exists():
        data(args)
    for key in args.models:
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "worker",
            "--models",
            key,
            "--repeats",
            str(args.repeats),
            "--max-tokens",
            str(args.max_tokens),
            "--batch",
            str(args.batch),
        ]
        if args.low_memory:
            command.append("--low-memory")
        command += ["--tokenizer-backend", args.tokenizer_backend]
        if args.reuse_resources:
            command.append("--reuse-resources")
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        with (OUT / "logs" / (key + ".log")).open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(json.dumps({"model": key, "exit_code": completed.returncode}), flush=True)
    report(args)


def pipeline(args):
    """Resume after the already-running generator, then audit and benchmark serially."""
    import psutil

    if args.wait_generator_pid and psutil.pid_exists(args.wait_generator_pid):
        generator = psutil.Process(args.wait_generator_pid)
        while generator.is_running():
            time.sleep(5)
    subprocess.run(
        [sys.executable, "-u", str(HERE / "librarian_base_save_data.py"), "audit"],
        cwd=ROOT,
        check=True,
    )
    data(args)
    run(args)
    document(args)


def report(args):
    from importlib.metadata import version
    import platform

    import psutil

    dataset = read(OUT / "dataset.json")
    dataset_hash = digest(OUT / "dataset.json")

    def char_stats(texts):
        lengths = list(map(len, texts))
        return {
            "n": len(lengths),
            "min": min(lengths),
            "median": statistics.median(lengths),
            "max": max(lengths),
        }

    results = {}
    for key in args.models:
        path = OUT / "results" / (key + ".json")
        if path.exists():
            result = read(path)
            if (
                result["status"] == "complete"
                and result.get("quality_dataset_sha256") != dataset_hash
            ):
                result["status"] = "stale_dataset"
                result["error"] = "Quality scores do not attest to the current evaluation dataset"
            result.pop("recall_rows", None)
            result.pop("save_rows", None)
            results[key] = result
        else:
            results[key] = {"status": "not_run"}
    compact_path = OUT / "results/minilm_sentencepiece.json"
    if compact_path.exists():
        compact = read(compact_path)
        if (
            compact.get("quality_dataset_sha256") != dataset_hash
            and compact["status"] == "complete"
        ):
            compact["status"] = "stale_dataset"
        compact.pop("recall_rows", None)
        compact.pop("save_rows", None)
        compact["compact_tokenizer_validation"] = read(OUT / "compact-tokenizer-parity.json")
        results["minilm_sentencepiece"] = compact
    eligible = []
    for key, result in results.items():
        if result["status"] != "complete":
            continue
        speed = result["speed"]
        fits30 = max(speed["recall/" + lang]["p95_seconds"] for lang in ("ko", "en")) <= 1.0
        fits = [
            top
            for top, values in result["top_budget"].items()
            if max(values[lang]["p95_seconds"] for lang in ("ko", "en")) <= 1.0
        ]
        resources = result["resources"]
        # Earlier checkpoints captured final RSS too; derive the same conservative
        # resident maximum from recorded values without rerunning inference.
        resources["post_save_rss_bytes"] = result["memory"]["rss_bytes"]
        post_save_baseline = result.get("interruption_recovery", {}).get(
            "baseline_runtime_fixture_and_result_rss_bytes", resources["baseline_rss_bytes"]
        )
        resources["post_save_baseline_rss_bytes"] = post_save_baseline
        resources["post_save_rss_increase_bytes"] = max(
            0, result["memory"]["rss_bytes"] - post_save_baseline
        )
        resources["resident_increase_bytes"] = max(
            resources["resident_increase_bytes"], resources["post_save_rss_increase_bytes"]
        )
        memory_fits = resources["resident_increase_bytes"] <= 300_000_000
        idle_fits = resources["idle"]["cpu_percent_one_core_basis"] <= 0.1
        save_fits = resources["save_paced_one_thread"]["cpu_percent_four_core_capacity"] <= 10.0
        result["gate"] = {
            "thirty_candidate_p95_under_one_second_both_languages": fits30,
            "resident_increase_under_300_decimal_MB": memory_fits,
            "idle_cpu_near_zero_no_spinning": idle_fits,
            "save_one_thread_paced_cpu_at_most_10_percent": save_fits,
            "eligible": fits30 and memory_fits and idle_fits and save_fits,
            "largest_measured_top_under_one_second_both_languages": 30
            if fits30
            else max(map(int, fits), default=0),
            "criterion": (
                "All resource gates mandatory: resident increment <=300 MB; "
                "KO/EN recall30 p95<=1s; idle<=0.1% one-core basis with "
                "spinning disabled; paced save<=10% four-core capacity"
            ),
        }
        if not result["spec"]["reference_only"] and result["gate"]["eligible"]:
            quality = statistics.mean(
                result["recall"]["all/" + lang]["at1"] for lang in ("ko", "en")
            )
            # Respect the hard CPU gate before quality; when no model fits TOP30,
            # prefer the maximum measured feasible TOP, then ranking, then save accuracy.
            eligible.append(
                (
                    quality,
                    statistics.mean(v["test"]["accuracy"] for v in result["save"].values()),
                    key,
                )
            )
    chosen = max(eligible)[-1] if eligible else None
    grids = {}
    for key in results:
        path = OUT / "grid" / (key + ".json")
        if not path.exists():
            grids[key] = {"status": "not_run"}
            continue
        grid = read(path)
        if grid.get("dataset_sha256") != dataset_hash:
            grid["status"] = "stale_dataset"
        # Raw scores and per-question contention observations remain in grid/*.json.
        grid.pop("quality_scores", None)
        for condition in grid.get("conditions", []) + grid.get("small_top_conditions", []):
            condition.pop("ranks", None)
        grid["feasible_latency_conditions"] = [
            {"candidate_count": c["candidate_count"], "max_tokens": c["max_tokens"]}
            for c in grid.get("conditions", []) + grid.get("small_top_conditions", [])
            if c["p95_under_one_second_both_languages"]
        ]
        grids[key] = grid
    cpu_brand = platform.processor()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu_brand = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    result = {
        "created_at": now(),
        "status": "complete"
        if all(r["status"] == "complete" for r in [*results.values(), *grids.values()])
        and all(r.get("small_probe_status") == "complete" for r in grids.values())
        else "incomplete",
        "current_script_sha256": digest(Path(__file__).resolve()),
        "machine": {
            "platform": platform.platform(),
            "cpu_name": cpu_brand,
            "python": sys.version,
            "packages": {
                name: version(name)
                for name in ("onnxruntime", "tokenizers", "numpy", "onnx", "sentencepiece")
            },
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "threads_per_worker": 2,
            "parallel_model_workers": 1,
            "priority": "BelowNormal",
            "concurrent_work": (
                "Coordinator warned another worker was building Rust. Original 512-token "
                "measurements lack per-sample build attestation; do not assert that every "
                "sample overlapped a build. The later 128/256 grid records boundary "
                "build snapshots and system CPU per sample."
            ),
        },
        "step_a_gate": read(OUT / "step-a-gate.json"),
        "dataset": read(OUT / "dataset-summary.json"),
        "save_baselines": {
            "test_binary_majority_accuracy": {
                task: max(counts.values()) / sum(counts.values())
                for task in ("newer_value", "same_task", "throwaway")
                for counts in [
                    Counter(
                        row["label"]
                        for row in dataset["save"]
                        if row["split"] == "test" and row["task"] == task
                    )
                ]
            },
            "test_four_way_majority_accuracy": max(
                Counter(
                    row["gold_relation"] for row in dataset["save_pairs"] if row["split"] == "test"
                ).values()
            )
            / sum(row["split"] == "test" for row in dataset["save_pairs"]),
            "save_speed_scope": (
                "One raw-new-unit/record scoring pass over 30 records. "
                "The zero-shot four-way diagnostic uses three relation prompts per record "
                "(90 scoring calls for 30 records); its full wall time is not directly timed."
            ),
        },
        "speed_inputs": {
            lang: {
                "question_characters": len(fixture["recall"]),
                "new_unit_characters": len(fixture["save"]),
                "candidate_count": len(fixture["candidates"]),
                "candidate_characters": sorted(set(map(len, fixture["candidates"]))),
            }
            for lang, fixture in dataset["speed"].items()
        },
        "quality_input_lengths_characters": {
            lang: {
                "recall_questions": char_stats(
                    r["query"] for r in dataset["recall"] if r["language"] == lang
                ),
                "recall_candidates": char_stats(
                    c["text"]
                    for r in dataset["recall"]
                    if r["language"] == lang
                    for c in r["candidates"]
                ),
                "recall_positive_candidates": char_stats(
                    c["text"]
                    for r in dataset["recall"]
                    if r["language"] == lang
                    for c in r["candidates"]
                    if c["label"]
                ),
            }
            for lang in ("ko", "en")
        },
        "policy": {
            "LongMemEval_content_used": False,
            "LoCoMo_content_used": False,
            "threshold_selection": (
                "Best accuracy on synthetic dev separately per relation; ties closest to zero"
            ),
            "base_selection": (
                "All memory/latency/idle/save resource gates first; among "
                "passing zero-shot candidates, KO/EN mean recall@1 then save "
                "accuracy; no fallback recommendation if none pass"
            ),
            "round2": "Fine-tuned reference only; excluded from zero-shot base choice",
            "quality_pool_size": 30,
            "trained_models": 0,
        },
        "license_review": {
            "upstream_cards": {
                key: "https://huggingface.co/" + spec["upstream"] for key, spec in MODELS.items()
            },
            "all_original_cards_spdx": "Apache-2.0",
            "license_terms": "https://www.apache.org/licenses/LICENSE-2.0",
            "converted_cards_without_license_metadata": ["gte", "bge"],
            "basis": (
                "Converted cards explicitly link to Apache-2.0 upstreams; "
                "missing converted metadata is disclosed"
            ),
            "commercial_use": "Permitted under Apache-2.0 subject to its redistribution conditions",
            "round2_and_qwen_binary_head": (
                "Derived models/graph: preserve applicable notices and identify modifications"
            ),
            "compact_tokenizer_library": {
                "license": "Apache-2.0",
                "source": "https://github.com/google/sentencepiece/blob/master/LICENSE",
                "original_model_file": (
                    "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
                ),
            },
        },
        "default_session_minilm_pilot": (
            read(OUT / "minilm-default-pilot.json")
            if (OUT / "minilm-default-pilot.json").exists()
            else None
        ),
        "models": results,
        "latency_grid": grids,
        "recommendation": {
            "base": chosen,
            "upstream": MODELS[chosen.removesuffix("_sentencepiece")]["upstream"]
            if chosen
            else None,
            "runtime_variant": results[chosen].get("tokenizer_backend", "hf") if chosen else None,
            "candidate_count": 30 if chosen else None,
            "max_tokens": results[chosen]["max_tokens"] if chosen else None,
            "reason_ko": (
                "모든 자원 조건을 통과한 후보 중 합성 정확도로 선택했습니다."
                if chosen
                else (
                    "모든 자원 조건을 통과한 후보가 없어 추천하지 않습니다. "
                    "TOP 축소는 TOP30 합격을 대신하지 않습니다."
                )
            ),
            "not_a_shipping_decision": True,
            "latency_only_envelopes_not_resource_approval": {
                key: grid.get("feasible_latency_conditions", []) for key, grid in grids.items()
            },
        },
        "limitations": dataset["limitations"]
        + [
            (
                "Official round3 split is absent; the coordinator explicitly "
                "replaced it with the reported recall/save evaluation "
                "datasets."
            ),
            "Save relation thresholds are calibrated even for otherwise zero-shot weights.",
            "Peak RAM covers the isolated worker, not the entire Turnbook product.",
            (
                "Recall-two-thread and save-one-thread sessions are measured sequentially, "
                "deleting/recreating the session between jobs. Concurrent-session memory "
                "and production thread-configuration switching cost are not established."
            ),
            (
                "Latency p95 has only the reported number of repeats; TOP "
                "sweep has three repeats per condition."
            ),
            (
                "800-character speed records repeat their own substantive "
                "text; benchmark is token/compute representative, not a "
                "natural history distribution."
            ),
            (
                "Recall quality uses original short HELD_OUT turns, not 800-character "
                "padding. Input-length distributions are reported; semantic truncation "
                "loss on natural 800-character records is not established."
            ),
            (
                "Original resource runs, default-session pilot and follow-up token grid "
                "differ in measurement time and some ORT memory/prepacking settings. "
                "Comparisons across those configurations do not isolate one causal effect."
            ),
            (
                "The 128/256 limits count query and all special tokens; Qwen also spends "
                "this budget on its instruction/chat prompt, leaving less document context."
            ),
        ],
    }
    result["comparison_table"] = []
    for key, row in results.items():
        if row["status"] != "complete":
            result["comparison_table"].append(
                {"model": key, "status": row["status"], "error": row.get("error")}
            )
            continue
        result["comparison_table"].append(
            {
                "model": key,
                "max_tokens": row["max_tokens"],
                "tokenizer_backend": row.get("tokenizer_backend", "hf"),
                "resident_memory_increase_decimal_MB": row["resources"]["resident_increase_bytes"]
                / 1e6,
                "default_session_128_token_resident_increase_decimal_MB": (
                    grids.get(key, {})
                    .get("default_session_resources", {})
                    .get("resident_increase_bytes", 0)
                    / 1e6
                )
                or None,
                "recall30_seconds": {
                    lang: {
                        k: row["speed"]["recall/" + lang][k]
                        for k in ("median_seconds", "p95_seconds")
                    }
                    for lang in ("ko", "en")
                },
                "idle_cpu_percent_one_core": row["resources"]["idle"]["cpu_percent_one_core_basis"],
                "save_cpu_percent_four_cores_continuous": {
                    lang: row["speed"]["save/" + lang]["cpu_percent_four_core_capacity"]
                    for lang in ("ko", "en")
                },
                "save_cpu_percent_four_cores_paced": row["resources"]["save_paced_one_thread"][
                    "cpu_percent_four_core_capacity"
                ],
                "download_decimal_MB": row["metadata"]["download_bytes"] / 1e6,
                "runtime_package_required_decimal_MB": row["metadata"].get(
                    "runtime_package_required_bytes", row["metadata"]["download_bytes"]
                )
                / 1e6,
                "recall": row["recall"],
                "save": row["save"],
                "save_four_way": {
                    k: v for k, v in row.get("save_four_way", {}).items() if k != "rows"
                },
                "gate": row["gate"],
            }
        )
    result["summary_ko"] = {
        "측정상태": "완료" if result["status"] == "complete" else "미완료",
        "추천베이스": chosen,
        "선택원칙": "상주 증가 300 MB, TOP30 1초, 대기 CPU, 저장 CPU 조건을 먼저 적용",
        "꺼내기평가": "감사된 기존 HELD_OUT에서 한국어·영어 각 24문항, 후보 30개",
        "저장평가": "Codex CLI 생성·별도 검토 300쌍; dev/test 각 150쌍; 평가 전용",
        "학습제외": "저장 평가 세트는 이후 3차 학습에서 제외하며 현재 가중치 학습도 없음",
        "측정범위": "Python/ONNX 토크나이저와 모델의 실측; Rust 제품 전체의 RAM 보장 아님",
    }
    write(OUT / "report.json", result)
    print(
        json.dumps(
            {
                "report": str(OUT / "report.json"),
                "status": result["status"],
                "recommendation": chosen,
            }
        ),
        flush=True,
    )


def document(args):
    """Write a compact, resource-first comparison table from measured report fields."""
    result = read(OUT / "report.json")
    names = {
        "minilm": "MiniLM L12H384",
        "minilm_sentencepiece": "MiniLM L12H384 + SentencePiece",
        "round2": "round2 (학습된 참조)",
        "gte": "GTE multilingual base",
        "bge": "BGE v2-m3",
        "qwen": "Qwen3 0.6B",
    }
    lines = [
        "## 2026-11-09 베이스 비교: 자원 합격 조건 우선",
        "",
        "같은 cross-encoder 하나를 recall/save에 사용한다. 상주 증가 300 MB 이하, "
        "recall 30개 후보의 2스레드 p95 1초 이내(한국어·영어 각각), spinning 없는 대기, "
        "저장 1스레드 분할 처리 시 4코어 전체 CPU 10% 이하를 모두 통과해야 추천한다. "
        "MB는 1,000,000 bytes이며 메모리는 ONNX/tokenizers 런타임을 import한 기준에서 "
        "토크나이저+모델을 추가한 RSS 증가량이다. 이번 Python/ONNX 구성의 실측이며 "
        "Rust 구현이나 기존 토크나이저 공유 시 메모리가 같다고 가정하지 않는다.",
        "",
        (
            "| 후보 | 상주 증가 MB | recall 30 KO / EN 중앙값·p95 초; 대기 CPU | save"
            " CPU 연속→분할 % | 다운로드 MB | recall@1 KO / EN | save 정확도 갱신 / 같은"
            " 작업 / 맞장구 | 판정 |"
        ),
        "|---|---:|---|---|---:|---|---|---|",
    ]
    for key in result["models"]:
        row = result["models"].get(key, {"status": "not_run"})
        label = (
            names[key]
            if key == "round2"
            else f"[{names[key]}](https://huggingface.co/"
            f"{MODELS[key.removesuffix('_sentencepiece')]['upstream']})"
        )
        if row["status"] != "complete":
            lines.append(f"| {label} | — | — | — | — | — | — | {row['status']} |")
            continue
        label += f" ({row['max_tokens']} tokens)"
        memory = row["resources"]["resident_increase_bytes"] / 1e6
        recall = " / ".join(
            f"{row['speed']['recall/' + lang]['median_seconds']:.2f}·"
            f"{row['speed']['recall/' + lang]['p95_seconds']:.2f}"
            for lang in ("ko", "en")
        )
        idle = row["resources"]["idle"]["cpu_percent_one_core_basis"]
        continuous = max(
            row["speed"]["save/" + lang]["cpu_percent_four_core_capacity"] for lang in ("ko", "en")
        )
        paced = row["resources"]["save_paced_one_thread"]["cpu_percent_four_core_capacity"]
        quality = " / ".join(f"{row['recall']['all/' + lang]['at1']:.1%}" for lang in ("ko", "en"))
        save = " / ".join(
            f"{row['save'][task]['test']['accuracy']:.1%}"
            for task in ("newer_value", "same_task", "throwaway")
        )
        if row.get("save_four_way"):
            save += f"; 4종 {row['save_four_way']['by_split']['test']['accuracy']:.1%}"
        failures = []
        if not row["gate"]["resident_increase_under_300_decimal_MB"]:
            failures.append("메모리")
        if not row["gate"]["thirty_candidate_p95_under_one_second_both_languages"]:
            failures.append("속도")
        if not row["gate"]["idle_cpu_near_zero_no_spinning"]:
            failures.append("대기 CPU")
        if not row["gate"]["save_one_thread_paced_cpu_at_most_10_percent"]:
            failures.append("저장 CPU")
        verdict = "합격" if row["gate"]["eligible"] else "탈락: " + ", ".join(failures)
        download = f"{row['metadata']['download_bytes'] / 1e6:.1f}"
        if "runtime_package_required_bytes" in row["metadata"]:
            download += f" (배포 {row['metadata']['runtime_package_required_bytes'] / 1e6:.1f})"
        lines.append(
            f"| {label} | {memory:.1f} | "
            f"{recall}; {idle:.2f}% | {continuous:.1f}→{paced:.1f} | "
            f"{download} | {quality} | {save} | {verdict} |"
        )
    lines += [
        "",
        "속도 입력은 후보당 정확히 800자이며, 정확도 입력은 원문 turn을 최대 800자로 제한한다. "
        "질문별 후보 수는 30개다. 속도 반복 수와 RAM peak, @3/@5, "
        "언어별·데이터별 분모 및 임계값은 "
        "[`report.json`](../../research/runs/librarian-base-compare/report.json)에 있다. "
        "원래 측정은 코디네이터의 Rust 빌드 경고가 있었지만 샘플별 중첩 여부는 미확인이다. "
        "저장 CPU의 연속 수치는 KO/EN 중 큰 값이고, 분할은 후보 한 개 처리 후 sleep으로 "
        "초당 CPU 시간 0.36초(기존 MiniLM/round2 측정은 0.4초)를 목표로 한 실제 측정이다. "
        "대기 CPU는 단일 코어 100% 기준이며, "
        "저장 CPU는 물리 4코어 전체 기준이다.",
        "Qwen은 전체 어휘 출력 중 yes/no 열과 마지막 토큰만 남긴 ONNX로 측정했다. "
        "원래 양자화 계산을 유지했고 한국어·영어 두 입력에서 원본 점수 차이는 0이었다. "
        "다운로드 열은 실제 받은 원본 배포 파일 크기이며 수정 그래프 크기는 보고서에 있다.",
        "",
        "원본 4개는 zero-shot, round2는 학습된 비교 참조다. Recall은 기존의 감사된 "
        "`librarian_data.HELD_OUT`에서 질문 언어별 24문항을 점수와 무관하게 고정 추출했다. "
        "공식 round3 분할은 생성이 중단되어 없으며 코디네이터가 평가 범위를 대체했다. "
        "저장 평가 약 300쌍은 새 도메인 2개의 한국어·영어·혼합 대화 6개를 Codex CLI로 "
        "생성·별도 감사했다. dev/test는 도메인과 대화가 겹치지 않고 임계값은 dev에서만 고른다. "
        "저장 표의 정확도는 각 관계의 one-vs-rest 이진 정확도다. 4종 관계 정확도와 혼합 언어 "
        "결과는 보고서에 별도로 있다. 이 데이터는 평가 전용으로 3차 학습에서 제외한다. "
        "두 도메인의 작은 진단이므로 일반화 증거로 해석하지 않는다. "
        "LongMemEval/LoCoMo 내용은 읽지 않았고 "
        "모델 선택에 사용하지 않았다.",
        "",
    ]
    baselines = result["save_baselines"]
    input_lengths = result["quality_input_lengths_characters"]
    if "minilm_sentencepiece" in result["models"]:
        lines += [
            "SentencePiece 행은 같은 MiniLM 가중치와 원래 SentencePiece 파일을 사용한다. "
            "평가·속도 입력 및 특수문자 사례의 7,398개 토큰 상한 조합에서 HF 토큰 ID와 "
            "일치했다. 이 행의 전체 작업 측정 상한은 128토큰이며, 나머지 행의 512토큰 "
            "정확도와 직접 같은 조건으로 해석하지 않는다. 같은 상한의 비교는 아래 조합 표를 "
            "사용한다. 이 실행 방식을 쓰려면 실제 앱에도 해당 토크나이저 구현이 필요하다. "
            "네이티브 구현은 이번 작업에서 바꾸지 않았다.",
            "",
        ]
    lines += [
        "원래 recall 평가 후보의 중앙 길이는 "
        f"한국어 {input_lengths['ko']['recall_candidates']['median']:.0f}자·"
        f"영어 {input_lengths['en']['recall_candidates']['median']:.0f}자다. "
        "800자 속도 입력과 길이가 다르며, 긴 800자 문맥의 잘림 손실은 이 정확도로 "
        "검증하지 않았다.",
        "",
        "recall 2스레드와 save 1스레드는 세션을 차례로 다시 만들어 측정했다. "
        "동시 두 세션의 메모리나 실제 앱의 스레드 설정 전환 비용을 검증한 결과는 아니다. "
        "round2의 파일 크기는 네트워크 전송이 아닌 로컬 산출물 크기다.",
        "",
        "저장 test의 단순 다수 판정 기준점: 관계별 이진 정확도 "
        + " / ".join(
            f"{baselines['test_binary_majority_accuracy'][task]:.1%}"
            for task in ("newer_value", "same_task", "throwaway")
        )
        + f"; 4종 관계 정확도 {baselines['test_four_way_majority_accuracy']:.1%}. "
        "이진 정확도와 함께 균형 정확도·혼동 행렬도 보고서에서 확인한다. "
        "저장 속도는 새 단위와 기존 기록 30개의 단일 점수 계산이다. "
        "4종 관계 진단은 기록마다 관계 프롬프트 3개를 써서 30개에 90쌍 계산이 필요하며 "
        "전체 벽시계 시간은 별도 실측하지 않았다.",
        "",
    ]
    chosen = result["recommendation"]["base"]
    if chosen:
        upstream = MODELS[chosen.removesuffix("_sentencepiece")]["upstream"]
        lines.append(
            f"**라운드 3 베이스 추천: {upstream}.** "
            f"TOP30·총 {result['models'][chosen]['max_tokens']}토큰, "
            f"{result['models'][chosen].get('tokenizer_backend', 'hf')} 토크나이저 구성에서 "
            "모든 자원 조건을 통과한 "
            "후보 중 한국어·영어 평균 recall@1, 이어서 저장 정확도로 선택했다."
        )
    else:
        lines.append(
            "**라운드 3 베이스 추천: 없음.** 모든 자원 조건을 통과한 후보가 없다. "
            "작은 TOP의 참고 속도는 TOP30 합격을 대신하지 않으며, 이 결과로 더 큰 모델의 "
            "학습·도입을 진행하지 않는다."
        )
    tops = [
        f"{key}: TOP{row['gate']['largest_measured_top_under_one_second_both_languages']}"
        f"·{row['max_tokens']}토큰"
        for key, row in result["models"].items()
        if row["status"] == "complete"
    ]
    lines += [
        "",
        "양 언어 p95 1초 안에 들어온 최대 **실측** TOP(3회 반복의 참고값): "
        + "; ".join(tops)
        + ".",
        "",
        "라이선스는 원본 모델 카드에서 모두 Apache-2.0을 확인했다. GTE/BGE ONNX 카드에는 "
        "별도 라이선스 메타데이터가 없어 Apache-2.0 원본으로의 명시적 연결을 기록했다. "
        "카드 URL·검증 시각·해시와 다운로드 파일별 해시는 보고서에 있다. 상업 배포 시 "
        "라이선스/저작권/해당 NOTICE 보존과 수정 표시 의무를 유지한다. 비상업 Jina와 "
        "영어 전용 모델은 대상에서 제외했고, 선택 사항인 한국어 BGE 변환은 실행하지 않았다.",
        "",
    ]
    lines += [
        "### 후보 수와 토큰 상한별 재측정",
        "",
        "다음은 2스레드·BelowNormal·spinning 해제·기본 ORT 메모리/사전패킹 설정의 recall 측정이다. "
        "각 셀은 한국어 / 영어의 중앙값·p95 초와 실제 반복 수 n이다. "
        "BGE/Qwen 조합은 3회, 나머지는 5회 반복했다. "
        "정확도는 동일한 48문항(언어별 24)의 @1/@3/@5다. 10/20개 조건도 정답 후보를 "
        "유지하고 점수와 무관하게 음성 후보를 줄였다. 따라서 후보 검색의 누락률을 포함하지 "
        "않는 조건부 reranking 정확도이며, 후보 수 감소에 따른 정확도 상승은 일반화할 수 없다.",
        "",
        "| 후보 | 개수 / 토큰 상한 | KO 중앙값·p95 / EN 중앙값·p95 초 | "
        "recall KO @1/@3/@5 | recall EN @1/@3/@5 | 양 언어 p95≤1초 | 빌드 관측 |",
        "|---|---|---|---|---|---|---|",
    ]
    envelopes = []
    for key, grid in result.get("latency_grid", {}).items():
        if grid["status"] != "complete":
            lines.append(f"| {key} | {grid['status']} | — | — | — | — | — |")
            continue
        for condition in grid["conditions"]:
            speed = " / ".join(
                f"{condition['speed'][lang]['median_seconds']:.2f}·"
                f"{condition['speed'][lang]['p95_seconds']:.2f}(n={condition['speed'][lang]['n']})"
                for lang in ("ko", "en")
            )
            quality = [
                "/".join(
                    f"{condition['recall']['all/' + lang]['at' + str(k)]:.1%}" for k in (1, 3, 5)
                )
                for lang in ("ko", "en")
            ]
            observations = [
                item for lang in ("ko", "en") for item in condition["speed"][lang]["observations"]
            ]
            builds = sum(item["build_observed"] for item in observations)
            verdict = "통과" if condition["p95_under_one_second_both_languages"] else "초과"
            lines.append(
                f"| {names[key]} | {condition['candidate_count']} / {condition['max_tokens']} | "
                f"{speed} | {quality[0]} | {quality[1]} | {verdict} | "
                f"{builds}/{len(observations)} |"
            )
        feasible = grid.get("feasible_latency_conditions", [])
        envelopes.append(
            key
            + ": "
            + (
                ", ".join(f"TOP{c['candidate_count']}·{c['max_tokens']}토큰" for c in feasible)
                if feasible
                else "측정한 조건에서 1초 이내 없음"
            )
        )
    lines += [
        "",
        "10개 미만 추가 측정: 각 토큰 상한에서 TOP1/3/5 중 양 언어 p95≤1초인 최대 TOP을 "
        "표시한다. 통과가 없으면 TOP1의 실제 결과를 표시한다. 3회 반복이며 TOP1의 정답 "
        "조건부 정확도 100%는 자명한 값이다. 정답을 최소 하나 유지한 후보 목록이므로 "
        "실제 후보 검색의 성공률을 뜻하지 않는다.",
        "",
        "| 후보 | TOP / 토큰 | KO 중앙값·p95 / EN 중앙값·p95 초 | "
        "KO @1/@3/@5 | EN @1/@3/@5 | 1초 판정 |",
        "|---|---|---|---|---|---|",
    ]
    for key, grid in result.get("latency_grid", {}).items():
        for maximum in (128, 256):
            choices = [
                c for c in grid.get("small_top_conditions", []) if c["max_tokens"] == maximum
            ]
            if len(choices) != 3:
                continue
            passing = [c for c in choices if c["p95_under_one_second_both_languages"]]
            selected = max(passing, key=lambda c: c["candidate_count"]) if passing else choices[0]
            speeds = " / ".join(
                f"{selected['speed'][lang]['median_seconds']:.2f}·"
                f"{selected['speed'][lang]['p95_seconds']:.2f}"
                for lang in ("ko", "en")
            )
            quality = [
                "/".join(
                    f"{selected['recall']['all/' + lang]['at' + str(k)]:.1%}" for k in (1, 3, 5)
                )
                for lang in ("ko", "en")
            ]
            verdict = "통과" if passing else "초과"
            lines.append(
                f"| {names[key]} | {selected['candidate_count']} / {maximum} | {speeds} | "
                f"{quality[0]} | {quality[1]} | {verdict} |"
            )
    lines += [
        "",
        "**1초 이내 조건(p95, 두 언어 모두):** " + "; ".join(envelopes) + ".",
        "",
        "기본 세션의 128토큰 로드·warm-up·5초 대기 중 최대 RSS 증가(정확도 캐시 생성 전): "
        + "; ".join(
            f"{key} {grid['default_session_resources']['resident_increase_bytes'] / 1e6:.1f} MB"
            f", 대기 CPU {grid['default_session_resources']['idle_cpu_percent_one_core']:.2f}%"
            for key, grid in result.get("latency_grid", {}).items()
            if "default_session_resources" in grid
        )
        + ". 입력을 늘렸을 때의 상주량 보장은 아니다.",
        "",
        "이 조건은 속도만의 진단이며 300 MB 상주 기준이나 원래 TOP30 조건을 대체하지 않는다. "
        "기존 512토큰 측정 당시 코디네이터가 다른 작업자의 Rust 빌드를 알렸지만 샘플별 "
        "중첩은 기록하지 않아 경합 여부를 단정할 수 없다. 위 재측정은 매 샘플 전후 "
        "빌드 프로세스와 구간 시스템 CPU 사용률을 기록했다(보고서의 observations). "
        "빌드 미관측은 다른 CPU 작업이 없었다는 뜻이 아니며, 매우 짧은 빌드는 경계 관측에서 "
        "빠질 수 있다. MiniLM 원래 기본 세션의 30개·512토큰 재측정도 보고서에 별도로 있다.",
        "",
    ]
    matched = result.get("latency_grid", {}).get("minilm", {}).get("default_minilm_512_30_repeat")
    if matched:
        pilot = result["default_session_minilm_pilot"]
        lines += [
            "MiniLM 기본 세션, 30개·512토큰의 같은 설정 재측정(중앙값·p95 초):",
            "",
            "| 구간 | KO | EN | 빌드 관측 근거 |",
            "|---|---|---|---|",
        ]
        first = [
            f"{pilot['recall_' + lang]['median_seconds']:.2f}·"
            f"{pilot['recall_' + lang]['p95_seconds']:.2f}"
            for lang in ("ko", "en")
        ]
        repeated = [
            f"{matched[lang]['median_seconds']:.2f}·{matched[lang]['p95_seconds']:.2f}"
            for lang in ("ko", "en")
        ]
        builds = sum(
            observation["build_observed"]
            for lang in ("ko", "en")
            for observation in matched[lang]["observations"]
        )
        samples = sum(len(matched[lang]["observations"]) for lang in ("ko", "en"))
        lines += [
            f"| 초기 10회 | {first[0]} | {first[1]} | 코디네이터 경고, 샘플별 미확인 |",
            f"| 재측정 각 5회 | {repeated[0]} | {repeated[1]} | 관측 {builds}/{samples}회 |",
            "",
            "두 구간은 시점이 달라 열 상태·다른 작업도 달라질 수 있다. 차이를 빌드 경합의 "
            "인과 효과로 해석하지 않는다.",
            "",
        ]
    path = ROOT / "docs/design/librarian.md"
    content = path.read_text(encoding="utf-8")
    begin, end = "<!-- librarian-base-compare:start -->", "<!-- librarian-base-compare:end -->"
    section = begin + "\n" + "\n".join(lines) + "\n" + end
    if begin in content and end in content:
        start, finish = content.index(begin), content.index(end) + len(end)
        content = content[:start] + section + content[finish:]
    else:
        content = content.rstrip() + "\n\n" + section + "\n"
    path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "data", "run", "worker", "report", "document", "gate", "pipeline"),
    )
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--wait-step-a", action="store_true")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--tokenizer-backend", choices=("hf", "sentencepiece"), default="hf")
    parser.add_argument("--reuse-resources", action="store_true")
    parser.add_argument("--wait-generator-pid", type=int)
    parser.add_argument("--recall-per-language-source", type=int, default=24)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    limits()
    if args.stage == "gate":
        print(json.dumps(require_gate(args.wait_step_a)))
    elif args.stage in ("report", "document") and (OUT / "heavy-early-stop.json").exists():
        import librarian_base_finish as followup

        if args.stage == "report":
            followup.finalize(args)
        else:
            followup.document(read(OUT / "report.json"))
    else:
        globals()[args.stage](args)


if __name__ == "__main__":
    main()
