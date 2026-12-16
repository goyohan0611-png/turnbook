"""Bounded light-model follow-up after the coordinator's heavy-model early stop.

Fresh processes measure resident RSS; all inference is serial, BelowNormal, no
spinning. No model is trained, and only the locked synthetic evaluation is read.
"""

# ruff: noqa: E501 -- report prose and Markdown table strings keep deliberate wrapping.

from __future__ import annotations

from pathlib import Path
import argparse
import gc
import subprocess
import sys
import time

import librarian_base_compare as base
import librarian_base_grid as grid

CONFIGS = [
    ("hf", 1, 2, True),
    ("hf", 4, 2, True),
    ("hf", 8, 1, True),
    ("sentencepiece", 1, 2, False),
    ("sentencepiece", 4, 2, True),
    ("sentencepiece", 8, 1, True),
]


def config_id(key, backend, batch, threads, arena_off):
    return f"{key}-{backend}-b{batch}-t{threads}-arena{'off' if arena_off else 'on'}"


def stop():
    record = {
        "at": base.now(),
        "authority": "coordinator msg_885483e89bbc; user-directed resource-first early stop",
        "status": "stopped: over gate",
        "models": ["bge", "qwen"],
        "model_status": {"bge": "stopped: over gate", "qwen": "not measured: over gate"},
        "process_check": "No comparison/grid/recovery/compact benchmark processes alive at follow-up start",
        "scope": "Do not run Qwen full measurements or resume BGE; preserve all partial observations",
        "required_followup": "MiniLM/round2 10/20/30 x 128/256, small TOP, batch/arena/thread RSS investigation",
    }
    base.write(base.OUT / "heavy-early-stop.json", record)
    for key in record["models"]:
        for kind in ("results", "grid"):
            path = base.OUT / kind / (key + ".json")
            row = base.read(path) if path.exists() else {"model": key}
            row["status_before_resource_stop"] = row.get("status", "not_run")
            row["status"] = (
                "not_measured_over_gate"
                if key == "qwen" and kind == "results"
                else "stopped_over_gate"
            )
            row["early_stop"] = record
            base.write(path, row)


def validate_round2():
    """The fine-tuned tokenizer JSON differs in serialization; check real IDs."""
    base.limits()
    from librarian_compact_tokenizer import CompactTokenizer
    from tokenizers import Tokenizer

    data = base.read(base.OUT / "dataset.json")
    meta = base.read(base.OUT / "downloads.json")
    hf = Tokenizer.from_file(str(base.ROOT / meta["round2"]["folder"] / "tokenizer.json"))
    sp = CompactTokenizer(base.ROOT / meta["minilm"]["folder"] / "sentencepiece.bpe.model")
    pairs = [(r["query"], c["text"]) for r in data["recall"] for c in r["candidates"]]
    pairs += [(r["query"], r["text"]) for r in data["save"]]
    for fixture in data["speed"].values():
        pairs += [
            (fixture[job], text) for job in ("recall", "save") for text in fixture["candidates"]
        ]
    checked = 0
    for cap in (128, 256, 512):
        hf.enable_truncation(cap)
        hf.enable_padding(pad_id=1, pad_token="<pad>")
        sp.enable_truncation(cap)
        for start in range(0, len(pairs), 8):
            part = pairs[start : start + 8]
            for a, b in zip(hf.encode_batch(part), sp.encode_batch(part), strict=True):
                assert a.ids == b.ids and a.attention_mask == b.attention_mask
                assert a.type_ids == b.type_ids
                checked += 1
    base.write(
        base.OUT / "round2-compact-tokenizer-parity.json",
        {
            "status": "pass",
            "checked": checked,
            "mismatches": 0,
            "dataset_sha256": base.digest(base.OUT / "dataset.json"),
            "hf_tokenizer_sha256": base.digest(
                base.ROOT / meta["round2"]["folder"] / "tokenizer.json"
            ),
            "scope": "All recall/save/speed pairs, caps128/256/512, dynamic batches8 including padded masks/types",
        },
    )
    print(f"round2 compact parity: {checked} pairs", flush=True)


def engine_for(row, maximum=128, threads=None):
    return base.Engine(
        row["model"],
        maximum,
        row["batch"],
        row["threads"] if threads is None else threads,
        tokenizer_backend=row["tokenizer_backend"],
        arena_off=row["arena_off"],
    )


def config_worker(args):
    base.limits()
    base.require_gate()
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import psutil
    import tokenizers  # noqa: F401

    data = base.read(base.OUT / "dataset.json")
    gc.collect()
    process = psutil.Process()
    baseline = process.memory_info().rss
    row = {
        "model": args.model,
        "tokenizer_backend": args.backend,
        "batch": args.batch,
        "threads": args.threads,
        "arena_off": args.arena_off,
        "prepacking": True,
        "status": "running",
        "started_at": base.now(),
        "max_tokens": 128,
        "priority": "BelowNormal",
        "spinning": False,
        "dataset_sha256": base.digest(base.OUT / "dataset.json"),
        "source_sha256": base.digest(Path(__file__)),
        "baseline_runtime_and_fixture_rss_bytes": baseline,
    }
    target = (
        base.OUT
        / "ram"
        / (config_id(args.model, args.backend, args.batch, args.threads, args.arena_off) + ".json")
    )
    engine = engine_for(row)
    row["tokenizer_increment_bytes"] = engine.rss_after_tokenizer - baseline
    row["session_increment_over_tokenizer_bytes"] = (
        engine.rss_after_session - engine.rss_after_tokenizer
    )
    row["loaded_increment_bytes"] = process.memory_info().rss - baseline
    row["recall30"] = {}
    warm = data["speed"]["ko"]
    engine.scores([(warm["recall"], c) for c in warm["candidates"]])
    row["warm_increment_bytes"] = process.memory_info().rss - baseline
    for lang, fixture in data["speed"].items():
        pairs = [(fixture["recall"], c) for c in fixture["candidates"]]
        samples = [grid.measured(lambda: engine.scores(pairs))[1] for _ in range(2)]
        row["recall30"][lang] = base.timing([s["seconds"] for s in samples]) | {
            "observations": samples
        }
        print(f"RAM {target.stem}: {lang} timed", flush=True)
        base.write(target, row)
    row["post_work_increment_bytes"] = process.memory_info().rss - baseline
    cpu = sum(process.cpu_times()[:2])
    began = time.perf_counter()
    time.sleep(3)
    idle = time.perf_counter() - began
    row["idle_cpu_percent_one_core"] = 100 * (sum(process.cpu_times()[:2]) - cpu) / idle
    row["resident_increment_bytes"] = max(
        row[name]
        for name in ("loaded_increment_bytes", "warm_increment_bytes", "post_work_increment_bytes")
    )
    row["absolute_peak_rss_bytes"] = process.memory_info().peak_wset
    row["status"] = "complete"
    row["ended_at"] = base.now()
    base.write(target, row)


def sweep(args):
    base.limits()
    validate_round2()
    for key in ("minilm", "round2"):
        for backend, batch, threads, arena_off in CONFIGS:
            target = (
                base.OUT / "ram" / (config_id(key, backend, batch, threads, arena_off) + ".json")
            )
            if target.exists() and base.read(target)["status"] == "complete":
                continue
            command = [
                sys.executable,
                str(Path(__file__)),
                "config",
                "--model",
                key,
                "--backend",
                backend,
                "--batch",
                str(batch),
                "--threads",
                str(threads),
            ]
            if arena_off:
                command.append("--arena-off")
            subprocess.run(command, cwd=base.ROOT, check=True)
    for key in ("minilm", "round2"):
        subprocess.run(
            [sys.executable, str(base.HERE / "librarian_base_grid.py"), "small", "--models", key],
            cwd=base.ROOT,
            check=True,
        )


def focused(args):
    """Shipping envelope for the compact, batch1 two-thread session.

    Keep scoring batch1 so the original same-token scores are reusable exactly;
    the RAM sweep also reports throughput alternatives without promoting them.
    """
    base.limits()
    base.require_gate()
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import psutil
    import tokenizers  # noqa: F401

    data = base.read(base.OUT / "dataset.json")
    process = psutil.Process()
    row = {
        "model": args.model,
        "status": "running",
        "tokenizer_backend": "sentencepiece",
        "batch": 1,
        "threads": 2,
        "arena_off": False,
        "prepacking": True,
        "priority": "BelowNormal",
        "spinning": False,
        "started_at": base.now(),
        "dataset_sha256": base.digest(base.OUT / "dataset.json"),
        "source_sha256": base.digest(Path(__file__)),
        "conditions": [],
        "memory_definition": "Increment over imported numpy/ORT/tokenizers plus fixture, fresh worker; no model session sharing",
    }
    baseline = process.memory_info().rss
    row["baseline_rss_bytes"] = baseline
    target = base.OUT / "focused" / (args.model + ".json")
    engine = engine_for(row)
    row["loaded_increment_bytes"] = process.memory_info().rss - baseline
    row["tokenizer_increment_bytes"] = engine.rss_after_tokenizer - baseline
    row["session_increment_over_tokenizer_bytes"] = (
        engine.rss_after_session - engine.rss_after_tokenizer
    )
    resident = row["loaded_increment_bytes"]
    source_grid = base.read(base.OUT / "grid" / (args.model + ".json"))
    for cap in (128, 256):
        engine.maximum = cap
        engine.tok.enable_truncation(cap)
        f = data["speed"]["ko"]
        engine.scores([(f["recall"], f["candidates"][0])])
        for top in (1, 3, 5, 10, 20, 30):
            condition = {"candidate_count": top, "max_tokens": cap, "speed": {}}
            for lang, fixture in data["speed"].items():
                pairs = [(fixture["recall"], c) for c in fixture["candidates"][:top]]
                samples = []
                repeats = 5 if top <= 5 else 3
                for repeat in range(repeats):
                    samples.append(grid.measured(lambda: engine.scores(pairs))[1])
                    print(
                        f"focused {args.model}: cap{cap} TOP{top} {lang} {repeat + 1}/{repeats}",
                        flush=True,
                    )
                condition["speed"][lang] = base.timing([s["seconds"] for s in samples]) | {
                    "observations": samples
                }
            ranks = grid.subset_ranks(data["recall"], source_grid["quality_scores"][str(cap)], top)
            condition["recall"] = base.recall_metrics(ranks)
            condition["quality_basis"] = (
                "Validated identical tokenizer IDs/masks and unchanged weights, batch1/session options; same-cap saved batch1 scores"
            )
            condition["p95_under_one_second_both_languages"] = all(
                condition["speed"][lang]["p95_seconds"] <= 1 for lang in ("ko", "en")
            )
            row["conditions"].append(condition)
            resident = max(resident, process.memory_info().rss - baseline)
            base.write(target, row)
    before = sum(process.cpu_times()[:2])
    began = time.perf_counter()
    time.sleep(5)
    row["idle_cpu_percent_one_core"] = (
        100 * (sum(process.cpu_times()[:2]) - before) / (time.perf_counter() - began)
    )
    # Recreate, rather than keep two resident sessions, for one-thread save work.
    del engine
    gc.collect()
    engine = engine_for(row, 128, threads=1)
    row["save"] = {}
    for lang, fixture in data["speed"].items():
        pairs = [(fixture["save"], c) for c in fixture["candidates"]]
        observations = [grid.measured(lambda: engine.scores(pairs, "save"))[1] for _ in range(3)]
        row["save"][lang] = base.timing([s["seconds"] for s in observations]) | {
            "observations": observations
        }
        base.write(target, row)
    # Quality at128 is not copied from512: recompute all900 relation scores.
    scored = []
    for index, item in enumerate(data["save"]):
        scored.append(item | {"score": engine.scores([(item["query"], item["text"])], "save")[0]})
        if index % 50 == 0:
            print(f"focused {args.model}: save quality {index}/900", flush=True)
    row["save_relations"] = {}
    for task in ("newer_value", "same_task", "throwaway"):
        rows = [r for r in scored if r["task"] == task]
        threshold = base.threshold_fit([r for r in rows if r["split"] == "dev"])
        row["save_relations"][task] = {
            "threshold_from_dev": threshold,
            "dev": base.accuracy([r for r in rows if r["split"] == "dev"], threshold),
            "test": base.accuracy([r for r in rows if r["split"] == "test"], threshold),
            "test_by_language": {
                lang: base.accuracy(
                    [r for r in rows if r["split"] == "test" and r["language"] == lang],
                    threshold,
                )
                for lang in ("ko", "en", "mixed")
            },
        }
    row["save_scores"] = scored
    f = data["speed"]["ko"]
    cpu = sum(process.cpu_times()[:2])
    began = time.perf_counter()
    for text in f["candidates"][:10]:
        chunk = time.perf_counter()
        before = sum(process.cpu_times()[:2])
        engine.scores([(f["save"], text)], "save")
        used = sum(process.cpu_times()[:2]) - before
        time.sleep(max(0, used / 0.36 - (time.perf_counter() - chunk)))
    duration = time.perf_counter() - began
    row["save_paced_one_thread"] = {
        "pairs": 10,
        "seconds": duration,
        "cpu_percent_four_core_capacity": 100 * (sum(process.cpu_times()[:2]) - cpu) / duration / 4,
        "method": "one pair, then sleep CPU seconds/0.36 minus elapsed; target9% four-core capacity",
    }
    resident = max(resident, process.memory_info().rss - baseline)
    row["resident_increment_bytes"] = resident
    row["absolute_peak_rss_bytes"] = process.memory_info().peak_wset
    row["status"] = "complete"
    row["ended_at"] = base.now()
    base.write(target, row)


def finalize(args):
    """Final report uses the stopped scope, retaining rather than hiding failed gates."""
    base.limits()
    from collections import defaultdict
    import contextlib
    import io
    import statistics

    with contextlib.redirect_stdout(io.StringIO()):
        base.report(argparse.Namespace(models=list(base.MODELS)))
    report = base.read(base.OUT / "report.json")
    downloads = base.read(base.OUT / "downloads.json")
    ram = [base.read(p) for p in sorted((base.OUT / "ram").glob("*.json"))]
    focused_rows = {
        key: base.read(base.OUT / "focused" / (key + ".json")) for key in ("minilm", "round2")
    }
    for key in ("minilm", "round2"):
        assert report["models"][key]["status"] == "complete"
        assert report["latency_grid"][key]["status"] == "complete"
        assert report["latency_grid"][key]["small_probe_status"] == "complete"
        assert len(report["latency_grid"][key]["conditions"]) == 6
        row = focused_rows[key]
        assert row["status"] == "complete"
        assert row["dataset_sha256"] == base.digest(base.OUT / "dataset.json")
        assert len(row["conditions"]) == 12 and len(row["save_scores"]) == 900
        assert sum(r["model"] == key and r["status"] == "complete" for r in ram) == len(CONFIGS)
        by_pair = defaultdict(dict)
        for score in row["save_scores"]:
            by_pair[score["pair_id"]][score["task"]] = score
        for task, metrics in row["save_relations"].items():
            threshold = metrics["threshold_from_dev"]
            metrics["test_by_language"] = {
                lang: base.accuracy(
                    [
                        s
                        for s in row["save_scores"]
                        if s["task"] == task and s["split"] == "test" and s["language"] == lang
                    ],
                    threshold,
                )
                for lang in ("ko", "en", "mixed")
            }
        decisions = []
        for pair_id, tasks in by_pair.items():
            margins = {
                task: r["score"] - row["save_relations"][task]["threshold_from_dev"]
                for task, r in tasks.items()
            }
            best = max(margins, key=margins.get)
            example = next(iter(tasks.values()))
            decisions.append(
                {
                    "pair_id": pair_id,
                    "gold": example["gold_relation"],
                    "predicted": best if margins[best] >= 0 else "unrelated",
                    "split": example["split"],
                    "language": example["language"],
                }
            )
        row["save_four_way_test_accuracy"] = statistics.mean(
            r["predicted"] == r["gold"] for r in decisions if r["split"] == "test"
        )
        row["save_four_way_test_by_language"] = {
            lang: statistics.mean(
                r["predicted"] == r["gold"]
                for r in decisions
                if r["split"] == "test" and r["language"] == lang
            )
            for lang in ("ko", "en", "mixed")
        }
        row["save_four_way_decisions"] = decisions
        row["gate"] = {
            "memory_under_300_decimal_MB": row["resident_increment_bytes"] <= 300_000_000,
            "idle_near_zero_no_spinning": row["idle_cpu_percent_one_core"] <= 0.1,
            "save_cpu_at_most_10_percent_four_cores": row["save_paced_one_thread"][
                "cpu_percent_four_core_capacity"
            ]
            <= 10,
        }
        feasible = [
            c
            for c in row["conditions"]
            if c["candidate_count"] >= 3 and c["p95_under_one_second_both_languages"]
        ]
        row["largest_useful_feasible_condition"] = max(
            feasible, key=lambda c: (c["candidate_count"], c["max_tokens"]), default=None
        )
        base.write(base.OUT / "focused" / (key + ".json"), row)
        row.pop("save_scores")
    report["status"] = "complete"
    report["completion_scope"] = {
        "authority": base.read(base.OUT / "heavy-early-stop.json"),
        "required": "Original MiniLM/round2 6-condition grids + small TOPs; fresh RSS sweep and compact runtime envelopes/save tests",
        "heavy_candidates": "BGE stopped: over gate; Qwen not measured: over gate (full profile); partial Qwen grid retained; no heavy jobs queued",
        "optional_lighter_models": "Not attempted: bounded follow-up prioritized validated existing MiniLM architecture",
    }
    report["ram_configuration_sweep"] = ram
    report["focused_compact_runtime"] = focused_rows

    def observations(value):
        if isinstance(value, dict):
            if {"seconds", "before", "after", "build_observed"} <= value.keys():
                yield value
            else:
                for child in value.values():
                    yield from observations(child)
        elif isinstance(value, list):
            for child in value:
                yield from observations(child)

    report["contention_summary"] = {}
    for group in ("grid", "ram", "focused"):
        summaries = {}
        for path in sorted((base.OUT / group).glob("*.json")):
            # A derived best-condition field can repeat the same observations.
            # Count actual timed calls once rather than counting JSON references.
            samples = list(
                {
                    (s["before"]["at"], s["after"]["at"]): s for s in observations(base.read(path))
                }.values()
            )
            if not samples:
                continue
            cpu = [s["system_cpu_percent"] for s in samples if s["system_cpu_percent"] is not None]
            summaries[path.stem] = {
                "timed_observations": len(samples),
                "build_seen_at_boundaries": sum(s["build_observed"] for s in samples),
                "no_build_seen_at_boundaries": sum(not s["build_observed"] for s in samples),
                "system_cpu_percent_min_median_max": [min(cpu), statistics.median(cpu), max(cpu)],
                "first_sample_at": min(s["before"]["at"] for s in samples),
                "last_sample_at": max(s["after"]["at"] for s in samples),
            }
        report["contention_summary"][group] = summaries
    report["contention_summary"]["original512"] = (
        "Build overlap unknown; later matched default512 MiniLM rerun retains observed no-build boundary samples, not controlled idle CPU/thermal state"
    )
    report["tokenizer_validation"] = {
        "minilm": base.read(base.OUT / "compact-tokenizer-parity.json"),
        "round2": base.read(base.OUT / "round2-compact-tokenizer-parity.json"),
    }
    for validation in report["tokenizer_validation"].values():
        assert validation["status"] == "pass"
        assert validation["dataset_sha256"] == base.digest(base.OUT / "dataset.json")
    assert report["tokenizer_validation"]["minilm"]["model_file_sha256"] == base.digest(
        base.ROOT / downloads["minilm"]["folder"] / "sentencepiece.bpe.model"
    )
    report["lowest_measured_resident_configuration"] = {
        key: min((r for r in ram if r["model"] == key), key=lambda r: r["resident_increment_bytes"])
        for key in ("minilm", "round2")
    }
    report["memory_explanation"] = {
        "product_core_embedder_loaded_total_MB_coordinator_reported": 203,
        "product_total_independently_measured_here": False,
        "standalone_original_minilm_resident_increment_MB": report["models"]["minilm"]["resources"][
            "resident_increase_bytes"
        ]
        / 1e6,
        "baseline": "Python interpreter/runtime already imported; resident increment includes tokenizer, weights, ORT allocations; RSS is not private commit",
        "cause": "HF Tokenizers loads XLM-R's 250k vocabulary into large structures (~262 MB). ONNX session adds ~137-150 MB. Batch/arena changes alone retain the vocabulary cost. Original SentencePiece removes that duplicate vocabulary representation.",
        "production_caveat": "Standalone Python increment and a 203 MB Rust core total are different scopes. Shared runtime/tokenizer residency in the app was not measured. Do not add or subtract these as an app RAM prediction.",
        "session_policy": "Recall2 and save1 intra threads measured by deleting/recreating sessions; simultaneous resident sessions and native hot-switch overhead unmeasured",
    }
    minilm = focused_rows["minilm"]
    feasible = minilm["largest_useful_feasible_condition"]
    passed = all(minilm["gate"].values()) and feasible is not None
    report["recommendation"] = {
        "base": base.MODELS["minilm"]["upstream"] if passed else None,
        "runtime_variant": "validated original SentencePiece, int8 ONNX, batch1, arena/prepacking on, intra2 recall / intra1 paced save"
        if passed
        else None,
        "candidate_count": feasible["candidate_count"] if passed else None,
        "max_tokens": feasible["max_tokens"] if passed else None,
        "gate_passed_for_recommended_configuration": passed,
        "original_30_candidate_requirement_passed": False,
        "reason_ko": (
            "상주 메모리·대기 CPU·분할 저장 CPU 기준을 통과한 MiniLM의 검증된 SentencePiece 실행 경로를 3차 학습 베이스로 추천한다. "
            "후보 수와 토큰 상한은 실측 p95 1초 이하의 최대 조합으로 제한한다. 30개×800자 요구는 통과하지 못했다."
            if passed
            else "모든 자원 기준과 유의미한 TOP>=3의 양 언어 p95 1초를 통과한 조합이 없어 출시 가능한 베이스를 추천하지 않는다."
        ),
        "weights": "Original zero-shot weights; round2 is a trained reference, not an eligible zero-shot base",
        "save_quality_caveat": "Zero-shot relationship quality is weak; high binary accuracy must be compared with 74/74/76% majority baselines and four-way accuracy",
        "quality_at_recommended_condition": feasible["recall"] if passed else None,
        "synthetic_subset_caveat": "Gold is retained before negatives when reducing TOP; this measures reranking conditional on answer availability, not retrieval coverage; TOP1 accuracy is vacuous",
        "recommended_condition_build_observed_samples": sum(
            s["build_observed"] for v in feasible["speed"].values() for s in v["observations"]
        )
        if passed
        else None,
        "recommended_condition_timing_n_per_language": {
            lang: v["n"] for lang, v in feasible["speed"].items()
        }
        if passed
        else None,
    }
    report["policy"]["base_selection"] = (
        "Latest coordinator permits reduced TOP: memory/idle/paced-save gates mandatory; "
        "choose largest measured TOP>=3 with KO and EN p95<=1s, then larger cap. "
        "Original TOP30 failures remain explicit, never reclassified as passes."
    )
    report["limitations"] += [
        "BGE/Qwen intentionally early-stopped on measured resource gates; Qwen full quality and cap256 were not measured. Partial Qwen ranks are not presented as full accuracy.",
        "RAM-sweep configuration speed has only two smoke repeats; its p95 is diagnostic. Shipping-envelope repeats are5 for TOP<=5 and3 for TOP>=10.",
        "SentencePiece parity covers the locked evaluation inputs, not every possible Unicode/adversarial input; production tokenizer integration still requires native parity verification.",
        "Largest feasible TOP is largest among tested1/3/5/10/20/30, not an exhaustive search over all integers.",
        "Build-process absence at sample boundaries does not prove a quiescent PC; background CPU, thermal state and scheduler contention are uncontrolled. No causal timing claim is made.",
    ]
    # Resource columns deliberately precede accuracy, including stopped candidates.
    table = []
    for key in base.MODELS:
        r = report["models"][key]
        g = report["latency_grid"][key]
        resources = r.get("resources", {})
        delta = max(
            resources.get("resident_increase_bytes", 0),
            resources.get("post_recall_rss_increase_bytes", 0),
            resources.get("warm_rss_increase_bytes", 0),
            g.get("default_session_resources", {}).get("resident_increase_bytes", 0),
        )
        table.append(
            {
                "model": key,
                "resident_increment_MB": delta / 1e6,
                "recall30": {
                    lang: r.get("speed", {}).get("recall/" + lang) for lang in ("ko", "en")
                },
                "idle_cpu_percent_one_core": resources.get("idle", {}).get(
                    "cpu_percent_one_core_basis",
                    g.get("default_session_resources", {}).get("idle_cpu_percent_one_core"),
                ),
                "save_cpu_paced_percent_four_cores": resources.get("save_paced_one_thread", {}).get(
                    "cpu_percent_four_core_capacity"
                ),
                "save_cpu_continuous_percent_four_cores": max(
                    (
                        v["cpu_percent_four_core_capacity"]
                        for name, v in r.get("speed", {}).items()
                        if name.startswith("save/") and "cpu_percent_four_core_capacity" in v
                    ),
                    default=None,
                ),
                "download_MB": downloads[key]["download_bytes"] / 1e6,
                "recall": r.get("recall"),
                "save": r.get("save"),
                "status": "not measured: over gate"
                if key == "qwen"
                else ("stopped: over gate" if key == "bge" else "over gate"),
                "measured_context": "512 original; cap128 grid resident max if greater",
                "partial_grid": g.get("conditions", []) if key == "qwen" else None,
            }
        )
    for key, r in focused_rows.items():
        cap128top30 = next(
            c for c in r["conditions"] if c["max_tokens"] == 128 and c["candidate_count"] == 30
        )
        table.append(
            {
                "model": key + " + SentencePiece",
                "resident_increment_MB": r["resident_increment_bytes"] / 1e6,
                "recall30": cap128top30["speed"],
                "idle_cpu_percent_one_core": r["idle_cpu_percent_one_core"],
                "save_cpu_paced_percent_four_cores": r["save_paced_one_thread"][
                    "cpu_percent_four_core_capacity"
                ],
                "save_cpu_continuous_percent_four_cores": max(
                    sum(
                        s["worker_cpu_percent_physical_capacity"] * s["seconds"]
                        for s in values["observations"]
                    )
                    / sum(s["seconds"] for s in values["observations"])
                    for values in r["save"].values()
                ),
                "download_MB": (
                    downloads[key]["download_bytes"]
                    + report["tokenizer_validation"]["minilm"]["model_file_bytes"]
                )
                / 1e6,
                "runtime_package_MB": (
                    sum(
                        f["bytes"]
                        for f in downloads[key]["files"]
                        if not f["path"].replace("\\", "/").endswith("tokenizer.json")
                    )
                    + report["tokenizer_validation"]["minilm"]["model_file_bytes"]
                )
                / 1e6,
                "recall": cap128top30["recall"],
                "save": r["save_relations"],
                "status": "reduced TOP passes"
                if all(r["gate"].values()) and r["largest_useful_feasible_condition"]
                else "over gate",
                "measured_context": "128 speed; memory max across128/256 and1-thread save",
            }
        )
    report["comparison_table"] = table
    report["summary_ko"] = {
        "측정상태": "완료(중량 후보는 지시된 조기 종료)",
        "추천": report["recommendation"],
        "공식round3분할": "없음; HELD_OUT와 평가전용300쌍으로 대체",
        "금지데이터": "LongMemEval/LoCoMo 내용은 모델 선택에 사용하지 않음",
    }
    report["created_at"] = base.now()
    report["finalizer_sha256"] = base.digest(Path(__file__))
    base.write(base.OUT / "report.json", report)
    document(report)
    print({"status": report["status"], "recommendation": report["recommendation"]}, flush=True)


def document(report):
    def speed(r):
        if not r:
            return "미측정"
        return f"{r['median_seconds']:.2f}/{r['p95_seconds']:.2f}"

    def ranks(r, lang):
        m = r.get("all/" + lang)
        if not m:
            return "—"
        return "/".join(f"{100 * m[k]:.1f}" for k in ("at1", "at3", "at5"))

    def number(v):
        return "—" if v is None else f"{v:.1f}"

    rec = report["recommendation"]
    lines = [
        "## 2026-11-09 베이스 비교: 상주 메모리와 응답 시간 우선",
        "",
        "같은 cross-encoder 하나를 꺼내기와 저장에 쓴다. i5-1135G7(물리 4코어), int8, "
        "BelowNormal에서 순차 측정했다. 꺼내기 2스레드, 저장 1스레드이며 ORT intra/inter spinning은 모두 껐다. "
        "합격 기준은 상주 증가 ≤300MB, 양 언어 p95 약 1초, 대기 CPU 거의 0%, 분할 저장 CPU ≤10%(물리 4코어 전체)다. "
        "**30개×800자 조건은 전 후보 탈락**이며, 아래 축소 TOP 추천은 코디네이터의 후속 지시에 따른다.",
        "",
        "MB는 십진수다. RAM은 Python/ORT를 이미 import한 기준에서 토크나이저와 세션을 추가한 RSS 증가다. "
        "제품 코어 203MB는 전달받은 전체 메모리 수치로, 이 증분과 직접 비교하거나 더해 제품 RAM을 예측할 수 없다.",
        "",
        "| 후보·실행 경로 | 상주 증가 MB | recall30 KO / EN 중앙값·p95 초; 대기 CPU% | 저장 연속→분할 CPU% | 받은 파일 MB | recall@1/@3/@5 KO; EN % | 저장 이진 정확도(갱신/작업/빈답)% | 판정 |",
        "|---|---:|---|---:|---:|---|---|---|",
    ]
    for r in report["comparison_table"]:
        recall = r.get("recall") or {}
        save = r.get("save") or {}
        saved = (
            "/".join(
                f"{100 * save[t]['test']['accuracy']:.1f}"
                for t in ("newer_value", "same_task", "throwaway")
            )
            if save
            else "미측정"
        )
        lines.append(
            f"| {r['model']} | {r['resident_increment_MB']:.1f} | "
            f"{speed(r['recall30'].get('ko'))}; {speed(r['recall30'].get('en'))}; idle {number(r['idle_cpu_percent_one_core'])} | "
            f"{number(r['save_cpu_continuous_percent_four_cores'])}→{number(r['save_cpu_paced_percent_four_cores'])} | {r['download_MB']:.1f} | "
            f"{ranks(recall, 'ko')}; {ranks(recall, 'en')} | {saved} | {r['status']} |"
        )
    lines += [
        "",
        "원래 경로는 512토큰·batch1·arena/메모리 패턴/prepacking off다. "
        "SentencePiece 행의 속도·정확도는 128토큰·batch1·arena/prepacking on이고, RAM은 128/256토큰 및 저장까지의 최대다. "
        "round2는 학습된 참조이며 새 베이스의 zero-shot 후보가 아니다. 로컬 round2 파일 크기는 실제 네트워크 다운로드가 아니다. "
        "BGE는 `stopped: over gate`, Qwen의 전체 측정은 `not measured: over gate`다. "
        "Qwen의 전체 정확도·512토큰 프로파일·256토큰 측정은 하지 않았다. "
        "Qwen 128토큰 TOP10 등의 확보한 관측치는 report의 partial grid에 남겼다.",
        "SentencePiece 경로의 실제 연구용 다운로드는 HF tokenizer.json까지 포함한다. "
        "제품 패키지는 이 파일을 생략할 수 있으며 MiniLM은 약123.7MB다. 라이선스 고지를 별도로 포함해야 한다. "
        "BGE 영어 저장은 중단 전2회 관측만 확보했으며 반복 수를 늘리지 않았다.",
        "",
        "### 10/20/30개 × 128/256토큰 실측",
        "",
        "속도 입력은 후보마다 800자다. 표는 중앙값/p95 초이며, 토큰 상한은 질문·특수 토큰을 포함한다. "
        "정확도는 원래 HELD_OUT 짧은 turn으로, KO/EN 각24문항이다. 각 축소 TOP에 정답을 먼저 보존했으므로 "
        "후보 검색 성공률이 아닌 조건부 재정렬 정확도다. @1/@3/@5와 모든 분모·관측치·빌드 경합은 report에 있다.",
        "",
        "| 원래 HF 경로 | TOP | 토큰 | KO 중앙값/p95 | EN 중앙값/p95 | @1 KO/EN % |",
        "|---|---:|---:|---|---|---|",
    ]
    for key in ("minilm", "round2"):
        for c in report["latency_grid"][key]["conditions"]:
            lines.append(
                f"| {key} | {c['candidate_count']} | {c['max_tokens']} | "
                f"{speed(c['speed']['ko'])} | {speed(c['speed']['en'])} | "
                f"{100 * c['recall']['all/ko']['at1']:.1f}/{100 * c['recall']['all/en']['at1']:.1f} |"
            )
    lines += [
        "",
        "### 메모리 절감과 1초 조건",
        "",
        "+415MB의 큰 부분은 HF XLM-R 토크나이저의 약262MB 어휘 구조였고, 모델 세션은 약137MB를 추가했다. "
        "arena off를 유지하며 batch1/4/8, intra1/2를 바꿔도 이 어휘 비용은 남았다. "
        "원본 SentencePiece 모델로 같은 ID를 만드는 경로는 MiniLM 7,398개·round2 7,380개 입력 조합에서 불일치0건이었다. "
        "토큰화 모델과 가중치는 바꾸지 않았다. 전체 Unicode 입력에 대한 동등성 보장은 아니므로 native 도입 시 동일 입력 검증이 필요하다.",
        "",
        "| 모델 | 최저 상주 증가 MB | 최저 RAM 설정 | 축소 조건 최대 TOP/토큰 | 그 조건 KO; EN 중앙값/p95 초 | 조건부 @1/@3/@5 KO; EN % |",
        "|---|---:|---|---|---|---|",
    ]
    for key in ("minilm", "round2"):
        low = report["lowest_measured_resident_configuration"][key]
        f = report["focused_compact_runtime"][key]
        c = f["largest_useful_feasible_condition"]
        setting = f"{low['tokenizer_backend']} batch{low['batch']} intra{low['threads']} arena{'off' if low['arena_off'] else 'on'}"
        lines.append(
            f"| {key} | {low['resident_increment_bytes'] / 1e6:.1f} | {setting} | "
            + (
                f"{c['candidate_count']}/{c['max_tokens']} | {speed(c['speed']['ko'])}; {speed(c['speed']['en'])} | {ranks(c['recall'], 'ko')}; {ranks(c['recall'], 'en')} |"
                if c
                else "없음 | — | — |"
            )
        )
    lines += [
        "",
        "최저 RAM 설정과 추천 속도 설정은 다를 수 있다. 추천 경로의 전체 sweep은 report의 "
        "`focused_compact_runtime`에 있다(batch1, arena/prepacking on, 꺼내기 intra2). "
        "시험한 TOP은 1/3/5/10/20/30이며 TOP1의 100% 조건부 정확도는 자명하므로 합격 후보에서 제외했다. "
        "대기5초 후 CPU를 측정했고, 저장은 한 후보 처리 후 sleep으로 CPU 시간/초를0.36으로 제한했다. "
        "이는 평균 사용률 조절이며 후보 한 건 실행 중의 순간 CPU를10%로 제한한다는 뜻은 아니다.",
        "",
        (
            f"**3차 학습 베이스 추천: `{rec['base']}`, TOP {rec['candidate_count']}, 입력 상한 {rec['max_tokens']}토큰.** "
            "검증된 SentencePiece 경로와 int8 ONNX, batch1, 꺼내기2스레드/저장1스레드 분할 처리를 조건으로 한다. "
            "전체30개를 동기 처리하는 요구에는 이 추천을 적용할 수 없다. "
            "추천 조건은 언어별3회이며6/6개 샘플 경계에서 Rust 빌드 프로세스가 관측됐다. "
            "동일 조건의 빌드 없는 재측정은 확보하지 못했고, 다른 조건의 관측과 CPU 범위는 report에 있다."
            if rec["base"]
            else "**현재 합격한 출시 베이스 없음.** 메모리·CPU와 유의미한 TOP의 양 언어 p95 1초를 모두 만족한 조합이 없다."
        ),
        "",
        "저장 관계 300쌍은 새 도메인(seed bank/dev, apiary/test), KO·EN·혼합, 라벨4종으로 "
        "Codex CLI 생성·별도검수했고 dev/test 각150쌍이다. 이후 학습에는 넣지 않는 평가 전용이다. "
        "임계값은 dev만 사용했다. 이진 다수 클래스 기준은74/74/76%, 4분류는26%라서 이진 정확도만으로 "
        "저장 관계가 충분하다고 해석하지 않는다. 추천 경로의4분류 및 언어별 결과는 report에 있다. "
        "저장 속도는 새 단위와 기존30개를 한 번씩 점수화한 값이다. 4관계 진단은 관계 프롬프트3개라 "
        "30개당90쌍 계산이 필요하며 전체90쌍의 벽시계 시간은 별도 측정하지 않았다.",
        "",
        "공식 round3 held-out은 생성 중단으로 없다. 기존 HELD_OUT + 평가 전용 probe로 대체했다. "
        "실제800자 기록의 의미가 잘리는 데 따른 정확도는 검증하지 않았다. LongMemEval/LoCoMo 내용·정답·실패 사례는 모델 선택에 쓰지 않았다. "
        "초기512토큰 측정은 샘플별 빌드 중첩 증거가 없고, 후속 grid/sweep은 전후 build 프로세스와 CPU를 기록했다. "
        "빌드가 관측되지 않은 샘플도 조용한 PC를 뜻하지 않는다. MiniLM default512 TOP30의 초기 KO/EN 중앙값 "
        "5.50/4.57초와 후속16.26/11.40초는 시간대·경합·열상태가 통제되지 않아 단일 설정의 인과효과로 해석하지 않는다. "
        "원시 반복 수는 원래10, grid5(중량3), 작은TOP5 또는3, RAM smoke2다.",
        "",
        "상세 재현 절차·peak RAM·다운로드 해시·라이선스 증거: "
        "[report.json](../../research/runs/librarian-base-compare/report.json), "
        "[프로토콜](../../research/runs/librarian-base-compare/README.md). "
        "상업 사용 라이선스는 원본 카드의 Apache-2.0을 확인했다: "
        "[MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), "
        "[GTE](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base), "
        "[BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3), "
        "[Qwen](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). "
        "GTE/BGE 변환 카드 자체 SPDX 누락은 별도 기록했으며 원본 링크를 근거로 했다. 배포 시 적용 라이선스·고지를 보존한다.",
        "",
    ]
    path = base.ROOT / "docs/design/librarian.md"
    text = path.read_text(encoding="utf-8")
    start, end = "<!-- librarian-base-compare:start -->", "<!-- librarian-base-compare:end -->"
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    path.write_text(before + start + "\n" + "\n".join(lines) + end + after, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("stop", "sweep", "config", "focused", "finalize"))
    parser.add_argument("--model", choices=("minilm", "round2"), default="minilm")
    parser.add_argument("--backend", choices=("hf", "sentencepiece"), default="hf")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--arena-off", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.stage == "stop":
        stop()
    else:
        {"sweep": sweep, "config": config_worker, "focused": focused, "finalize": finalize}[
            args.stage
        ](args)


if __name__ == "__main__":
    main()
