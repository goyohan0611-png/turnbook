"""Serial, contention-attested token/TOP sweep of the synthetic-only comparison."""

from __future__ import annotations

from pathlib import Path
import argparse
import gc
import random
import subprocess
import sys
import time

import librarian_base_compare as base

BUILD_NAMES = {
    "cargo.exe",
    "rustc.exe",
    "cl.exe",
    "link.exe",
    "cmake.exe",
    "ninja.exe",
    "msbuild.exe",
    "clang.exe",
    "clang++.exe",
    "lld-link.exe",
}


def snapshot():
    import psutil

    builds = []
    for process in psutil.process_iter(["pid", "name"]):
        if (process.info["name"] or "").lower() in BUILD_NAMES:
            builds.append(process.info)
    cpu = psutil.cpu_times()
    return {
        "at": base.now(),
        "build_processes": builds,
        "cpu_total_seconds": sum(cpu),
        "cpu_idle_seconds": cpu.idle,
        "process_cpu_seconds": sum(psutil.Process().cpu_times()[:2]),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "system_available_memory_bytes": psutil.virtual_memory().available,
    }


def measured(call):
    import psutil

    before = snapshot()
    start = time.perf_counter()
    value = call()
    seconds = time.perf_counter() - start
    after = snapshot()
    total = after["cpu_total_seconds"] - before["cpu_total_seconds"]
    idle = after["cpu_idle_seconds"] - before["cpu_idle_seconds"]
    own = after["process_cpu_seconds"] - before["process_cpu_seconds"]
    return value, {
        "seconds": seconds,
        "before": before,
        "after": after,
        "system_cpu_percent": 100 * (total - idle) / total if total else None,
        "worker_cpu_percent_physical_capacity": 100 * own / seconds / psutil.cpu_count(False),
        "build_observed": bool(before["build_processes"] or after["build_processes"]),
    }


def nested_candidates(row):
    """Reranker diagnostic: always retain gold, then score-independent negatives."""
    positives = [i for i, candidate in enumerate(row["candidates"]) if candidate["label"]]
    negatives = [i for i, candidate in enumerate(row["candidates"]) if not candidate["label"]]
    random.Random("base-grid-v1/" + row["id"]).shuffle(negatives)
    ordered = positives + negatives
    return {top: sorted(ordered[:top]) for top in (1, 3, 5, 10, 20, 30)}


def subset_ranks(items, rows, top):
    rankings = []
    for item, scored in zip(items, rows, strict=True):
        assert item["id"] == scored["id"]
        indices = nested_candidates(item)[top]
        ordered = sorted(indices, key=lambda i: (-scored["scores"][i], i))
        rank = next(j + 1 for j, i in enumerate(ordered) if item["candidates"][i]["label"])
        rankings.append(
            {
                "id": item["id"],
                "source": item["source"],
                "language": item["language"],
                "rank": rank,
            }
        )
    return rankings


def worker(args):
    base.limits()
    base.require_gate()
    key = args.models[0]
    requested_repeats = args.repeats
    if key in ("bge", "qwen"):
        args.repeats = min(args.repeats, 3)
    backend = "sentencepiece" if key == "minilm_sentencepiece" else "hf"
    model_key = key.removesuffix("_sentencepiece")
    dataset = base.read(base.OUT / "dataset.json")
    import numpy  # noqa: F401 -- match runtime-imported memory baseline
    import onnxruntime  # noqa: F401
    import psutil
    import tokenizers  # noqa: F401

    gc.collect()
    baseline_rss = psutil.Process().memory_info().rss
    target = base.OUT / "grid" / (key + ".json")
    result = {
        "model": key,
        "status": "running",
        "started_at": base.now(),
        "dataset_sha256": base.digest(base.OUT / "dataset.json"),
        "script_sha256": base.digest(Path(__file__)),
        "threads": 2,
        "priority": "BelowNormal",
        "batch": 1,
        "spinning": False,
        "low_memory": False,
        "repeats": args.repeats,
        "requested_repeat_upper_bound": requested_repeats,
        "sampling_protocol": (
            "BGE/Qwen grid capped at three descriptive timing repeats; other grids five. "
            "All six conditions, both languages and all 48 quality questions retained."
        ),
        "candidate_policy": (
            "Nested score-independent subsets from the same 30 candidates; all gold retained. "
            "This measures conditional reranking quality, not upstream candidate recall."
        ),
        "contention_policy": (
            "Build process snapshots at each sample boundary plus measured system CPU. "
            "A build starting and finishing within one sample can escape snapshots."
        ),
        "conditions": [],
        "quality_scores": {},
    }
    if target.exists():
        prior = base.read(target)
        if prior.get("dataset_sha256") == result["dataset_sha256"]:
            assert prior.get("threads") == 2 and prior.get("low_memory") is False
            assert prior.get("repeats") == args.repeats
            if prior["status"] == "complete":
                return
            result = prior
            result["status"] = "running"
            result.pop("traceback", None)
    result.setdefault("attempts", []).append(
        {
            "started_at": base.now(),
            "pid": psutil.Process().pid,
            "source_sha256": base.digest(Path(__file__)),
            "retained_quality_rows": {k: len(v) for k, v in result["quality_scores"].items()},
            "note": (
                "Completed timings/scores retained; unknown interrupted-process cause not inferred"
            ),
        }
    )
    print(f"grid {key}: start/resume", flush=True)
    base.write(target, result)
    try:
        quality_cache = {}
        cache_origin = {}
        cache_hits = 0
        for maximum in (128, 256):
            engine = base.Engine(
                model_key, maximum, 1, 2, False, key == "qwen", tokenizer_backend=backend
            )
            loaded_rss = psutil.Process().memory_info().rss
            # Warm-up excluded from latency and recorded separately.
            fixture = dataset["speed"]["ko"]
            _, warm = measured(
                lambda: engine.scores([(fixture["recall"], fixture["candidates"][0])])
            )
            result.setdefault("warmups", {})[str(maximum)] = warm
            if maximum == 128 and "default_session_resources" not in result:
                warm_rss = psutil.Process().memory_info().rss
                cpu_before = sum(psutil.Process().cpu_times()[:2])
                idle_start = time.perf_counter()
                time.sleep(5)
                idle_wall = time.perf_counter() - idle_start
                idle_cpu = sum(psutil.Process().cpu_times()[:2]) - cpu_before
                idle_rss = psutil.Process().memory_info().rss
                result["default_session_resources"] = {
                    "baseline_runtime_and_fixture_rss_bytes": baseline_rss,
                    "loaded_rss_increase_bytes": loaded_rss - baseline_rss,
                    "warm_rss_increase_bytes": warm_rss - baseline_rss,
                    "idle_rss_increase_bytes": idle_rss - baseline_rss,
                    "resident_increase_bytes": max(loaded_rss, warm_rss, idle_rss) - baseline_rss,
                    "idle_seconds": idle_wall,
                    "idle_cpu_percent_one_core": 100 * idle_cpu / idle_wall,
                    "spinning": False,
                    "scope": "Fresh default session at 128 tokens before timing/quality cache",
                }
                base.write(target, result)
            for top in (10, 20, 30):
                if any(
                    c["candidate_count"] == top and c["max_tokens"] == maximum
                    for c in result["conditions"]
                ):
                    continue
                row = {"candidate_count": top, "max_tokens": maximum, "speed": {}}
                current = result.get("current_condition", {})
                if current.get("candidate_count") == top and current.get("max_tokens") == maximum:
                    row = current
                for lang in ("ko", "en"):
                    fixture = dataset["speed"][lang]
                    pairs = [(fixture["recall"], text) for text in fixture["candidates"][:top]]
                    samples = row["speed"].get(lang, {}).get("observations", [])
                    for _ in range(len(samples), args.repeats):
                        _, observation = measured(lambda: engine.scores(pairs))
                        samples.append(observation)
                        row["speed"][lang] = {
                            **base.timing([s["seconds"] for s in samples]),
                            "observations": samples,
                        }
                        # Persist completed samples without pretending this condition is done.
                        result["current_condition"] = row
                        base.write(target, result)
                        print(
                            f"grid {key}: {maximum} tokens TOP{top} {lang} repeat {len(samples)}",
                            flush=True,
                        )
                row["p95_under_one_second_both_languages"] = all(
                    row["speed"][lang]["p95_seconds"] <= 1 for lang in ("ko", "en")
                )
                row["token_cap_scope"] = (
                    "Total pair tokens, including query and special/chat tokens"
                )
                result["conditions"].append(row)
                result.pop("current_condition", None)
                base.write(target, result)
            rows = result["quality_scores"].setdefault(str(maximum), [])
            assert all(item["id"] == scored["id"] for item, scored in zip(dataset["recall"], rows))

            def quality_scores(pairs):
                nonlocal cache_hits
                values = []
                for pair in pairs:
                    if engine.qwen:
                        token_key = (tuple(engine.qwen_ids(*pair, "recall")),)
                    else:
                        encoded = engine.tok.encode(*pair)
                        token_key = (
                            tuple(encoded.ids),
                            tuple(encoded.attention_mask),
                            tuple(encoded.type_ids),
                        )
                    if token_key not in quality_cache:
                        quality_cache[token_key] = engine.scores([pair])[0]
                        cache_origin[token_key] = maximum
                    else:
                        cache_hits += 1
                        if cache_origin[token_key] != maximum and not result.get(
                            "cross_cap_cache_parity"
                        ):
                            fresh = engine.scores([pair])[0]
                            error = abs(fresh - quality_cache[token_key])
                            result["cross_cap_cache_parity"] = {
                                "absolute_error": error,
                                "max_tokens": maximum,
                                "source_cap": cache_origin[token_key],
                                "checked_pairs": 1,
                            }
                            if error != 0:
                                raise RuntimeError("TOKEN_IDENTICAL_CROSS_CAP_PARITY_FAILED")
                    values.append(quality_cache[token_key])
                return values

            for item in dataset["recall"][len(rows) :]:
                scores, observation = measured(
                    lambda: quality_scores(
                        [(item["query"], candidate["text"]) for candidate in item["candidates"]]
                    )
                )
                rows.append(
                    {
                        "id": item["id"],
                        "scores": scores,
                        "observation": observation,
                        "source": item["source"],
                        "language": item["language"],
                    }
                )
                base.write(target, result)
                print(
                    f"grid {key}: {maximum} tokens quality {len(rows)}/{len(dataset['recall'])}",
                    flush=True,
                )
            for condition in result["conditions"]:
                if condition["max_tokens"] != maximum:
                    continue
                rankings = subset_ranks(dataset["recall"], rows, condition["candidate_count"])
                condition["recall"] = base.recall_metrics(rankings)
                condition["ranks"] = rankings
            result.setdefault("token_observations", {})[str(maximum)] = {
                "minimum": min(engine.tokens_observed),
                "maximum": max(engine.tokens_observed),
                "truncation_counter": engine.truncated,
                "truncation_counter_scope": (
                    "Qwen includes cache-key tokenization; other models count actual Engine calls"
                ),
                "calls": len(engine.tokens_observed),
                "scope": "Current process attempt only; earlier retained scores may be excluded",
                "qwen_instruction_chat_tokens_included": key == "qwen",
            }
            result["quality_cache"] = {
                "unique_actual_inputs": len(quality_cache),
                "cache_hits": cache_hits,
                "scope": (
                    "Only accuracy computation: reuse token-identical inputs, including "
                    "attention mask/type IDs where applicable, with identical weights and "
                    "session settings across caps. Latency timing never uses this cache."
                ),
            }
            base.write(target, result)
            del engine
            gc.collect()
        # Matched configuration: compare with the earlier default-session MiniLM pilot.
        # It is a fresh measurement, not a causal estimate of contention's effect.
        if key == "minilm" and "default_minilm_512_30_repeat" not in result:
            engine = base.Engine(key, 512, 1, 2, False)
            engine.scores(
                [(dataset["speed"]["ko"]["recall"], dataset["speed"]["ko"]["candidates"][0])]
            )
            matched = {}
            for lang, fixture in dataset["speed"].items():
                pairs = [(fixture["recall"], text) for text in fixture["candidates"]]
                observations = [
                    measured(lambda: engine.scores(pairs))[1] for _ in range(args.repeats)
                ]
                matched[lang] = {
                    **base.timing([o["seconds"] for o in observations]),
                    "observations": observations,
                }
            result["default_minilm_512_30_repeat"] = matched
        result.update(status="complete", ended_at=base.now())
        base.write(target, result)
    except Exception:
        import traceback

        result.update(status="failed", traceback=traceback.format_exc(), ended_at=base.now())
        base.write(target, result)
        raise


def run(args):
    import psutil

    base.limits()
    if args.wait_pid:
        try:
            waiting = psutil.Process(args.wait_pid)
            waiting.wait()
        except psutil.NoSuchProcess:
            pass
    for key in args.models:
        existing = base.OUT / "grid" / (key + ".json")
        if existing.exists():
            row = base.read(existing)
            if row["status"] == "complete" and row["dataset_sha256"] == base.digest(
                base.OUT / "dataset.json"
            ):
                continue
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__)),
                "worker",
                "--models",
                key,
                "--repeats",
                str(args.repeats),
            ],
            check=True,
            cwd=base.ROOT,
        )


def small(args):
    """Find sub-ten envelopes with real timing and the saved identical-input scores."""
    base.limits()
    base.require_gate()
    key = args.models[0]
    target = base.OUT / "grid" / (key + ".json")
    result = base.read(target)
    assert result["status"] == "complete"
    assert result["dataset_sha256"] == base.digest(base.OUT / "dataset.json")
    if result.get("small_probe_status") == "complete":
        return
    dataset = base.read(base.OUT / "dataset.json")
    result["small_probe_status"] = "running"
    result["small_top_conditions"] = []
    result["small_probe_source_sha256"] = base.digest(Path(__file__))
    result["small_probe_policy"] = (
        "Three real timing repeats at TOP1/3/5, caps128/256; warm then idle5s before TOP1. "
        "Accuracy reuses the original same-cap, same-weight, same-session-option scores. "
        "Positive-conditioned subsets: retain as many gold as fit, then fixed negatives. "
        "TOP1 always contains a gold and its 100% conditional rank accuracy is vacuous; "
        "none of these metrics estimates upstream candidate availability."
    )
    base.write(target, result)
    for maximum in (128, 256):
        engine = base.Engine(
            key.removesuffix("_sentencepiece"),
            maximum,
            1,
            2,
            False,
            key == "qwen",
            tokenizer_backend="sentencepiece" if key == "minilm_sentencepiece" else "hf",
        )
        fixture = dataset["speed"]["ko"]
        engine.scores([(fixture["recall"], fixture["candidates"][0])])
        time.sleep(5)
        for top in (1, 3, 5):
            condition = {"candidate_count": top, "max_tokens": maximum, "speed": {}}
            for lang, fixture in dataset["speed"].items():
                pairs = [(fixture["recall"], text) for text in fixture["candidates"][:top]]
                samples = [
                    measured(lambda scorer=engine, items=pairs: scorer.scores(items))[1]
                    for _ in range(3)
                ]
                condition["speed"][lang] = {
                    **base.timing([s["seconds"] for s in samples]),
                    "observations": samples,
                }
            condition["p95_under_one_second_both_languages"] = all(
                condition["speed"][lang]["p95_seconds"] <= 1 for lang in ("ko", "en")
            )
            ranks = subset_ranks(dataset["recall"], result["quality_scores"][str(maximum)], top)
            condition["recall"] = base.recall_metrics(ranks)
            condition["ranks"] = ranks
            result["small_top_conditions"].append(condition)
            base.write(target, result)
        del engine
        gc.collect()
    result["small_probe_status"] = "complete"
    base.write(target, result)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("run", "worker", "small"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(base.MODELS) + ["minilm_sentencepiece"],
        default=list(base.MODELS),
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    {"run": run, "worker": worker, "small": small}[args.stage](args)


if __name__ == "__main__":
    main()
