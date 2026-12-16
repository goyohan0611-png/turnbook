"""Recover the interrupted BGE save tail, then serialize the remaining base probes."""

from __future__ import annotations

from pathlib import Path
import argparse
import gc
import subprocess
import sys
import time

import librarian_base_compare as base


def recover_bge():
    base.limits()
    base.require_gate()
    import numpy  # noqa: F401 -- imported-runtime baseline
    import onnxruntime  # noqa: F401
    import psutil
    import tokenizers  # noqa: F401

    # If a control process exited while its grid worker survived, wait for that
    # worker too; parent PID disappearance alone must not cause parallel benches.
    for other in psutil.process_iter(["pid", "name", "cmdline"]):
        command = other.info["cmdline"] or []
        if len(command) > 2 and command[1].endswith("librarian_base_grid.py"):
            if command[2] in ("worker", "small"):
                try:
                    other.wait()
                except psutil.NoSuchProcess:
                    pass
    target = base.OUT / "results/bge.json"
    result = base.read(target)
    if result["status"] == "complete":
        return
    dataset = base.read(base.OUT / "dataset.json")
    assert result["quality_dataset_sha256"] == base.digest(base.OUT / "dataset.json")
    assert len(result["recall_rows"]) == 48 and len(result["save_rows"]) == 900
    assert all(result["speed"][name]["n"] == 10 for name in ("recall/ko", "recall/en", "save/ko"))
    gc.collect()
    process = psutil.Process()
    baseline = process.memory_info().rss
    result["status"] = "running"
    result["phase"] = "recover_save_tail"
    recovery = {
        "started_at": base.now(),
        "pid": process.pid,
        "source_sha256": base.digest(Path(__file__)),
        "prior_exit": (
            "Original pipeline recorded BGE exit code 1 without traceback; original worker "
            "and driver no longer existed. Cause is unknown; not attributed to model/user/build."
        ),
        "preserved": (
            "All 48 recall questions, 900 relation scores, recall KO/EN and save KO timings"
        ),
        "baseline_runtime_fixture_and_result_rss_bytes": baseline,
        "prior_original_process_peak_unavailable": True,
    }
    result["interruption_recovery"] = recovery
    base.write(target, result)
    try:
        # A clean full-size recall warm-up makes the new process peak cover both jobs.
        engine = base.Engine("bge", 512, 1, 2, True)
        loaded = process.memory_info().rss
        fixture = dataset["speed"]["ko"]
        start = time.perf_counter()
        engine.scores([(fixture["recall"], text) for text in fixture["candidates"]])
        recovery["untimed_full_recall_warmup_wall_seconds"] = time.perf_counter() - start
        warmed = process.memory_info().rss
        del engine
        gc.collect()
        engine = base.Engine("bge", 512, 1, 1, True)
        fixture = dataset["speed"]["en"]
        pairs = [(fixture["save"], text) for text in fixture["candidates"]]
        existing = result["speed"].get("save/en", {})
        samples = existing.get("samples_seconds", [])
        cpu_samples = existing.get("cpu_seconds", [])
        assert len(samples) == len(cpu_samples)
        for _ in range(len(samples), 5):
            cpu_before = sum(process.cpu_times()[:2])
            start = time.perf_counter()
            engine.scores(pairs, "save")
            samples.append(time.perf_counter() - start)
            cpu_samples.append(sum(process.cpu_times()[:2]) - cpu_before)
            result["speed"]["save/en"] = base.timing(samples) | {
                "threads": 1,
                "cpu_seconds": cpu_samples,
                "cpu_percent_four_core_capacity": 100 * sum(cpu_samples) / sum(samples) / 4,
                "cpu_percent_total_logical_capacity": (
                    100 * sum(cpu_samples) / sum(samples) / psutil.cpu_count()
                ),
            }
            result["save_speed_progress"] = {"language": "en", "repeats": len(samples)}
            base.write(target, result)
        result["phase"] = "recover_paced_cpu"
        base.write(target, result)
        fixture = dataset["speed"]["ko"]
        cpu_before = sum(process.cpu_times()[:2])
        start = time.perf_counter()
        chunks = []
        for text in fixture["candidates"][:10]:
            chunk_start = time.perf_counter()
            before = sum(process.cpu_times()[:2])
            engine.scores([(fixture["save"], text)], "save")
            work = sum(process.cpu_times()[:2]) - before
            elapsed = time.perf_counter() - chunk_start
            chunks.append(elapsed)
            time.sleep(max(0, work / 0.36 - elapsed))
        wall = time.perf_counter() - start
        cpu = sum(process.cpu_times()[:2]) - cpu_before
        resources = result["resources"]
        resources["save_paced_one_thread"] = {
            "pairs": 10,
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "cpu_percent_four_core_capacity": 100 * cpu / wall / 4,
            "cpu_percent_total_logical_capacity": 100 * cpu / wall / psutil.cpu_count(),
            "largest_uninterruptible_pair_seconds": max(chunks),
            "estimated_wall_seconds_for_30_pairs": wall * 3,
            "method": "One pair per chunk; sleep CPU_seconds/0.36 minus elapsed; whole-process CPU",
        }
        memory = process.memory_info()
        recovery.update(
            ended_at=base.now(),
            loaded_rss_increase_bytes=loaded - baseline,
            warmed_rss_increase_bytes=warmed - baseline,
            post_save_rss_increase_bytes=memory.rss - baseline,
        )
        resources["resident_increase_bytes"] = max(
            resources["loaded_rss_increase_bytes"],
            resources["warm_rss_increase_bytes"],
            resources["post_recall_rss_increase_bytes"],
            loaded - baseline,
            warmed - baseline,
            memory.rss - baseline,
        )
        resources["post_save_rss_bytes"] = memory.rss
        resources["post_save_baseline_rss_bytes"] = baseline
        resources["post_save_rss_increase_bytes"] = max(0, memory.rss - baseline)
        result["memory"] = {
            "rss_bytes": memory.rss,
            "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss),
            "private_bytes": getattr(memory, "private", None),
            "peak_private_bytes": getattr(memory, "peak_pagefile", None),
            "scope": (
                "Fresh isolated recovery worker: full recall30 warm-up and save timing/pacing. "
                "The interrupted original worker peak was not captured."
            ),
        }
        result.update(status="complete", phase="complete", finished_at=base.now())
        base.write(target, result)
    except Exception:
        import traceback

        result.update(status="failed", traceback=traceback.format_exc())
        base.write(target, result)
        raise


def pipeline(args):
    import psutil

    base.limits()
    if (base.OUT / "heavy-early-stop.json").exists():
        raise RuntimeError("Heavy recovery retired by coordinator; use librarian_base_finish.py")
    if args.wait_pid:
        try:
            psutil.Process(args.wait_pid).wait()
        except psutil.NoSuchProcess:
            pass
    subprocess.run([sys.executable, str(Path(__file__)), "bge"], cwd=base.ROOT, check=True)
    subprocess.run(
        [
            sys.executable,
            str(base.HERE / "librarian_base_grid.py"),
            "run",
            "--models",
            "qwen",
            "--repeats",
            "3",
        ],
        cwd=base.ROOT,
        check=True,
    )
    qwen_path = base.OUT / "results/qwen.json"
    qwen = base.read(qwen_path) if qwen_path.exists() else {}
    if qwen.get("status") != "complete" or qwen.get("quality_dataset_sha256") != base.digest(
        base.OUT / "dataset.json"
    ):
        subprocess.run(
            [
                sys.executable,
                str(Path(base.__file__)),
                "worker",
                "--models",
                "qwen",
                "--low-memory",
                "--repeats",
                "5",
            ],
            cwd=base.ROOT,
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(base.HERE / "librarian_compact_tokenizer.py"),
            "benchmark",
        ],
        cwd=base.ROOT,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("pipeline", "bge"))
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    if args.stage == "bge":
        recover_bge()
    else:
        pipeline(args)
