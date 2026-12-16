"""Isolated service RAM measurement on fresh synthetic input; no external E2E."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import librarian_gap_eval as common


def service_ram(root, model, authorization):
    import psutil
    import librarian_core_gap_eval as harness
    home = root / "ram-service-home"
    home.mkdir(exist_ok=True)
    common.write_json(home / "config.json", {"core": True, "librarian": True})
    binary = common.ROOT / authorization["service_probe_binary"]
    if common.sha(binary) != authorization["service_probe_binary_sha256"]:
        raise RuntimeError("FIXED_SERVICE_PROBE_BINARY_CHANGED")
    os.environ.update(TURNBOOK_HOME=str(home), TURNBOOK_CONFIG=str(home / "config.json"),
                      TURNBOOK_DB=str(home / "brain.sqlite"), TURNBOOK_NATIVE_DIR=str(binary.parent),
                      TURNBOOK_MODEL="gemma", TURNBOOK_LIBRARIAN_WAIT="1.5")
    os.environ["PATH"] = str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"]
    process = psutil.Process()
    samples = []
    ended = threading.Event()
    phase = ["cold_start"]

    def sample():
        while not ended.is_set():
            rows = []
            for child in [process, *process.children(recursive=True)]:
                try:
                    memory = child.memory_full_info()
                    rows.append({"pid": child.pid, "name": child.name(), "rss": memory.rss,
                                 "private": getattr(memory, "private", 0)})
                except psutil.Error:
                    pass
            samples.append({"phase": phase[0], "rss_sum": sum(r["rss"] for r in rows),
                            "private_sum": sum(r["private"] for r in rows), "processes": rows})
            ended.wait(.1)

    observer = threading.Thread(target=sample, daemon=True)
    observer.start()
    original_popen = subprocess.Popen

    def own_home_popen(*args, **kwargs):
        kwargs["cwd"] = str(home)
        return original_popen(*args, **kwargs)

    try:
        groups = [g for g in common.read_jsonl(root / "data/groups.jsonl") if g["split"] == "dev"]
        group = next(g for g in groups if g["top"] == 10)
        with patch.object(subprocess, "Popen", own_home_popen), harness.live_core(
                home / "brain.sqlite", SimpleNamespace(model=model), home) as live:
            worker = psutil.Process(live.process.pid)
            phase[0] = "embedder_load_and_query"
            embedded = live.ask(op="embed", texts=[group["query"]], query=True, timeout=180)
            vectors = embedded.get("vectors")
            if not isinstance(vectors, list) or len(vectors) != 1 or not vectors[0]:
                raise RuntimeError("SERVICE_EMBEDDER_PROBE_FAILED")
            for top in (10, 30):
                phase[0] = f"model_load_and_rank_top{top}"
                group = next(g for g in groups if g["top"] == top)
                result = live.ask(op="rank", question=group["query"],
                                  texts=[c["text"] for c in group["candidates"]], timeout=180)
                if not isinstance(result.get("scores"), list) or len(result["scores"]) != top:
                    raise RuntimeError("SERVICE_RANK_PROBE_DID_NOT_LOAD_LIBRARIAN")
            binding = {"pid": worker.pid, "create_time": worker.create_time(),
                       "affinity": worker.cpu_affinity() if hasattr(worker, "cpu_affinity") else None,
                       "priority": str(worker.nice())}
            phase[0] = "idle_after_rank"
            time.sleep(2)
    finally:
        ended.set()
        observer.join(timeout=2)
    idle = [s for s in samples if s["phase"] == "idle_after_rank"]
    peak = max(samples, key=lambda s: s["rss_sum"])
    common.write_json(root / "ram-service.json", {
        "scope": "fixed Rust core + isolated Python client and descendants; embedder and new librarian enabled; no other app fronts",
        "method": "100ms sampled summed WorkingSet/RSS and private bytes; shared pages may double-count; sampled peak can miss shorter transients",
        "model_sha256": common.sha(model / "model.int8.onnx"),
        "embedding_dimensions": len(vectors[0]),
        "binary_sha256": common.sha(binary), "binding": binding,
        "sampled_peak": peak, "idle_last": idle[-1] if idle else None,
        "sample_count": len(samples),
        "resident_goal_bytes": [200 * 1048576, 300 * 1048576],
        "peak_goal_bytes": 500 * 1048576,
        "observed_idle_exceeds_300MiB": bool(idle and idle[-1]["rss_sum"] > 300 * 1048576),
        "observed_peak_exceeds_500MiB": peak["rss_sum"] > 500 * 1048576,
        "full_product_background_service_measured": False,
        "deployment_total_ram_budget_passed": False,
        "limitation": "This service probe is a measured subset, not proof that the entire product fits the deployment budget"})
