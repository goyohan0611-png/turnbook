"""Sequential synthetic-only training pipeline after the user's explicit scope switch.

This controller has no external-evaluation, old-controller, build, publication or worker_done
stage. A reviewing worker commits and reports after inspecting the real measurements.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import librarian_gap_eval as common
from librarian_training_entry import ENTRY, authorized, read
import librarian_round3_continue as notifications


def state(root, **values):
    common.write_json(root / "pipeline-state.json", {"at": time.time(), **values})


def notify(root, event, kind, subject, body):
    notifications.ROOT = root
    notifications.notify_coordinator(event, kind, subject, body)


def cost(authorization):
    from collections import Counter
    counts, usage = Counter(), Counter()
    for folder in authorization["call_accounting_roots"]:
        for path in (common.ROOT / folder).rglob("calls.jsonl"):
            for row in common.read_jsonl(path):
                counts[row["status"]] += 1
                if row["status"] == "ok":
                    usage.update({k: v for k, v in row.get("usage", {}).items() if isinstance(v, int)})
    return {"actual_attempts_including_preflight": counts["started"] + authorization["preflight_calls"],
            "successful_including_preflight": counts["ok"] + authorization["preflight_calls"],
            "failed": counts["failed"], "timeouts": counts["timeout"],
            "started_without_terminal": counts["started"] - counts["ok"] - counts["failed"] - counts["timeout"],
            "prior_calls_interrupted_by_explicit_user_stop": authorization["prior_interrupted_call_count"],
            "interrupted_calls_note": "Preserved starts without terminal records are separately attested by the user-stop ledger; provider billing/remote completion is unknown",
            "usage_from_successful_calls_only": dict(usage),
            "preflight_usage_unavailable": True, "currency_cost": None,
            "call_limit": authorization["codex_call_limit_including_prior_attempts"]}


def stage(root, entry, phase, extra=()):
    import psutil
    folder = root / "logs"
    folder.mkdir(exist_ok=True)
    attempt = len(list(folder.glob(f"{phase}-*.json"))) + 1
    path = folder / f"{phase}-{attempt}.log"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
           "RAYON_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    argv = [sys.executable, "-u", str(HERE / "librarian_training_entry.py"), phase,
            "--entry", str(entry), *extra]
    sources = {name: common.sha(HERE / name) for name in (
        "librarian_training_entry.py", "librarian_synthetic_recovery.py",
        "librarian_round3_data.py", "librarian_round3_train.py", "librarian_round3_export.py")}
    with path.open("w", encoding="utf-8") as output:
        child = subprocess.Popen(argv, cwd=common.ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                                 getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        worker = psutil.Process(child.pid)
        state(root, status="running", phase=phase, attempt=attempt, log=str(path),
              child_pid=child.pid, child_create_time=worker.create_time(),
              priority=str(worker.nice()), batch_args=list(extra), source_sha256_at_launch=sources)
        peak_rss = peak_private = samples = 0
        while child.poll() is None:
            rss = private = 0
            try:
                processes = [worker, *worker.children(recursive=True)]
            except psutil.Error:
                processes = []
            for process in processes:
                try:
                    memory = process.memory_full_info()
                    rss += memory.rss
                    private += getattr(memory, "private", 0)
                except psutil.Error:
                    pass
            peak_rss, peak_private = max(peak_rss, rss), max(peak_private, private)
            samples += 1
            time.sleep(1)
    result = {"phase": phase, "attempt": attempt, "exit_code": child.returncode,
              "log": str(path), "child_pid": child.pid,
              "entry_source_sha256": sources["librarian_training_entry.py"],
              "source_sha256_at_launch": sources,
              "authorization_sha256": common.sha(entry), "batch_args": list(extra),
              "sampled_peak_process_tree_rss": peak_rss,
              "sampled_peak_process_tree_private": peak_private, "samples_1s": samples,
              "memory_scope": "phase child and descendants only; sum may double-count shared pages"}
    common.write_json(path.with_suffix(".json"), result)
    return result


def low_memory(result):
    code = result["exit_code"] & 0xffffffff
    text = Path(result["log"]).read_text(encoding="utf-8", errors="replace").lower()
    return code in (0xC0000017, 0xC000012D) or any(word in text for word in (
        "memoryerror", "out of memory", "not enough memory", "bad_alloc", "defaultcpuallocator",
        "paging file", "pagingfile", "alloc_cpu.cpp"))


def summary(root, authorization, entry):
    model = common.ROOT / authorization["model_output"]
    onnx = common.ROOT / authorization["onnx_output"]
    result = {"complete": True, "scope": "small synthetic-only reranker fine-tuning and int8 export",
        "training_authorization_sha256": common.sha(entry),
        "evaluation_A": {"complete": False, "stopped_by_explicit_user_change": True,
                         "gate_claimed_satisfied": False, "stop": read(root / "evaluation-stop.json")},
        "external_e2e_rerun": False, "retriever_trained": False, "input_organization_trained": False,
        "data": read(root / "data/report.json"), "training": read(model / "train.json"),
        "export": read(onnx / "export.json"),
        "synthetic_top_selection": read(root / "step-c/selected-top.json"),
        "ram_model": read(root / "ram-model.json"), "ram_service": read(root / "ram-service.json"),
        "followup_contracts": read(root / "followup-contracts/report.json"),
        "cost": cost(authorization),
        "model_files": {p.name: {"sha256": common.sha(p), "bytes": p.stat().st_size}
                        for p in onnx.iterdir() if p.name in ("model.int8.onnx", "tokenizer.json")},
        "phase_resources": [read(p) for p in sorted((root / "logs").glob("*.json"))],
        "published": False, "deployment_ram_budget_achieved": False}
    if not result["training"]["complete"] or not result["export"]["complete"]:
        raise RuntimeError("TRAINING_OR_EXPORT_INCOMPLETE")
    common.write_json(root / "summary.json", result)
    return result


def run(entry):
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    authorization, root = authorized(entry)
    train_log = common.ROOT / authorization["model_output"] / "train.json"
    export_log = common.ROOT / authorization["onnx_output"] / "export.json"
    for phase in ("generate", "audit", "pairs", "contracts", "train", "export", "select", "ram-model", "ram-service"):
        if phase == "train" and train_log.exists() and read(train_log).get("complete"):
            continue
        if phase == "export" and export_log.exists() and read(export_log).get("complete"):
            previous = read(export_log)
            if previous["source_train_log_sha256"] != common.sha(train_log):
                raise RuntimeError("EXISTING_EXPORT_TRAINING_PROVENANCE_MISMATCH")
            continue
        batch = 4
        while True:
            extra = []
            if phase in ("train", "export", "ram-model"):
                extra = ["--batch", str(batch)]
            if phase == "train" and train_log.exists():
                epoch = max((e["epoch"] for e in read(train_log).get("epochs", [])), default=0)
                if epoch:
                    extra += ["--resume-epoch", str(epoch)]
            result = stage(root, entry, phase, extra)
            if result["exit_code"] == 0:
                break
            if phase in ("train", "export", "ram-model") and low_memory(result) and batch > 1:
                common.append(root / "memory-restarts.jsonl", {"phase": phase,
                    "batch_before": batch, "batch_after": batch // 2, "log": result["log"]})
                batch //= 2
                continue
            # Data schema retries are now bounded per history and role inside the entry;
            # never reset those counters by restarting an entire phase.
            raise RuntimeError(f"TRAINING_PHASE_FAILED:{phase}:exit={result['exit_code']}:log={result['log']}")
    result = summary(root, authorization, entry)
    state(root, status="ready_for_worker_review", summary=str(root / "summary.json"))
    notify(root, "training_measurements_ready", "status", "소형 reranker 학습·int8 합성 검증 완료: 최종 검토 대기",
           f"별도 승인에 따른 학습·export·새 합성 dev TOP선택·RAM 실측이 끝났습니다. 외부 E2E는 실행하지 않았고 A는 미완료로 보존했습니다. 실제 Codex {result['cost']['actual_attempts_including_preflight']}회; 검토 대상: {root / 'summary.json'}. 문서·커밋·worker_done은 worker 검토가 남았습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", type=Path, default=ENTRY)
    args = parser.parse_args()
    try:
        run(args.entry)
    except BaseException as error:
        root = args.entry.resolve().parent
        prior = read(root / "pipeline-state.json") if (root / "pipeline-state.json").exists() else {}
        state(root, **{**{k: v for k, v in prior.items() if k != "at"}, "status": "failed",
                      "error_class": type(error).__name__,
                      "error": str(error) if isinstance(error, RuntimeError) else "see phase log"})
        notify(root, f"training_blocked:{prior.get('phase')}:{prior.get('log')}", "escalation",
               "Blocked: 합성-only 소형 사서 학습 미완료",
               f"학습 파이프라인이 {type(error).__name__}으로 중단됐고 완료로 보고하지 않습니다. 기존 유효 산출물과 호출 로그를 보존했습니다. 상태/로그: {root / 'pipeline-state.json'}, {prior.get('log')}.")
        raise


if __name__ == "__main__":
    main()
