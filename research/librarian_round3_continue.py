"""Sequential continuation after official A, with gates and no publication/auto-commit.

The active worker reviews final artifacts and sends worker_done; this runner never does.
No benchmark examples enter synthesis/training, and no work in native/ is modified.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import re

import librarian_gap_eval as common

ROOT = common.HERE / "runs/librarian-round3"
STATE = ROOT / "continuation.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def state(**values):
    common.write_json(STATE, {"at": time.time(), **values})


def official_a_wait_state(active):
    folder = ROOT / "step-a"
    checkpoint = folder / "run-state.json"
    calls = common.read_jsonl(folder / "calls.jsonl")
    terminal = next((row for row in reversed(calls) if row.get("status") != "started"), {})
    state(status="waiting_for_A", stage="official-A", evaluator_pid=active["pid"],
          evaluator_create_time=active.get("create_time"),
          log=str(folder / active["stdout"]), error_log=str(folder / active["stderr"]),
          checkpoint=read(checkpoint) if checkpoint.exists() else None,
          last_recorded_terminal_call={key: terminal.get(key) for key in (
              "question_id", "arm", "role", "model", "started", "status", "exit_code")})


def failure_state(error):
    previous = read(STATE) if STATE.exists() else {}
    previous.pop("at", None)
    state(**{**previous, "status": "failed", "error_class": type(error).__name__,
             "error": str(error) if isinstance(error, RuntimeError) else "see local stage log"})


def notify_coordinator(event, kind, subject, body):
    """Only enabled by this worker's explicit Orca dispatch environment; never worker_done."""
    if kind not in ("status", "escalation"):
        raise RuntimeError("AUTOMATIC_WORKER_DONE_NOT_ALLOWED")
    env_names = ("LIBRARIAN_ORCA_EXE", "LIBRARIAN_ORCA_FROM", "LIBRARIAN_ORCA_TASK", "LIBRARIAN_ORCA_DISPATCH")
    if not all(os.environ.get(name) for name in env_names):
        return
    path = ROOT / "notifications.jsonl"
    if any(row.get("event") == event and row.get("exit_code") == 0 for row in common.read_jsonl(path)):
        return
    argv = [os.environ[env_names[0]], "orchestration", "send", "--from", os.environ[env_names[1]],
            "--type", kind, "--subject", subject, "--body", body,
            "--task-id", os.environ[env_names[2]], "--dispatch-id", os.environ[env_names[3]]]
    entry = {"event": event, "kind": kind, "subject": subject, "at": time.time()}
    try:
        result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=30)
        message = re.search(r"messageId=(msg_[a-zA-Z0-9]+)", result.stdout)
        entry.update(exit_code=result.returncode, message_id=message[1] if message else None)
    except Exception as error:
        entry.update(exit_code=None, error_class=type(error).__name__)
    common.append(path, entry)


def notify_a_complete(report):
    calls = [row for path in ROOT.rglob("calls.jsonl") for row in common.read_jsonl(path)]
    total = 2 + sum(row["status"] == "started" for row in calls)
    arms = report["arms"]
    body = (f"공식 Rust core:true Step A 두 크기 500/500을 완료했습니다. "
            f"Reader gpt-6.1-sol, judge gpt-6-luna; brain_context {arms['brain_context']['correct']}/500, "
            f"hook {arms['hook']['correct']}/500; 오답 간극은 각각 "
            f"{json.dumps({arm: value['wrong_gap_counts'] for arm, value in arms.items()}, ensure_ascii=False)}. "
            f"코어 패킷 = Python 패킷: {report['parity']['both_sizes_same']}/500; "
            f"사전 점검·이전 시도를 포함한 실제 Codex 호출 {total}회이며 B 결정은 {report['step_b']}입니다. "
            "상세: research/runs/librarian-round3/step-a/report.json; 해당 gate에 따라 순차 이어가기를 진행합니다.")
    notify_coordinator("official_A_500", "status", "Step A 500/500 완료 및 B gate", body)


def stage(name, argv):
    folder = ROOT / "continuation-logs"
    folder.mkdir(parents=True, exist_ok=True)
    attempt = 1 + len(list(folder.glob(f"{name}-*.json")))
    log = folder / f"{name}-{attempt}.log"
    state(status="running", stage=name, attempt=attempt, log=str(log))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
           "RAYON_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    with log.open("w", encoding="utf-8") as output:
        child = subprocess.Popen([sys.executable, "-u", *argv], cwd=common.ROOT, env=env,
                                  stdout=output, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        while child.poll() is None:
            time.sleep(5)
    record = {"stage": name, "attempt": attempt, "exit_code": child.returncode,
              "log": str(log), "argv": argv}
    common.write_json(log.with_suffix(".json"), record)
    if child.returncode:
        raise RuntimeError(f"STAGE_FAILED:{name}:exit={child.returncode}")
    return record


def main():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    active = read(ROOT / "step-a/active-run.json")
    pid = active["pid"]
    identity = active.get("create_time")
    if identity is None:
        try:
            identity = psutil.Process(pid).create_time()
        except psutil.NoSuchProcess:
            pass
    official_a_wait_state(active)
    while True:
        report = read(ROOT / "step-a/report.json")
        try:
            alive = psutil.Process(pid).create_time() == identity
        except psutil.NoSuchProcess:
            alive = False
        if report.get("complete") and not alive:
            break
        if not alive:
            official_a_wait_state(active)
            raise RuntimeError("OFFICIAL_A_EXITED_INCOMPLETE")
        time.sleep(10)
    notify_a_complete(report)
    if report["step_b"] == "stop_gap_below_2pp":
        stage("summary", ["research/librarian_round3_report.py"])
        state(status="ready_for_worker_review", stopped_after_A=True)
        notify_coordinator("all_measurements_ready", "status", "A에서 종료: 최종 검토 대기",
                           "A의 선택 간극이 2%p 미만이어서 지시대로 B/C를 실행하지 않았습니다. summary.json이 완료 상태이며 문서·커밋·worker_done 최종 검토가 남았습니다.")
        return
    if report["step_b"] != "run_new_synthetic_only":
        raise RuntimeError("COMPLETE_A_HAS_NO_VALID_GATE_DECISION")
    # Training processes receive only the permitted aggregate gate, never A's per-question
    # IDs, packet excerpts, sessions, answers or failure examples contained in report.json.
    common.write_json(ROOT / "step-a/entry-gate.json", {
        "complete": True, "step_b": report["step_b"], "expected_questions": 500,
        "judged": {arm: value["judged"] for arm, value in report["arms"].items()},
        "selection_gap_wrong_counts": {arm: value["wrong_gap_counts"]["1_found_not_in_packet"]
                                        for arm, value in report["arms"].items()},
        "source_report_sha256": common.sha(ROOT / "step-a/report.json"),
        "contains_benchmark_questions_sessions_or_wording": False})
    for phase in ("generate", "audit", "pairs"):
        stage(f"synthetic-{phase}", ["research/librarian_round3_data.py", phase])
    train_path = common.HERE / "runs/librarian-model/round3/train.json"
    if not train_path.exists() or not read(train_path).get("complete"):
        batch = min([4] + [r["batch_after"] for r in common.read_jsonl(ROOT / "memory-restarts.jsonl")])
        while True:
            log = read(train_path) if train_path.exists() else {}
            epoch = max((e["epoch"] for e in log.get("epochs", [])), default=0)
            args = ["research/librarian_round3_train.py", "--batch", str(batch)]
            if epoch:
                args += ["--resume-epoch", str(epoch)]
            try:
                stage(f"train-batch{batch}", args)
                break
            except RuntimeError:
                current = read(STATE)
                text = Path(current["log"]).read_text(encoding="utf-8", errors="replace").lower()
                code = read(Path(current["log"]).with_suffix(".json"))["exit_code"] & 0xffffffff
                oom = code in (0xC0000017, 0xC000012D) or any(marker in text for marker in (
                    "memoryerror", "out of memory", "not enough memory", "bad_alloc",
                    "defaultcpuallocator", "paging file", "pagingfile", "alloc_cpu.cpp"))
                if not oom or batch == 1:
                    raise
                common.append(ROOT / "memory-restarts.jsonl", {"batch_before": batch,
                              "batch_after": batch // 2, "from_epoch": epoch,
                              "reason": "low-memory failure", "log": current["log"]})
                batch //= 2
    for name, argv in (
        ("export", ["research/librarian_round3_export.py"]),
        ("rust-build", ["research/librarian_research_core.py", "build"]),
        ("rust-A-parity", ["research/librarian_step_c.py", "verify-core"]),
        ("LME-top10", ["research/librarian_step_c.py", "run", "--top", "10"]),
        ("LME-top30", ["research/librarian_step_c.py", "run", "--top", "30"]),
        ("select-final-top", ["research/librarian_step_c.py", "select"]),
    ):
        if name == "export":
            path = common.HERE / "runs/librarian-model/round3-onnx/export.json"
            if path.exists():
                exported = read(path)
                if exported.get("complete") and exported["source_train_log_sha256"] == common.sha(train_path):
                    if exported["model_sha256"] != common.sha(path.parent / "model.int8.onnx"):
                        raise RuntimeError("COMPLETED_EXPORT_MODEL_CHANGED")
                    continue
        if name == "rust-build":
            path = ROOT / "core-prototype/build.json"
            if path.exists():
                built = read(path)
                if built.get("complete"):
                    if common.sha(Path(built["binary"])) != built["binary_sha256"]:
                        raise RuntimeError("COMPLETED_RESEARCH_CORE_BINARY_CHANGED")
                    continue
        stage(name, argv)
    chosen = read(ROOT / "step-c/selected-top.json")["top"]
    stage("LME-selected-hook", ["research/librarian_step_c.py", "run", "--top", str(chosen), "--arms", "hook"])
    for top in (10, 30):
        stage(f"LoCoMo-rank-top{top}", ["research/librarian_locomo_gap_eval.py", "run", "--top", str(top),
              "--out", f"research/runs/librarian-round3/step-c/locomo-top{top}"])
    stage("LoCoMo-selected-e2e", ["research/librarian_locomo_gap_eval.py", "run", "--top", str(chosen),
          "--e2e", "--out", f"research/runs/librarian-round3/step-c/locomo-top{chosen}"])
    stage("summary", ["research/librarian_round3_report.py"])
    if not read(ROOT / "summary.json").get("complete"):
        raise RuntimeError("FINAL_REQUIRED_MEASUREMENTS_INCOMPLETE")
    state(status="ready_for_worker_review", stopped_after_A=False)
    notify_coordinator("all_measurements_ready", "status", "A/B/C 측정 완료: 최종 검토 대기",
                       "요구된 A/B/C 측정과 집계가 완료되어 summary.json complete=true입니다. 모델은 연구 폴더에만 있으며 문서 수치·커밋·worker_done 최종 검토가 남았습니다.")


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        failure_state(error)
        failed = read(STATE)
        notify_coordinator(f"blocked:{failed.get('stage')}:{failed.get('log')}", "escalation",
                           "Blocked: 순차 연구 러너 미완료",
                           f"단계 {failed.get('stage')}에서 {failed.get('error')}로 중단됐으며 완료로 보고하지 않았습니다. "
                           f"상태: research/runs/librarian-round3/continuation.json; 로그: {failed.get('log')}; 오류 로그: {failed.get('error_log')}. "
                           "기존 산출물은 보존했으며 해당 실패를 검토해 재개해야 합니다.")
        raise
