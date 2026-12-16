"""Wake the dispatched worker through its coordinator when the API-free job exits.

This only waits on the owned process handle; it runs no evaluation or helper agent.
It never sends worker_done: reader/judge work must still be completed by the worker.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import subprocess
import sys

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--process", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--orca", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--dispatch", required=True)
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    try:
        job = psutil.Process(args.process)
        if job.name().lower() != "python.exe":
            raise RuntimeError("EXPECTED_OWNED_PYTHON_PROCESS")
        job.wait()
    except psutil.NoSuchProcess:
        pass
    # An operator/model-unavailable stop is handled by the active worker, not by this waiter.
    if (args.out / "STOP").exists() or (args.out / "HOLD").exists():
        return
    state = json.loads((args.out / "run-state.json").read_text("utf-8"))
    if state.get("status") == "retrieval_complete" and state.get("packets") == 500:
        if args.key_file is not None:
            # Only the measuring child reads this explicit file and sets its own
            # OPENAI_API_KEY. This waiter never reads, copies or exports the key.
            with (
                (args.out / "answer-run.log").open("a", encoding="utf-8") as out,
                (args.out / "answer-errors.log").open("a", encoding="utf-8") as err,
            ):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).with_name("librarian_full500_answer.py")),
                        "answer",
                        "--out",
                        str(args.out),
                        "--key-file",
                        str(args.key_file),
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    stdout=out,
                    stderr=err,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
                )
            report = json.loads((args.out / "answer-report.json").read_text("utf-8"))
            if result.returncode or not report.get("complete"):
                state = {
                    "status": "reader_or_judge_stopped",
                    "exit_code": result.returncode,
                    "judged": report["by_type"]["ALL"]["judged"],
                    "evidence": "answer-report.json, answer-errors.log, calls.jsonl",
                }
            else:
                state = {
                    "status": "measurement_complete",
                    "packets": 500,
                    "primary_correct": report["by_type"]["ALL"]["correct"],
                    "secondary_available": report["secondary_available"],
                }
        else:
            state = {**state, "reader_key_instruction_pending": True}
    if state.get("status") in ("measurement_complete", "retrieval_complete"):
        question = (
            "후보 평가 프로세스가 완료됐습니다: "
            + json.dumps(state, ensure_ascii=False)
            + ". 보고서·docs 정리와 비밀 prefix 검사 후 범위 한정 커밋, worker_done을 "
            "마무리하도록 이 워커를 재개해 주세요. 키는 측정 프로세스만 읽었습니다."
        )
        command = [
            args.orca,
            "orchestration",
            "ask",
            "--from",
            args.session,
            "--question",
            question,
        ]
    else:
        body = "API 없는 측정 프로세스가 중단됐습니다: " + json.dumps(state, ensure_ascii=False)
        body += ". run-state.json과 equivalence diff를 확인하도록 워커 재개가 필요합니다."
        command = [
            args.orca,
            "orchestration",
            "send",
            "--from",
            args.session,
            "--type",
            "escalation",
            "--subject",
            "Blocked: 평가 프로세스 중단",
            "--body",
            body,
            "--task-id",
            args.task,
            "--dispatch-id",
            args.dispatch,
        ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    receipt = {
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "process_state": state,
    }
    (args.out / "completion-notification.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if completed.returncode:
        raise RuntimeError("ORCA_COMPLETION_NOTIFICATION_FAILED")


if __name__ == "__main__":
    main()
