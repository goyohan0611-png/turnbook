"""Background execution may notify its explicit coordinator, never finish the worker."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import librarian_round3_continue as runner

KEYS = ("LIBRARIAN_ORCA_EXE", "LIBRARIAN_ORCA_FROM", "LIBRARIAN_ORCA_TASK", "LIBRARIAN_ORCA_DISPATCH")


def test_notifications_require_explicit_dispatch_and_cannot_finish_worker():
    with patch.dict(os.environ, {key: "" for key in KEYS}), patch.object(runner.subprocess, "run") as send:
        runner.notify_coordinator("a", "status", "test", "test")
        send.assert_not_called()
        try:
            runner.notify_coordinator("a", "worker_done", "test", "test")
        except RuntimeError as error:
            assert "WORKER_DONE_NOT_ALLOWED" in str(error)
        else:
            raise AssertionError("Only the reviewing worker may send worker_done")


def test_successful_stage_notification_is_deduplicated_and_errors_are_not_logged(tmp_path):
    response = SimpleNamespace(returncode=0, stdout="messageId=msg_test123\n", stderr="PRIVATE_MUST_NOT_PERSIST")
    send = Mock(return_value=response)
    with patch.dict(os.environ, {key: "test" for key in KEYS}), patch.object(runner, "ROOT", tmp_path), \
            patch.object(runner.subprocess, "run", send):
        runner.notify_coordinator("official_A_500", "status", "test", "500/500")
        runner.notify_coordinator("official_A_500", "status", "test", "500/500")
    assert send.call_count == 1
    log = (tmp_path / "notifications.jsonl").read_text(encoding="utf-8")
    assert "msg_test123" in log
    assert "PRIVATE_MUST_NOT_PERSIST" not in log


def test_official_a_failure_keeps_checkpoint_identity_and_error_log(tmp_path):
    state = tmp_path / "continuation.json"
    folder = tmp_path / "step-a"
    runner.common.write_json(folder / "run-state.json", {
        "status": "running_core", "position": 50, "question_id": "q50"})
    runner.common.append(folder / "calls.jsonl", {
        "question_id": "q50", "arm": "brain_context", "role": "judge",
        "model": "gpt-6-luna", "status": "failed", "exit_code": 3221225786})
    active = {"pid": 123, "create_time": 456., "stdout": "run-v8.log", "stderr": "errors-v8.log"}
    with patch.object(runner, "ROOT", tmp_path), patch.object(runner, "STATE", state):
        runner.official_a_wait_state(active)
        runner.failure_state(RuntimeError("OFFICIAL_A_EXITED_INCOMPLETE"))
    result = runner.read(state)
    assert result["status"] == "failed"
    assert result["stage"] == "official-A"
    assert result["error_log"] == str(folder / "errors-v8.log")
    assert result["checkpoint"]["position"] == 50
    assert result["evaluator_create_time"] == 456.
    assert result["last_recorded_terminal_call"]["exit_code"] == 3221225786
