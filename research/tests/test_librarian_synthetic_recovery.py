"""Bounded schema recovery, without models, network calls or weaker validators."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import librarian_synthetic_recovery as recovery


def setup(root):
    recovery.common.write_json(root / "protocol.json", {"frozen": True})
    recovery.common.write_json(root / "recovery-policy.json", {"maximum_actual_starts_per_role_history": 5})
    return SimpleNamespace(model="fake-model"), {"run": 0, "split": "train"}, root / "data"


def fake_calls(out, replies):
    remaining = iter(replies)
    def call(prompt, model, folder, role, run, split, **kwargs):
        row = {"question_id": run, "role": role, "arm": split, "model": model}
        recovery.common.append(out / "calls.jsonl", {**row, "status": "started"})
        reply = next(remaining)
        recovery.common.append(out / "calls.jsonl", {**row, "status": "ok"})
        return reply
    return Mock(side_effect=call)


def test_invalid_response_is_retained_rejected_and_same_prompt_retried(tmp_path):
    args, spec, out = setup(tmp_path)
    call = fake_calls(out, ["invalid", "valid"])
    def validator(reply):
        if reply != "valid":
            raise ValueError("ORIGINAL_VALIDATOR_REJECTED")
        return reply
    with patch.object(recovery.synthesis, "OUT", out), patch.object(recovery.synthesis, "call_codex", call):
        assert recovery.validated_reply("fixed prompt", "synthesis", spec, args, validator, tmp_path, 5) == "valid"
    assert call.call_count == 2
    assert all(c.args[0] == "fixed prompt" for c in call.call_args_list)
    records = recovery.common.read_jsonl(out / "response-validation.jsonl")
    assert [r["valid"] for r in records] == [False, True]
    assert Path(records[0]["response"]).read_text(encoding="utf-8") == "invalid"
    assert records[0]["validation_error"] == "ORIGINAL_VALIDATOR_REJECTED"


def test_historical_attempts_count_per_history_and_exhaustion_makes_no_call(tmp_path):
    args, spec, out = setup(tmp_path)
    for _ in range(5):
        recovery.common.append(out / "calls.jsonl", {"status": "started", "question_id": "0",
            "role": "synthesis", "arm": "train", "model": args.model})
    call = fake_calls(out, ["valid-other-history"])
    with patch.object(recovery.synthesis, "OUT", out), patch.object(recovery.synthesis, "call_codex", call):
        try:
            recovery.validated_reply("same", "synthesis", spec, args, str, tmp_path, 5)
        except RuntimeError as error:
            assert "PER_HISTORY_RESPONSE_ATTEMPT_LIMIT" in str(error)
        else:
            raise AssertionError("A phase restart cannot reset the history's call limit")
        call.assert_not_called()
        assert recovery.validated_reply("other", "synthesis", {"run": 1, "split": "train"},
            args, str, tmp_path, 5) == "valid-other-history"


def test_resume_preserves_valid_history_and_checks_original_multi_validator(tmp_path):
    args, spec, out = setup(tmp_path)
    spec.update(domain="fictional", language="English", repeat=0, sessions=10)
    kinds = ["direct", "vague", "dated", "changed", "multi", "work", "crosslang"]
    history = {**spec, "sessions": [{"date": "2026-01-01", "turns": [
        {"role": "user", "text": "fictional detail"} for _ in range(8)]} for _ in range(10)],
        "questions": [{"q": "fictional query", "kind": kinds[i % 7],
            "answers": [[0, 0], [1, 0]] if kinds[i % 7] == "multi" else [[0, 0]],
            "hard_negatives": [[0, 1], [0, 2]]} for i in range(24)]}
    path = out / "raw/0.json"
    recovery.common.write_json(path, history)
    before = path.read_bytes()
    with patch.object(recovery.synthesis, "OUT", out), \
            patch.object(recovery.synthesis, "gated", return_value=[spec]), \
            patch.object(recovery.synthesis, "call_codex", side_effect=AssertionError("NO_RECALL")):
        recovery.phase(args, "generate", tmp_path)
    assert path.read_bytes() == before
    next(q for q in history["questions"] if q["kind"] == "multi")["answers"] = [[0, 0]]
    try:
        recovery.synthesis.validate(history)
    except ValueError as error:
        assert str(error) == "MULTI_QUESTION_NEEDS_MULTIPLE_SESSIONS"
    else:
        raise AssertionError("Recovery must retain the original label validator")
