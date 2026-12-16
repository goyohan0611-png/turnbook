"""Scope/cache invariants, with no model loading and no Codex calls."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from librarian_call_cache import ExactCache, key
import librarian_gap_eval as common
import librarian_locomo_gap_eval as locomo
from librarian_step_c import selection, selected_top_for_model


def test_cache_requires_identical_prompt_and_model(tmp_path):
    cache = ExactCache(tmp_path)
    cache.add("input", "reader-model", "answer", {"test": True})
    with patch.object(common, "call_codex", side_effect=AssertionError("NETWORK_FORBIDDEN")):
        assert cache.call("input", "reader-model", tmp_path, "reader", "q", "hook") == "answer"
    assert key("input", "reader-model") != key("input ", "reader-model")
    assert key("input", "reader-model") != key("input", "judge-model")
    assert len(common.read_jsonl(tmp_path / "cache-hits.jsonl")) == 1
    assert not (tmp_path / "calls.jsonl").exists()


def test_resource_policy_ignores_builds_and_brief_checks():
    assert not common.long_worker_job("cargo.exe", "cargo build", 900)
    assert not common.long_worker_job("rustc.exe", "rustc source.rs", 900)
    assert not common.long_worker_job("python.exe", "python -m pytest tests/test_one.py", 60)
    assert common.long_worker_job("python.exe", "python -m pytest -q tests", 10)
    assert common.long_worker_job("pytest.exe", "pytest -q --ignore=tests/test_slow.py", 10)
    assert not common.long_worker_job("python.exe", "python -m pytest tests/unit", 60)
    assert not common.long_worker_job("python.exe", "python -m pytest -q tests -k one", 60)
    assert common.long_worker_job("python.exe", "python -m pytest tests", 600)
    assert common.long_worker_job("python.exe", "python research/rust_capture_check.py", 10)
    assert common.long_worker_job("python.exe", "python research/rust_write_check.py", 10)
    assert common.long_worker_job("python.exe", "python research/librarian_train.py", 10)
    assert common.long_worker_job("python.exe", "python research/embedding_job.py", 10)


def test_locomo_core_footer_maps_actual_dia_id():
    text = ("Turnbook memory:\nNow: 2026-01-01\n\n"
            "[CONVERSATION_TURN | EPISODE | global | 2025-12-01] user conversation turn\n"
            "Speaker: literal Source: locomo / fake:4\nSource: locomo / s0001:0")
    result = locomo.metadata(text, {"D1:1"}, {"s0001:0": "D1:1"}, ids=["D1:1"])
    assert result["selected_ids"] == ["D1:1"]
    assert result["answer_in_packet"]
    assert not result["answer_truncated"]


def test_locomo_core_footer_refuses_structured_id_mismatch():
    text = ("[CONVERSATION_TURN | EPISODE | global | 2025-12-01] user conversation turn\n"
            "Speaker: words…[TRUNCATED]\nSource: locomo / s0001:0")
    result = locomo.metadata(text, {"D1:1"}, {"s0001:0": "D1:1"})
    assert result["answer_truncated"]
    try:
        locomo.metadata(text, {"D1:1"}, {"s0001:0": "D1:1"}, ids=["wrong"])
    except RuntimeError as error:
        assert "STRUCTURED_IDS" in str(error)
    else:
        raise AssertionError("Cannot silently misclassify packet inclusion")


def synthetic_selection_fixture(root, scores=(1., 0.)):
    from librarian_validation_identity import validation_identity
    source = root / "export.json"
    (root / "model.int8.onnx").write_bytes(b"test-model")
    groups = [{"split": "dev", "run": 72, "domain": "new domain", "top": top,
               "qid": f"r3-72-0-top{top}"} for top in (10, 30)]
    common.write_json(root / "step-c/top-selection-policy.json", {
        "status": "confirmed", "criterion": "new_synthetic_validation",
        "validation_plan": {"run_ids": [72], "domains": ["new domain"]}})
    group_path = root / "data/groups.jsonl"
    group_path.parent.mkdir(parents=True, exist_ok=True)
    group_path.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")
    common.write_json(source, {"complete": True,
        "model_sha256": common.sha(root / "model.int8.onnx"),
        "groups_sha256": common.sha(group_path), "validation_identity": validation_identity(groups),
        "models": {"model.int8.onnx": {"validation": {
            str(top): {"first_right": score, "first_right_count": int(score), "n": 1}
            for top, score in zip((10, 30), scores)}}}})
    return source


def test_synthetic_top_selection_does_not_read_benchmark_reports(tmp_path):
    source = synthetic_selection_fixture(tmp_path)
    result = selection(tmp_path, export_path=source)
    assert result["top"] == 10
    assert not result["uses_benchmark_for_top_choice"]
    assert result["round3_int8_model_sha256"] == common.sha(tmp_path / "model.int8.onnx")
    assert result["validation_identity"]["run_ids"] == [72]
    assert selected_top_for_model(tmp_path, root=tmp_path) == 10
    synthetic_selection_fixture(tmp_path, scores=(0., 1.))
    assert selection(tmp_path, export_path=source)["top"] == 30
    synthetic_selection_fixture(tmp_path, scores=(1., 1.))
    assert selection(tmp_path, export_path=source)["top"] == 10


def test_benchmark_top_selection_forbidden_and_incomplete_validation_has_no_fallback(tmp_path):
    source = synthetic_selection_fixture(tmp_path)
    for top in (10, 30):
        common.write_json(tmp_path / f"step-c/longmemeval-top{top}/report.json",
                          {"complete": True, "arms": {"brain_context": {"correct": 500}}})
    try:
        selection(tmp_path, criterion="longmemeval_e2e_schedule", export_path=source)
    except RuntimeError as error:
        assert "BENCHMARK_TOP_SELECTION_FORBIDDEN" in str(error)
    else:
        raise AssertionError("Benchmark scores cannot choose TOP")
    value = json.loads(source.read_text(encoding="utf-8"))
    value["complete"] = False
    common.write_json(source, value)
    try:
        selection(tmp_path, export_path=source)
    except RuntimeError as error:
        assert "COMPLETE_INT8_SYNTHETIC_VALIDATION_REQUIRED" in str(error)
    else:
        raise AssertionError("Incomplete validation cannot fall back to benchmark scores")


def test_top_selection_refuses_changed_model_or_validation(tmp_path):
    source = synthetic_selection_fixture(tmp_path)
    selection(tmp_path, export_path=source)
    (tmp_path / "model.int8.onnx").write_bytes(b"changed-model")
    try:
        selected_top_for_model(tmp_path, root=tmp_path)
    except RuntimeError as error:
        assert "SAME_MODEL_REQUIRED" in str(error)
    else:
        raise AssertionError("Hook and LoCoMo must use the validated model")
    try:
        selection(tmp_path, export_path=source)
    except RuntimeError as error:
        assert "MODEL_CHANGED" in str(error)
    else:
        raise AssertionError("Changed weights require new validation")
    synthetic_selection_fixture(tmp_path)
    with (tmp_path / "data/groups.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps({"split": "train", "run": 72, "domain": "new domain"}) + "\n")
    try:
        selection(tmp_path, export_path=source)
    except RuntimeError as error:
        assert "DISJOINT" in str(error)
    else:
        raise AssertionError("Training overlap cannot select TOP")


def test_top_selection_stops_until_coordinator_criterion_is_confirmed(tmp_path):
    try:
        selection(tmp_path)
    except RuntimeError as error:
        assert "POLICY_UNCONFIRMED" in str(error)
    else:
        raise AssertionError("An unresolved experiment-selection policy cannot default silently")


def test_adversarial_is_rank_only_and_reported_separately(tmp_path):
    record = {"question_id": "locomo-0-0", "category": 5, "gold_turn_ids": ["D1:1"],
              "answer_librarian_ranks": [1], "packets": {
                  arm: {"answer_in_packet": True} for arm in ("brain_context", "hook")}}
    common.write_json(tmp_path / "packets/locomo-0-0.json", record)
    with patch.object(common, "call_codex", side_effect=AssertionError("NETWORK_FORBIDDEN")):
        locomo.report(SimpleNamespace(out=tmp_path, e2e=False), quiet=True)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert not report["complete"]
    assert report["e2e_expected"] == 0
    assert report["rank"]["hook"]["adversarial_lure_evidence"]["first_right_count"] == 1
    assert report["arms"]["brain_context"]["adversarial"]["n"] == 0
