"""Synthetic-only splits and large candidate pools must preserve supervision boundaries."""
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("librarian_round3_data", HERE / "librarian_round3_data.py")
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)


def test_domain_and_history_splits_are_disjoint():
    protocol = json.loads((HERE / "librarian_round3_protocol.json").read_text(encoding="utf-8"))
    specs = DATA.assignments(protocol)
    domains = {split: {s["domain"] for s in specs if s["split"] == split}
               for split in ("train", "dev", "test", "unseen", "old_heldout")}
    assert len({s["run"] for s in specs}) == len(specs) == 102
    assert domains["train"] == domains["test"]
    for split in ("dev", "unseen", "old_heldout"):
        assert not domains["train"] & domains[split]
    assert not domains["dev"] & domains["unseen"]


def test_pools_10_and_30_keep_positives_and_all_hard_negatives():
    data = {"sessions": [{"date": "2026-01-01", "turns": [
        {"role": "user", "text": f"Detail {i}"} for i in range(40)]}],
        "questions": [{"q": "Which detail?", "kind": "changed", "answers": [[0, 1]],
                       "hard_negatives": [[0, 0], [0, 2], [0, 3]]}]}
    spec = {"run": 0, "split": "train", "domain": "invented", "language": "English"}
    groups = DATA.pools_for(data, spec, set())
    assert [len(g["candidates"]) for g in groups] == [10, 30]
    for group in groups:
        by_ref = {tuple(c["ref"]): c["label"] for c in group["candidates"]}
        assert by_ref[(0, 1)] == 1
        assert all(by_ref[(0, n)] == 0 for n in (0, 2, 3))


def test_audit_exclusion_removes_question_from_both_pool_sizes():
    data = {"sessions": [{"date": "2026-01-01", "turns": []}], "questions": [
        {"q": "bad label", "kind": "direct", "answers": [[0, 0]], "hard_negatives": []}]}
    assert DATA.pools_for(data, {"run": 0}, {0}) == []


def test_incomplete_step_a_blocks_synthesis_even_if_partial_gap_is_large(tmp_path):
    report = tmp_path / "step-a.json"
    report.write_text(json.dumps({"complete": False, "step_b": "run_new_synthetic_only"}),
                      encoding="utf-8")
    args = type("Args", (), {"step_a": report})()
    try:
        DATA.gated(args)
    except RuntimeError as error:
        assert str(error) == "STEP_A_GATE_NOT_MET_NO_SYNTHESIS_OR_TRAINING"
    else:
        raise AssertionError("An incomplete benchmark must never start synthesis")


def test_complete_step_a_below_gap_threshold_blocks_synthesis(tmp_path):
    report = tmp_path / "step-a.json"
    report.write_text(json.dumps({"complete": True, "step_b": "stop_gap_below_2pp"}),
                      encoding="utf-8")
    args = type("Args", (), {"step_a": report})()
    try:
        DATA.gated(args)
    except RuntimeError as error:
        assert str(error) == "STEP_A_GATE_NOT_MET_NO_SYNTHESIS_OR_TRAINING"
    else:
        raise AssertionError("A below-threshold gap must never start synthesis")
