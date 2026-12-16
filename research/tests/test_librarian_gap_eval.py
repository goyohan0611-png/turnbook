"""Attribution must distinguish selection failures from reader failures and abstention."""
import importlib.util
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "librarian_gap_eval", Path(__file__).resolve().parents[1] / "librarian_gap_eval.py")
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def record(ranks, abstention=False):
    return {"abstention": abstention, "gold_turn_ids": [] if abstention else ["s0000::1"],
            "answer_search_ranks": ranks}


def test_answer_at_rank_30_outside_packet_is_selection_gap():
    assert EVAL.gap_category(record([30]), {"answer_in_packet": False}) == \
        "1_found_not_in_packet"


def test_answer_in_packet_is_reader_gap():
    assert EVAL.gap_category(record([2, 25]), {"answer_in_packet": True}) == \
        "2_in_packet_wrong"


def test_answer_outside_search_30_is_retrieval_gap():
    assert EVAL.gap_category(record([]), {"answer_in_packet": False}) == \
        "3_not_found_first30"


def test_abstention_is_not_falsely_called_retrieval_gap():
    assert EVAL.gap_category(record([], True), {"answer_in_packet": False}) == \
        "abstention_or_unmarked"


def test_report_does_not_open_gate_for_partial_evaluation(tmp_path):
    args = type("Args", (), {"out": tmp_path})()
    EVAL.write_json(tmp_path / "packets" / "q.json", {
        **record([30]), "question_id": "q", "answer_search_rank": 30,
        "librarian_attempts": 2, "librarian_scored": 2,
        "packets": {arm: {"answer_in_packet": False, "all_answer_turns_in_packet": False,
                           "answer_truncated": False} for arm in ("brain_context", "hook")}})
    for arm in ("brain_context", "hook"):
        EVAL.append(tmp_path / "judged.jsonl", {"question_id": "q", "arm": arm,
                                                "label": False})
    result = EVAL.report(args, quiet=True)
    assert result["complete"] is False
    assert result["step_b"] == "pending_complete_A"
    assert result["arms"]["hook"]["wrong_gap_percentage_points_of_500"] == {
        "1_found_not_in_packet": 0.2}
