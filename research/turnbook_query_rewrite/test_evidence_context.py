from copy import deepcopy
import sqlite3

import pytest

from diagnostics import classify, original_excerpt, support_spans
from evidence_context import OMISSION, build_evidence_context, choose_window
from open_context_evidence import open_original
from turnbook.context_packet import build_context_pack


def turn(i, content, *, offset=0):
    return {
        "turn_id": f"t{i}", "role": "assistant", "scope": "project:example",
        "happened_at": "2026-08-25T09:00:00", "client": "codex",
        "source_path": rf"fixtures/sample.jsonl", "source_ordinal": i,
        "content": content, "span": [offset, offset + len(content)],
    }


def test_preserves_deep_evidence_from_the_same_ranked_input():
    filler = "A separate engineering thread discussed its own release logistics.\n" * 23
    support = "The Orchid bridge remained closed for construction."
    recalled = {"conversation_turns": [*[turn(i, filler) for i in range(1, 8)],
                                       turn(8, filler + support + "\n" + filler)]}
    before = deepcopy(recalled)
    product = build_context_pack(recalled, max_chars=4000)
    experiment = build_evidence_context(recalled, "What happened to the Orchid bridge?", max_chars=4000)
    assert support not in product["context"]
    assert support in experiment["context"]
    retained = experiment["items"][-1]
    assert retained["id"] == "t8"
    assert retained["truncated"] and retained["content"].startswith(OMISSION)
    assert retained["effective_at"] == "2026-08-25T09:00:00"
    assert retained["provenance"]["source_ref"] == r"fixtures/sample.jsonl:8"
    assert "Source: codex / " + retained["provenance"]["source_ref"] in experiment["context"]
    assert recalled == before
    assert build_evidence_context(recalled, "What happened to the Orchid bridge?", max_chars=4000) == experiment
    assert build_context_pack(recalled, max_chars=4000) == product


@pytest.mark.parametrize(("first", "middle", "last", "keyword"), (
    ("Before 2026-08-20, the status was pending.", "The Orchid bridge had a correction.",
     "It was not opened after 2026-08-20.", "orchid"),
    ("2026년 8월 20일 이전 기록은 개통 예정이었다.", "오키드 교량 상태를 정정했다.",
     "그날 개통하지 않았고 지금도 닫혀 있다.", "오키드"),
))
def test_keeps_dates_negation_and_correction_as_one_contiguous_excerpt(first, middle, last, keyword):
    context = "\n".join((first, middle, last))
    raw = "A background note with no overlap.\n" * 10 + context + "\nSeparate subject."
    start, end = choose_window(raw, {keyword: 1.0}, 80)
    assert raw[start:end] == context


@pytest.mark.parametrize("budget", (256, 400, 6000, 30000, 200000))
def test_respects_total_budget_and_keeps_absolute_source_references(budget):
    body = "A complete introduction starts here. " + "A complete second sentence explains it. " * 31
    recalled = {"conversation_turns": [turn(i, body) for i in range(1, 61)]}
    packet = build_evidence_context(recalled, "What did the second sentence say?", max_chars=budget)
    assert len(packet["context"]) <= budget
    assert packet["used_chars"] == len(packet["context"])
    assert packet["estimated_tokens"] == (packet["used_chars"] + 3) // 4
    assert packet["omitted_items"] + packet["selected_items"] == len(recalled["conversation_turns"])
    for item in packet["items"]:
        source = recalled["conversation_turns"][int(item["id"][1:]) - 1]
        original_excerpt(item, source, "evidence")
        assert "…[TRUNCATED]" not in item["content"]


def test_empty_recall_keeps_unknown_and_no_sources():
    packet = build_evidence_context({}, "What happened?", max_chars=256)
    assert packet["status"] == "UNKNOWN"
    assert packet["context"] == ""
    assert not packet["items"]


def test_source_locator_can_reopen_the_right_revision_with_a_shared_ordinal():
    db = sqlite3.connect(":memory:")
    try:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE conversation_turns (turn_id, source_path, source_ordinal, content_redacted)")
        db.executemany("INSERT INTO conversation_turns VALUES (?,?,?,?)", [
            ("x", r"fixtures/sample.jsonl", 8, "Older text"),
            ("y", r"fixtures/sample.jsonl", 8, "Newer text"),
        ])
        assert open_original(db, r"fixtures/sample.jsonl:8", "y") == "Newer text"
        with pytest.raises(ValueError):
            open_original(db, r"fixtures/sample.jsonl:9", "y")
    finally:
        db.close()


def test_absolute_span_scoring_keeps_primary_and_alternative_separate():
    turns = [turn(1, "Common topic only.", offset=400),
             turn(2, "Confirmed proof.", offset=800)]
    label = {"primary": "t1", "alternatives": ["t2"], "spans": {"t1": [[5, 15]], "t2": [[800, 809]]}}
    packet = build_context_pack({"conversation_turns": turns})
    graded = classify(turns, packet, label, "product")
    assert graded["primary"]["turn_only"]
    assert graded["alternative"]["span"] and graded["any"]["span"]


def test_holdout_requires_all_clues_in_one_local_passage():
    import re

    patterns = [re.compile(r"opened"), re.compile(r"only after"), re.compile(r"2026-08-25")]
    sentence = "opened only after 2026-08-25."
    assert support_spans(patterns, sentence) == [(0, len(sentence) - 1)]
    assert not support_spans(patterns, "opened only after " + "?" * 600 + "2026-08-25")
