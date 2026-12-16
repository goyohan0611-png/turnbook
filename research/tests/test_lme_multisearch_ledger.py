"""No network, no secret access, no ONNX. Synthetic reader/judge/extractor only."""

from __future__ import annotations

from pathlib import Path
import copy
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lme_multisearch_ledger import digest, jl, write
import lme_multisearch_ledger_runtime as rt

Q = {
    "question_id": "synthetic",
    "question": "What did I mention?",
    "question_date": "2023/05/30 (Tue) 12:00",
    "question_type": "single-session-user",
    "answer": "GOLD_NOT_FOR_READER",
}
PACKET = [
    {
        "session_id": "s",
        "session_date": "2023-05-20",
        "speaker": "user",
        "text": "Synthetic evidence only.",
    }
]
SESSION = {
    "session_id": "s",
    "session_date": "2023/05/20 (Sat) 12:00",
    "turns": [
        {"id": "s::0", "role": "user", "content": "I began a synthetic activity today."},
        {"id": "s::1", "role": "assistant", "content": "A synthetic suggestion."},
    ],
}
ROW = {
    "date": "2023-05-20",
    "subject": "user",
    "attribute": "started",
    "value": "synthetic activity",
    "source_turn_id": "s::0",
}


def answer_raw(text='{"answer":"synthetic answer","abstained":false}'):
    return {
        "status": "completed",
        "model": "mock-gpt-5-mini",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


def tool_raw(query="synthetic followup"):
    return {
        "output": [
            {
                "type": "function_call",
                "name": "search_memory",
                "arguments": json.dumps({"query": query}),
                "call_id": "synthetic-call",
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }


@pytest.fixture(scope="module")
def protocol():
    return rt.Protocol()


def test_frozen_baseline_requests_are_exact(protocol):
    # Public frozen prompt code is exercised on synthetic input; historical
    # per-question requests are deliberately not copied into this release.
    body = protocol.reader(Q, PACKET)
    assert "GOLD_NOT_FOR_READER" not in json.dumps(body)
    assert body["max_output_tokens"] == 1024
    assert body["reasoning"] == {"effort": "low"}
    assert protocol.judge(Q, "synthetic")["model"] == rt.JUDGE


@pytest.mark.parametrize("extra_searches", [0, 1, 2])
def test_adaptive_search_and_token_accounting(protocol, extra_searches):
    calls, searches = [], []
    original = copy.deepcopy(PACKET)

    def respond(body):
        calls.append(body)
        return tool_raw() if len(calls) <= extra_searches else answer_raw()

    def search(query):
        searches.append(query)
        return PACKET

    result = rt.run_question(protocol, Q, PACKET, respond, search, multisearch=True)
    assert result["status"] == "ok"
    assert len(searches) == extra_searches
    assert result["number_of_searches"] == extra_searches + 1
    assert result["total_packet_tokens"] == (extra_searches + 1) * rt.tokens(PACKET)
    assert PACKET == original
    if extra_searches == 2:
        assert calls[-1]["tool_choice"] == "none"


def test_final_round_cannot_request_a_third_extra_search(protocol):
    searches = []
    with pytest.raises(ValueError, match="SEARCH_LIMIT"):
        rt.run_question(
            protocol,
            Q,
            PACKET,
            lambda body: tool_raw(),
            lambda q: searches.append(q) or PACKET,
            multisearch=True,
        )
    assert len(searches) == 2


def test_invalid_search_query_never_reaches_product(protocol):
    with pytest.raises(ValueError, match="INVALID_SEARCH"):
        rt.run_question(
            protocol,
            Q,
            PACKET,
            lambda body: tool_raw(42),
            lambda q: pytest.fail("must not search"),
            multisearch=True,
        )


def test_missing_answer_remains_a_failure(protocol):
    result = rt.run_question(
        protocol, Q, PACKET, lambda body: {"status": "incomplete", "output": []}
    )
    assert result["status"] == "parse_failure"
    assert result["answer"] is None
    assert result["number_of_searches"] == 1


def test_ledger_rows_have_source_validation_and_safe_table(protocol):
    rows = rt.validate_rows(SESSION, {"rows": [ROW]})
    assert rows[0]["session_date"] == SESSION["session_date"]
    for source in ["s::1", "invented::2"]:
        with pytest.raises(ValueError, match="INVALID_LEDGER_SOURCE"):
            rt.validate_rows(SESSION, {"rows": [{**ROW, "source_turn_id": source}]})
    with pytest.raises(ValueError):
        rt.validate_rows(SESSION, {"rows": [{**ROW, "date": "last Friday"}]})
    tricky = [{**rows[0], "value": "a|b\nsecond line"}]
    table = rt.ledger_table(tricky)
    assert table.startswith(rt.LEDGER_LABEL)
    assert len(table.splitlines()) == 3
    bodies = []
    result = rt.run_question(
        protocol, Q, PACKET, lambda b: bodies.append(b) or answer_raw(), rows=tricky
    )
    assert result["added_ledger_tokens"] > 0
    user = json.loads(bodies[0]["input"][1]["content"])
    assert user["evidence_passages"] == PACKET
    assert rt.LEDGER_LABEL in user["event_ledger_table"]


def test_top40_uses_embeddings_and_only_own_rows():
    class Embedder:
        def embed(self, texts):
            return [[1.0, i / 100] for i in range(len(texts))]

        def embed_query(self, text):
            assert text == "synthetic query"
            return [1.0, 0.0]

    rows = [{**ROW, "value": str(i)} for i in range(45)]
    found = rt.retrieve_rows("synthetic query", rows, Embedder())
    assert len(found) == 40
    assert [r["value"] for r in found] == [str(i) for i in range(40)]


def test_disabled_api_does_not_read_a_secret_or_send(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("network must be disabled")

    monkeypatch.setattr(rt, "urlopen", forbidden)
    api = rt.CachedAPI(tmp_path)
    with pytest.raises(RuntimeError, match="PAID_CALLS_DISABLED"):
        api.call({"model": rt.READER, "input": [], "max_output_tokens": 1024})
    with pytest.raises(RuntimeError, match="NETWORK_DISABLED"):
        api.http("GET", "/v1/models")
    assert not api.journal.exists()


def test_exact_request_cache_and_no_prompt_in_cost_log(tmp_path):
    seen = []

    def transport(method, path, body, content_type):
        seen.append(body)
        return answer_raw()

    body = {
        "model": rt.READER,
        "input": [{"role": "user", "content": "synthetic private source"}],
        "max_output_tokens": 1024,
    }
    api = rt.CachedAPI(tmp_path, allow_paid=True, transport=transport)
    first = api.call(body)
    spent = api.spent()
    assert api.call(body) == first
    assert len(seen) == 1 and api.spent() == spent > 0
    assert "synthetic private source" not in api.journal.read_text()
    # Cache-only resume is permitted with network authorization switched off.
    assert rt.CachedAPI(tmp_path).call(body) == first
    assert len(seen) == 1


def test_budget_rejection_precedes_transport(tmp_path):
    api = rt.CachedAPI(
        tmp_path, allow_paid=True, cap=0, transport=lambda *args: pytest.fail("over budget")
    )
    with pytest.raises(rt.BudgetExceeded):
        api.call({"model": rt.READER, "input": [], "max_output_tokens": 1024})


def test_ambiguous_timeout_stays_reserved_and_is_not_retried(tmp_path):
    calls = []

    def timeout(*args):
        calls.append(1)
        raise TimeoutError("synthetic timeout")

    api = rt.CachedAPI(tmp_path, allow_paid=True, transport=timeout)
    body = {"model": rt.READER, "input": [], "max_output_tokens": 1024}
    with pytest.raises(TimeoutError):
        api.call(body)
    assert api.spent() > 0
    with pytest.raises(RuntimeError, match="AMBIGUOUS_PRIOR_CALL"):
        api.call(body)
    assert len(calls) == 1


def test_mock_batch_roundtrip_is_resumable_and_hash_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "LOCAL", tmp_path)
    h = digest(SESSION)
    write(tmp_path / "ledger-sessions.json", {h: SESSION})
    monkeypatch.setattr(
        rt, "cost_plan", lambda: {"total_batch_estimate_usd": 1, "total_standard_estimate_usd": 2}
    )
    calls = []
    result = answer_raw(json.dumps({"rows": [ROW]}))

    def http(self, method, path, body=None, content_type="application/json"):
        assert self.allow_paid
        calls.append((method, path))
        if path == "/v1/files":
            assert isinstance(body, bytes) and b'filename="extraction.jsonl"' in body
            return {"id": "mock-input"}
        if path == "/v1/batches":
            return {"id": "mock-batch"}
        if path == "/v1/batches/mock-batch":
            return {"status": "completed", "output_file_id": "mock-output"}
        if path == "/v1/files/mock-output/content":
            return (
                json.dumps({"custom_id": h, "response": {"status_code": 200, "body": result}})
                + "\n"
            ).encode()
        pytest.fail("Unexpected mocked endpoint")

    monkeypatch.setattr(rt.CachedAPI, "http", http)
    # Constructors normally use the run's shared directory; redirect their default here.
    original = rt.CachedAPI
    monkeypatch.setattr(rt, "CachedAPI", lambda **kwargs: original(tmp_path / "calls", **kwargs))
    first = rt.batch_submit(True)
    assert first["state"] == "submitted"
    assert rt.batch_submit(True) == first
    assert calls.count(("POST", "/v1/batches")) == 1
    state = rt.batch_collect(True)
    assert state["completed_sessions"] == 1 and state["failed_or_missing_sessions"] == []
    saved = json.loads((tmp_path / "ledger-rows" / f"{h}.json").read_text())
    assert saved["extraction_request_sha256"] == digest(rt.extraction_body(SESSION))
    assert saved["rows"][0]["source_turn_id"] == "s::0"
    assert rt.batch_collect(True) == state
    # Exact extraction body is now cached; no second API call is made on reuse.
    assert original(tmp_path / "calls").call(rt.extraction_body(SESSION)) == result
    assert original(tmp_path / "calls").spent() == pytest.approx((100 * 0.25 + 20 * 2) / 2e6)


def test_extraction_has_no_question_and_uses_one_session():
    body = rt.extraction_body(SESSION)
    assert json.loads(body["input"][1]["content"]) == SESSION
    assert "GOLD_NOT_FOR_READER" not in json.dumps(body)
    assert body["max_output_tokens"] == 1104
    assert body["model"] == rt.READER


def test_exact_mcnemar():
    assert rt.mcnemar(0, 0) == 1
    assert rt.mcnemar(5, 0) == 0.0625
    assert rt.mcnemar(1, 1) == 1


def test_subset_and_bucket_invariants():
    if not (rt.RUN / "subset.json").exists():
        pytest.skip("Historical benchmark subsets are not bundled; synthetic protocol tests run")
    from lme_multisearch_ledger_annotations import ANNOTATIONS, BUCKETS

    sub = json.loads((rt.RUN / "subset.json").read_text(encoding="utf-8"))
    led = json.loads((rt.RUN / "ledger-subset.json").read_text(encoding="utf-8"))
    buckets = json.loads((rt.RUN / "wrong-buckets.json").read_text(encoding="utf-8"))
    assert len(set(sub["question_ids"])) == 121
    assert len(set(led["question_ids"])) == 60
    assert set(led["baseline_right_control"]) <= set(sub["baseline_right_control"])
    assert set(led["baseline_wrong"]) == set(sub["baseline_wrong"])
    assert {r["question_id"] for r in buckets["questions"]} == set(sub["baseline_wrong"])
    assert sum(buckets["bucket_counts"].values()) == 41
    for row in buckets["questions"]:
        bucket_id, reason = ANNOTATIONS[row["question_id"]]
        assert row["bucket"] == BUCKETS[bucket_id]
        assert row["decision_ko"] == reason
    assert len(jl(rt.LOCAL / "calls/cost.jsonl")) == 0
