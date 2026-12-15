from trace_misses import trace_cases
from turnbook.context_packet import build_context_pack


def test_traces_losses_without_exporting_candidate_ids():
    turn = {"turn_id": "orchid", "role": "user", "scope": "global", "client": "fixture",
            "content": "The bridge reopened on Tuesday.", "span": [0, 31],
            "happened_at": "2026-08-20T09:00:00", "source_path": "fixture.txt", "source_ordinal": 1}
    base = {"label": {"primary": "orchid", "alternatives": [], "spans": {"orchid": [[0, 30]]}},
            "meaning": [], "words": [], "returned": [], "packet": {"items": []}}
    returned = {**base, "words": [turn], "returned": [turn]}
    context = build_context_pack({"conversation_turns": [turn]})
    assert trace_cases([
        base, {**base, "words": [turn]}, returned, {**returned, "packet": context},
    ]) == {"candidate_pool": 1, "ranked_out": 1, "packet": 1, "retained": 1}
