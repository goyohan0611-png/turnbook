from fusion import fuse_turns, request


def turn(turn_id, content="fixture excerpt", span=(0, 15)):
    return {"turn_id": turn_id, "content": content, "span": span}


def test_fusion_deduplicates_shared_turn_and_keeps_original_excerpt():
    raw = [turn("raw"), turn("common", "original excerpt", (1, 17))]
    converted = [turn("new"), turn("common", "rewritten excerpt", (7, 24))]

    assert fuse_turns(raw, converted, limit=2) == [raw[1], raw[0]]
    assert fuse_turns(raw, converted, limit=3) == [raw[1], raw[0], converted[0]]


def test_fusion_does_not_award_two_votes_to_duplicates_in_one_source():
    raw = [turn("raw"), turn("raw"), turn("shared")]
    converted = [turn("new"), turn("shared")]

    assert fuse_turns(raw, converted, limit=3) == [raw[2], raw[0], converted[0]]


def test_fusion_prefers_original_rank_at_equal_shared_scores():
    a, b = turn("a"), turn("b")

    assert fuse_turns([a, b], [b, a], limit=2) == [a, b]


def test_unchanged_rewrite_searches_once_and_reuses_recall_for_packet():
    calls = []
    recall = {"conversation_turns": [turn("fixture")]}

    def search(query):
        calls.append(query)
        return recall

    raw, second, turns, packet, conversion, changed, _ = request(
        "What did it do?",
        "Earlier?",
        "fusion",
        search=search,
        pack=lambda r: r,
        limit=60,
    )

    assert calls == ["What did it do?"]
    assert second is None and not changed and conversion.reason == "insufficient"
    assert packet is raw is recall
    assert turns is recall["conversation_turns"]


def test_changed_rewrite_searches_both_then_builds_one_packet():
    calls = []
    query = "What did it do?"
    raw = {"conversation_turns": [turn("raw")], "matches": ["original memory"]}
    converted = {"conversation_turns": [turn("converted")], "matches": ["converted memory"]}

    def search(text):
        calls.append(text)
        return raw if text == query else converted

    def pack(recall):
        calls.append("packet")
        return recall

    original, second, turns, packet, _, changed, _ = request(
        query,
        "We discussed `SQLite`.",
        "fusion",
        search=search,
        pack=pack,
        limit=60,
    )

    assert calls == [query, "What did SQLite do?", "packet"]
    assert changed and original is raw and second is converted
    assert turns == raw["conversation_turns"] + converted["conversation_turns"]
    assert packet["matches"] is raw["matches"]
