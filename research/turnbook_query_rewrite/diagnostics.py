"""Compare candidate ranks and source span retention using caller-provided labels."""

from functools import lru_cache
import re

from evidence_context import OMISSION, TURN_ID_LABEL

PASSAGE_CHARS = 520


def passages(text: str):
    """Require the claim's cues near each other, never anywhere in a long turn."""
    for start in range(0, len(text), 180):
        yield text[start : start + 360]


def evidence(pattern: str, text: str) -> bool:
    return bool(pattern and any(compile_pattern(pattern).match(p) for p in passages(text)))


@lru_cache
def compile_pattern(pattern: str) -> re.Pattern:
    return re.compile(pattern)


def rank(turn_ids, targets):
    return next((i for i, tid in enumerate(turn_ids, 1) if tid in targets), None)


def measures(turns, packet, label):
    primary = {label["primary"]}
    targets = {*primary, *label["alternatives"]}
    ranking = [t["turn_id"] for t in turns]
    selected = [item for item in packet["items"] if item["id"] in targets]
    return {
        "rank": rank(ranking, targets),
        "primary_rank": rank(ranking, primary),
        "packet": bool(selected),
        "packet_primary": any(item["id"] in primary for item in selected),
        "packet_span": any(evidence(label["evidence"], item["content"]) for item in selected)
        if label["evidence"]
        else None,
        "ranking": ranking,
        "packet_ids": [item["id"] for item in packet["items"]],
    }


def source_bounds(turn):
    return turn.get("span", (0, len(turn["content"])))


def original_excerpt(item, turn, builder):
    if builder == "product":
        content = item["content"].removesuffix("…[TRUNCATED]") if item["truncated"] else item["content"]
        assert turn["content"].startswith(content)
        return 0, len(content), content
    start, end = item["excerpt"]
    assert 0 <= start <= end <= len(turn["content"])
    content = turn["content"][start:end]
    marked = (OMISSION + "\n" if start else "") + content
    marked += "\n" + OMISSION if end < len(turn["content"]) else ""
    marked += TURN_ID_LABEL + turn["turn_id"]
    assert item["content"] == marked
    return start, end, content


def span_in(label, turn, start, end, content):
    if "spans" not in label:
        return evidence(label["evidence"], content)
    origin = source_bounds(turn)[0]
    return any(origin + start <= lo and hi <= origin + end
               for lo, hi in label["spans"].get(turn["turn_id"], ()))


def classify(turns, packet, label, builder):
    by_id = {turn["turn_id"]: turn for turn in turns}
    primary = {label["primary"]} - {None}
    alternatives = set(label["alternatives"])
    sources = {"primary": primary, "alternative": alternatives, "any": primary | alternatives}
    whole = {
        tid for tid in by_id.keys() & sources["any"]
        if span_in(label, by_id[tid], 0, len(by_id[tid]["content"]), by_id[tid]["content"])
    }
    selected = set()
    supported = set()
    for item in packet["items"]:
        tid = item["id"]
        if tid in sources["any"] and item["source_kind"] == "CONVERSATION_TURN":
            selected.add(tid)
            start, end, content = original_excerpt(item, by_id[tid], builder)
            if span_in(label, by_id[tid], start, end, content):
                supported.add(tid)
    return {
        name: {
            "rank": rank(by_id, ids),
            "input_span_rank": rank(by_id, ids & whole),
            "turn": bool(selected & ids),
            "span": bool(supported & ids),
            "turn_only": bool(selected & ids) and not bool(supported & ids),
        }
        for name, ids in sources.items()
    }


def support_spans(patterns, text):
    """Return shortest windows covering all the criteria, using original character offsets."""
    found = sorted(
        (match.start(), match.end(), criterion)
        for criterion, pattern in enumerate(patterns)
        for match in pattern.finditer(text)
    )
    spans = set()
    for left, (start, end, kind) in enumerate(found):
        seen = {kind}
        for other_start, other_end, other_kind in found[left + 1 :]:
            if len(seen) == len(patterns) or other_start >= start + PASSAGE_CHARS:
                break
            if other_kind not in seen and other_end <= start + PASSAGE_CHARS:
                seen.add(other_kind)
                end = max(end, other_end)
        if len(seen) == len(patterns):
            spans.add((start, end))
    return sorted(spans)
