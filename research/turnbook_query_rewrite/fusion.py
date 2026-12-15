"""Reciprocal-rank fusion for the query rewriting experiment."""

from fractions import Fraction
from time import perf_counter_ns

from rewrite import resolve

RRF_K = 60
PHASES = ("prepare_ms", "search_ms", "merge_ms", "packet_ms", "total_ms")


def by_turn(turns):
    first = {}
    for position, turn in enumerate(turns, 1):
        first.setdefault(turn["turn_id"], (position, turn))
    return first


def fuse_turns(original, rewritten, *, limit):
    raw, converted = by_turn(original), by_turn(rewritten)
    representatives = converted | raw
    missing = (max(len(original), len(rewritten)) + 1, None)

    def priority(turn_id):
        a, b = raw.get(turn_id, missing)[0], converted.get(turn_id, missing)[0]
        score = sum(Fraction(1, RRF_K + position) for position in (a, b) if position != missing[0])
        return -score, a, b

    order = sorted(representatives, key=priority)[:limit]
    return [representatives[turn_id][1] for turn_id in order]


def request(question, prior, method, *, search, pack, limit):
    started = perf_counter_ns()
    conversion = resolve(question, prior) if method != "question" else None
    query = conversion.query if conversion else question
    changed = query != question
    prepared = perf_counter_ns()
    result = search(query if method == "rewrite" else question)
    second = search(query) if method == "fusion" and changed else None
    searched = perf_counter_ns()
    turns = result["conversation_turns"]
    if second is not None:
        turns = fuse_turns(turns, second["conversation_turns"], limit=limit)
        # This experiment fuses conversation turns. Keep the original query's curated matches.
        merged = {**result, "conversation_turns": turns}
    else:
        merged = result
    fused = perf_counter_ns()
    packet = pack(merged)
    done = perf_counter_ns()
    times = {
        name: ns / 1e6
        for name, ns in zip(
            PHASES,
            (
                prepared - started,
                searched - prepared,
                fused - searched,
                done - fused,
                done - started,
            ),
        )
    }
    return result, second, turns, packet, conversion, changed, times
