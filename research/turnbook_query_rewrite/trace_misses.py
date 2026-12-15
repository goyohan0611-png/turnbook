"""Local candidate, ranked excerpt and packet diagnostics for pre-labelled evidence."""

from collections import Counter

from diagnostics import classify


def trace_cases(cases):
    """Collect only counts, one outcome per case, from pre-recorded stage outputs."""
    counts = Counter()
    for case in cases:
        label = case["label"]
        ids = {label["primary"], *label["alternatives"]} - {None}
        pool = {turn["turn_id"] for key in ("words", "meaning") for turn in case[key]}
        found = classify(case["returned"], case["packet"], label, "product")["any"]
        if found["span"]:
            stage = "retained"
        elif found["input_span_rank"] is not None:
            stage = "packet"
        elif found["rank"] is not None:
            stage = "returned_excerpt"
        elif pool & ids:
            stage = "ranked_out"
        else:
            stage = "candidate_pool"
        counts[stage] += 1
    return dict(counts)
