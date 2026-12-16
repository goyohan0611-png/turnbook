"""Fresh synthetic-only round-three histories, gated on the COMPLETE Step A report.

No benchmark loader is imported here. The only benchmark artifact read is Step A's aggregate
gate decision. Domain/language assignments and training settings come from the frozen protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from librarian_gap_eval import append, call_codex, limits, read_jsonl, sha, write_json

PROTOCOL = HERE / "librarian_round3_protocol.json"
OUT = HERE / "runs/librarian-round3/data"
PROMPT = """Invent a completely fictional person's realistic long chat history with AI
assistants. Domain: {domain}. Language: {language}. This is original synthetic data, with
no real user history or copied benchmark content. Use invented names, dates, places and details.
Never include passwords, access tokens or API keys; code must use environment-variable names
or obvious placeholders instead of credential values.
Create {sessions} dated sessions spread across several months, oldest first, each with 8-16
turns. Interleave several threads; include short replies, occasional typos, practical coding
work (files, commits, bug fixes, design decisions), corrections of earlier values, and
near-duplicate messages whose factual detail or date differs. Give enough context to resolve
vague references without hidden assumptions.

Write 24 later memory questions, at least 2 of each kind: direct, vague, dated, changed,
multi (2-3 supporting turns across sessions), work (files, fixes or decisions), crosslang
(question in the other language). Every question has explicit supporting answer turns and
2-4 genuinely wrong but difficult negative turns from the same history. Hard negatives
must include same topic on another date, the obsolete value before a correction and near
duplicates with a different fact. For current-value questions the latest correction is the
answer. Assistant suggestions alone do not prove the person did something.

Return only one JSON object, no markdown:
{{"sessions":[{{"date":"YYYY-MM-DD","turns":[{{"role":"user|assistant","text":"..."}}]}}],
"questions":[{{"q":"...","kind":"...","answers":[[0,1]],
"hard_negatives":[[0,3],[1,2]]}}]}}
All references use zero-based [session,turn] indices. Do not call tools.
"""


def assignments(protocol):
    result = []
    phases = [
        ("train", protocol["data"]["train_domains"], 3),
        ("test", protocol["data"]["train_domains"], 1),
        ("dev", protocol["data"]["new_validation_domains_never_used_in_rounds_1_2"], 1),
        ("unseen", protocol["data"]["new_test_domains_never_used_in_rounds_1_2"], 1),
        ("old_heldout", protocol["data"]["existing_HELD_OUT_second_test"], 1),
    ]
    for split, domains, repeats in phases:
        for domain in domains:
            for language in protocol["data"]["languages"]:
                for repeat in range(repeats):
                    number = len(result)
                    result.append({"run": number, "split": split, "domain": domain,
                                   "language": language, "repeat": repeat,
                                   "sessions": random.Random(3003 + number).randint(10, 14)})
    return result


def validate(data):
    sessions, questions = data["sessions"], data["questions"]
    if not 10 <= len(sessions) <= 14 or len(questions) != 24:
        raise ValueError("SYNTHETIC_HISTORY_OR_QUESTION_COUNT")
    dates = [date.fromisoformat(s["date"]) for s in sessions]
    if dates != sorted(dates):
        raise ValueError("SESSIONS_NOT_CHRONOLOGICAL")
    for session in sessions:
        if not 8 <= len(session["turns"]) <= 16:
            raise ValueError("TURN_COUNT")
        for turn in session["turns"]:
            if turn["role"] not in ("user", "assistant") or not turn["text"].strip():
                raise ValueError("TURN_FORMAT")
    kinds = Counter(q["kind"] for q in questions)
    if any(kinds[kind] < 2 for kind in ("direct", "vague", "dated", "changed", "multi", "work",
                                       "crosslang")):
        raise ValueError("MISSING_QUESTION_KINDS")
    for question in questions:
        positive = {tuple(ref) for ref in question["answers"]}
        negative = {tuple(ref) for ref in question["hard_negatives"]}
        if not 1 <= len(positive) <= 3 or positive & negative or not 2 <= len(negative) <= 4:
            raise ValueError("INVALID_REFERENCE_LABELS")
        if question["kind"] == "multi" and (len(positive) < 2 or
                                            len({s for s, _ in positive}) < 2):
            raise ValueError("MULTI_QUESTION_NEEDS_MULTIPLE_SESSIONS")
        for s, t in positive | negative:
            if s < 0 or t < 0:
                raise ValueError("NEGATIVE_REFERENCE_INDEX")
            sessions[s]["turns"][t]["text"]


def gated(args):
    report = json.loads(args.step_a.read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("step_b") != "run_new_synthetic_only":
        raise RuntimeError("STEP_A_GATE_NOT_MET_NO_SYNTHESIS_OR_TRAINING")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = {"protocol_sha256": sha(PROTOCOL), "step_a_gate_sha256": sha(args.step_a),
                  "generator": args.model, "source": "original synthetic only",
                  "benchmark_content_loaded": False}
    existing = OUT / "provenance.json"
    if existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != provenance:
        raise RuntimeError("DATA_PROVENANCE_CHANGED")
    write_json(existing, provenance)
    specs = assignments(protocol)
    write_json(OUT / "assignments.json", specs)
    return specs


def parse_object(reply):
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        raise ValueError("NO_JSON_OBJECT")
    return json.loads(match[0])


def generate(args):
    specs = gated(args)
    for spec in specs:
        path = OUT / "raw" / f"{spec['run']}.json"
        if path.exists():
            continue
        reply = call_codex(PROMPT.format(**spec), args.model, OUT, "synthesis",
                           str(spec["run"]), spec["split"], timeout=1200)
        data = parse_object(reply)
        validate(data)
        write_json(path, {**spec, **data})
        print(json.dumps({"generated": spec["run"], "split": spec["split"]}), flush=True)


def audit(args):
    specs = gated(args)
    for spec in specs:
        path = OUT / "audit" / f"{spec['run']}.json"
        if path.exists():
            continue
        data = json.loads((OUT / "raw" / path.name).read_text(encoding="utf-8"))
        prompt = ("Audit this original synthetic memory-search dataset. Read all sessions and "
                  "all question references. An answer must actually support the question; a hard "
                  "negative must not answer it. For changed-value questions, check the latest "
                  "correction; for dated questions check the requested date. Return only "
                  '{"bad":[zero-based question indices with any label error]}. Do not call tools.\n'
                  + json.dumps(data, ensure_ascii=False))
        reply = call_codex(prompt, args.model, OUT, "label_audit", str(spec["run"]), spec["split"],
                           timeout=1200)
        bad = parse_object(reply)["bad"]
        if not isinstance(bad, list) or any(type(i) is not int or not 0 <= i < 24 for i in bad):
            raise ValueError("INVALID_AUDIT")
        write_json(path, {"bad": sorted(set(bad))})
        print(json.dumps({"audited": spec["run"], "excluded_questions": len(bad)}), flush=True)


def pools_for(data, spec, bad):
    turns = {(s, t): f"[{session['date']}] {turn['role']}: {turn['text']}"[:800]
             for s, session in enumerate(data["sessions"])
             for t, turn in enumerate(session["turns"])}
    result = []
    for number, question in enumerate(data["questions"]):
        if number in bad:
            continue
        positive = {tuple(ref) for ref in question["answers"]}
        hard = {tuple(ref) for ref in question["hard_negatives"]}
        rng = random.Random(3003 + spec["run"] * 100 + number)
        remainder = sorted(set(turns) - positive - hard)
        rng.shuffle(remainder)
        # Same domain pool of 30 is fixed without any benchmark. The head-10 is nested and
        # has every positive/hard negative, just like the original synthesis supervision.
        refs = sorted(positive) + sorted(hard) + remainder
        for top in (10, 30):
            pool = refs[:top]
            rng.shuffle(pool)
            result.append({"qid": f"r3-{spec['run']}-{number}-top{top}", "run": spec["run"],
                           "split": spec["split"], "domain": spec["domain"],
                           "language": spec["language"], "kind": question["kind"],
                           "query": question["q"], "top": top,
                           "candidates": [{"ref": list(ref), "text": turns[ref],
                                           "label": int(ref in positive)} for ref in pool]})
    return result


def pairs(args):
    specs = gated(args)
    groups = []
    for spec in specs:
        path = OUT / "raw" / f"{spec['run']}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        audited = OUT / "audit" / path.name
        if not audited.exists():
            raise RuntimeError("AUDIT_REQUIRED_BEFORE_PAIRS")
        bad = set(json.loads(audited.read_text(encoding="utf-8"))["bad"])
        groups.extend(pools_for(data, spec, bad))
    # Refuse accidental copied histories between splits. The raw-history digest ignores labels.
    digests = [hashlib.sha256(json.dumps(json.loads((OUT / "raw" / f"{s['run']}.json").read_text(
        encoding="utf-8"))["sessions"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
               for s in specs]
    if len(digests) != len(set(digests)):
        raise RuntimeError("DUPLICATE_SYNTHETIC_HISTORY")
    path = OUT / "groups.jsonl"
    path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in groups),
                    encoding="utf-8")
    report = {"histories": len(specs), "groups": dict(Counter(g["split"] for g in groups)),
              "groups_sha256": sha(path), "protocol_sha256": sha(PROTOCOL),
              "benchmark_content_loaded": False}
    write_json(OUT / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "audit", "pairs"))
    parser.add_argument("--step-a", type=Path,
                        default=HERE / "runs/librarian-round3/step-a/entry-gate.json")
    parser.add_argument("--model", default="gpt-6.1-sol")
    args = parser.parse_args()
    with limits():
        globals()[args.stage](args)


if __name__ == "__main__":
    main()
