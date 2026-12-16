"""Round-three LongMemEval rank evaluation and the requested sparse E2E schedule.

Rank both sizes at TOP 10/30; E2E both defaults, then only the selected TOP's hook.
Model and final TOP selection stay on fresh synthetic validation domains; ties prefer ten.
External benchmarks are evaluation only, with no fallback when validation is incomplete.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

import librarian_gap_eval as common
import librarian_core_gap_eval as rust
import librarian_research_core as research_core
from librarian_call_cache import ExactCache, reader_prompt

ROOT = common.HERE / "runs/librarian-round3"


def rank_summary(records, arm):
    eligible = [r for r in records if not r["abstention"] and r["gold_turn_ids"]]
    n = len(eligible)
    first = sum(1 in r.get("answer_librarian_ranks", []) for r in eligible)
    inside = sum(r["packets"][arm]["answer_in_packet"] for r in eligible)
    found = sum(bool(r["answer_search_ranks"]) for r in eligible)
    return {"n": len(records), "answerable_annotated": n,
            "abstention_or_unmarked": len(records) - n,
            "first_right_count": first, "first_right": first / n if n else None,
            "answer_found_first30_count": found, "answer_found_first30": found / n if n else None,
            "answer_in_packet_count": inside, "answer_in_packet": inside / n if n else None}


def report(args):
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in (args.out / "packets").glob("*.json")]
    judged = {(j["question_id"], j["arm"]): j for j in common.read_jsonl(args.out / "judged.jsonl")}
    arms, wrong = {}, []
    for arm in ("brain_context", "hook"):
        rows = [r for r in records if (r["question_id"], arm) in judged]
        misses = [r for r in rows if not judged[(r["question_id"], arm)]["label"]]
        arms[arm] = {"judged": len(rows), "correct": len(rows) - len(misses),
                     "accuracy": (len(rows) - len(misses)) / len(rows) if rows else None,
                     "wrong_gap_counts": dict(Counter(common.gap_category(r, r["packets"][arm])
                                                       for r in misses))}
        for r in misses:
            wrong.append({"question_id": r["question_id"], "arm": arm,
                          "answer_search_rank": r["answer_search_rank"],
                          "answer_search_ranks": r["answer_search_ranks"],
                          "answer_in_packet": r["packets"][arm]["answer_in_packet"],
                          "all_answer_turns_in_packet": r["packets"][arm]["all_answer_turns_in_packet"],
                          "answer_truncated": r["packets"][arm]["answer_truncated"],
                          "gap": common.gap_category(r, r["packets"][arm])})
    result = {"complete": len(records) == 500 and arms["brain_context"]["judged"] == 500,
              "rank_complete": len(records) == 500, "expected_questions": 500,
              "packet_source": "Rust core:true",
              "rank": {arm: rank_summary(records, arm) for arm in arms}, "arms": arms,
              "wrong_answers": wrong, "hook_e2e_complete": arms["hook"]["judged"] == 500}
    common.write_json(args.out / "report.json", result)
    return result


def selection(root=ROOT, criterion=None, export_path=None):
    from librarian_validation_identity import validation_identity
    import math
    path = root / "step-c/top-selection-policy.json"
    policy = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if policy.get("status") != "confirmed":
        raise RuntimeError("FINAL_TOP_SELECTION_POLICY_UNCONFIRMED")
    if policy.get("criterion") != "new_synthetic_validation" or criterion not in (
            None, "new_synthetic_validation"):
        raise RuntimeError("BENCHMARK_TOP_SELECTION_FORBIDDEN")
    source = export_path or common.HERE / "runs/librarian-model/round3-onnx/export.json"
    exported = json.loads(source.read_text(encoding="utf-8"))
    if not exported.get("complete"):
        raise RuntimeError("COMPLETE_INT8_SYNTHETIC_VALIDATION_REQUIRED_FOR_TOP_SELECTION")
    model = source.parent / "model.int8.onnx"
    if common.sha(model) != exported["model_sha256"]:
        raise RuntimeError("TOP_SELECTION_INT8_MODEL_CHANGED")
    groups_path = root / "data/groups.jsonl"
    identity = validation_identity(common.read_jsonl(groups_path))
    if common.sha(groups_path) != exported["groups_sha256"] or identity != exported["validation_identity"]:
        raise RuntimeError("TOP_SELECTION_VALIDATION_CHANGED")
    plan = policy["validation_plan"]
    if identity["run_ids"] != plan["run_ids"] or identity["domains"] != sorted(plan["domains"]):
        raise RuntimeError("TOP_SELECTION_VALIDATION_PLAN_MISMATCH")
    dev = exported["models"]["model.int8.onnx"]["validation"]
    for top in (10, 30):
        metric = dev[str(top)]
        if (metric["n"] != identity["groups_by_top"][str(top)] or metric["n"] <= 0
                or not math.isfinite(metric["first_right"])
                or not 0 <= metric["first_right_count"] <= metric["n"]
                or metric["first_right"] != metric["first_right_count"] / metric["n"]):
            raise RuntimeError("COMPLETE_PAIRED_VALIDATION_METRICS_REQUIRED")
    values = {top: dev[str(top)]["first_right"] for top in (10, 30)}
    top = max((10, 30), key=lambda t: (values[t], -t))
    result = {"top": top, "model_selection": "Checkpoint frozen using fresh synthetic validation only",
              "criterion": "New held-out synthetic validation int8 first-right; tie TOP 10",
              "uses_benchmark_for_top_choice": False, "validation_first_right": values,
              "validation_metrics": dev, "validation_identity": identity,
              "groups_sha256": exported["groups_sha256"],
              "round3_int8_model_sha256": exported["model_sha256"],
              "validation_export_sha256": common.sha(source), "policy_sha256": common.sha(path),
              "applies_to": ["LongMemEval hook E2E", "LoCoMo default packet E2E"]}
    common.write_json(root / "step-c/selected-top.json", result)
    return result


def selected_top_for_model(model, root=ROOT):
    selected = json.loads((root / "step-c/selected-top.json").read_text(encoding="utf-8"))
    policy = root / "step-c/top-selection-policy.json"
    if (selected.get("uses_benchmark_for_top_choice") is not False
            or selected.get("policy_sha256") != common.sha(policy)
            or selected.get("round3_int8_model_sha256") != common.sha(model / "model.int8.onnx")):
        raise RuntimeError("CONFIRMED_SYNTHETIC_TOP_SELECTION_FOR_SAME_MODEL_REQUIRED")
    return selected["top"]


def verify_core(args):
    """No Codex calls: compare the research TOP-10 core with every official A packet."""
    from longmemeval_m_fetch import stream_instances
    gate = json.loads((ROOT / "step-a/report.json").read_text(encoding="utf-8"))
    if not gate.get("complete"):
        raise RuntimeError("COMPLETE_OFFICIAL_A_REQUIRED_FOR_RESEARCH_CORE_PARITY")
    args.top, args.model = 10, common.DEFAULT_MODEL
    args.out.mkdir(parents=True, exist_ok=True)
    home = args.out / "throwaway-home"
    home.mkdir(exist_ok=True)
    config = {"model_sha256": common.sha(args.model / "model.int8.onnx"), "top": 10,
              "build": json.loads((research_core.OUT / "build.json").read_text(encoding="utf-8")),
              "source_sha256": common.sha(Path(__file__)), "codex_calls": 0,
              "rust_packet_harness_sha256": common.sha(common.HERE / "librarian_core_gap_eval.py"),
              "core_runtime_source_sha256": common.sha(common.HERE / "librarian_research_core.py")}
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("CORE_PARITY_CONFIG_CHANGED_USE_NEW_OUTPUT")
    common.write_json(path, config)
    with research_core.environment(args, home):
        embedder = research_core.vectors(home / "question.sqlite", ROOT / "step-a/throwaway-home")
        for row in stream_instances(args.data):
            common.wait_for_cpu(args.out)
            path = args.out / "parity" / f"{row['question_id']}.json"
            if path.exists():
                continue
            fresh = rust.core_packets(row, args, home, embedder)
            original = json.loads((ROOT / "step-a/packets" / path.name).read_text(encoding="utf-8"))
            common.write_json(path, rust.compare_packets(fresh, original))
    parity = [json.loads(p.read_text(encoding="utf-8")) for p in (args.out / "parity").glob("*.json")]
    result = {"complete": len(parity) == 500, "expected": 500, "compared": len(parity),
              "both_sizes_same": sum(p["both_sizes_same"] for p in parity), "codex_calls": 0,
              "by_arm": {a: sum(p["arms"][a]["same"] for p in parity) for a in ("brain_context", "hook")},
              "differences": [p for p in parity if not p["both_sizes_same"]]}
    common.write_json(args.out / "report.json", result)
    return result


def run(args):
    from longmemeval_m_fetch import stream_instances
    from official_judge_v073 import get_anscheck_prompt
    trained = json.loads((common.HERE / "runs/librarian-model/round3/train.json")
                         .read_text(encoding="utf-8"))
    if not trained.get("complete"):
        raise RuntimeError("COMPLETE_SYNTHETIC_TRAINING_REQUIRED")
    if "hook" in args.arms:
        if args.top != selected_top_for_model(args.model):
            raise RuntimeError("HOOK_E2E_ONLY_FOR_SELECTED_TOP")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {**common.manifest(args), "source_sha256": common.sha(Path(__file__)),
              "cache_source_sha256": common.sha(common.HERE / "librarian_call_cache.py"),
              "rust_packet_harness_sha256": common.sha(common.HERE / "librarian_core_gap_eval.py"),
              "e2e_policy": "default both TOPs; hook selected TOP only",
              "packet_source": "Rust core:true", "hook_candidate_pool_minimum": args.top,
              "research_core_build": json.loads((research_core.OUT / "build.json").read_text(encoding="utf-8")),
              "core_runtime_source_sha256": common.sha(common.HERE / "librarian_research_core.py")}
    old = args.out / "manifest.json"
    if old.exists() and json.loads(old.read_text(encoding="utf-8")) != config:
        raise RuntimeError("CONFIG_CHANGED_USE_NEW_OUTPUT_DIRECTORY")
    common.write_json(old, config)
    cache = ExactCache()
    cache.seed_longmemeval(ROOT / "step-a")
    cache.seed_longmemeval(ROOT / "step-a-python")
    answers = {(r["question_id"], r["arm"]): r for r in common.read_jsonl(args.out / "answers.jsonl")}
    judges = {(r["question_id"], r["arm"]): r for r in common.read_jsonl(args.out / "judged.jsonl")}
    home = args.out / "throwaway-home"
    home.mkdir(exist_ok=True)
    os.environ["LONGMEMEVAL_S"] = str(args.data)
    with research_core.environment(args, home):
        embedder = research_core.vectors(home / "question.sqlite", ROOT / "step-a/throwaway-home")
        for row in stream_instances(args.data):
            common.wait_for_cpu(args.out)
            qid = row["question_id"]
            path = args.out / "packets" / f"{qid}.json"
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
            else:
                record = rust.core_packets(row, args, home, embedder)
                record["answer_librarian_ranks"] = record["answer_search_ranks"]
                common.write_json(path, record)
            for arm in args.arms:
                pair = qid, arm
                if pair not in answers:
                    reply = cache.call(reader_prompt(row["question_date"], row["question"],
                                                    record["packets"][arm]["context"]),
                                       args.reader, args.out, "reader", qid, arm)
                    match = re.search(r"\{.*\}", reply, re.S)
                    parsed = json.loads(match[0]) if match else {"answer": reply}
                    answers[pair] = {"question_id": qid, "arm": arm, "model": args.reader,
                                     "answer": parsed.get("answer", ""), "abstained": parsed.get("abstained")}
                    common.append(args.out / "answers.jsonl", answers[pair])
                if pair not in judges:
                    kind = row["question_type"] + ("_abs" if record["abstention"] else "")
                    prompt = get_anscheck_prompt(kind, row["question"], row["answer"], answers[pair]["answer"])
                    reply = cache.call(prompt, args.judge, args.out, "judge", qid, arm)
                    label = reply.strip().lower().rstrip(".! ")
                    if label not in ("yes", "no"):
                        raise RuntimeError("INVALID_JUDGE_LABEL")
                    judges[pair] = {"question_id": qid, "arm": arm, "model": args.judge, "label": label == "yes"}
                    common.append(args.out / "judged.jsonl", judges[pair])
            report(args)
            print(json.dumps({"question_id": qid, "e2e_arms": args.arms}), flush=True)
    return report(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "report", "select", "verify-core"))
    parser.add_argument("--top", type=int, choices=(10, 30), default=10)
    parser.add_argument("--arms", nargs="*", choices=("brain_context", "hook"), default=["brain_context"],
                        help="Empty list gives rank only; hook requires selected-top.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data", type=Path, default=common.DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=common.HERE / "runs/librarian-model/round3-onnx")
    parser.add_argument("--reader", default=common.READER)
    parser.add_argument("--judge", default=common.JUDGE)
    parser.add_argument("--selection-criterion", choices=("new_synthetic_validation",))
    args = parser.parse_args()
    if args.stage == "select":
        print(json.dumps(selection(criterion=args.selection_criterion), ensure_ascii=False))
        return
    label = "core-baseline-parity" if args.stage == "verify-core" else f"longmemeval-top{args.top}"
    args.out = (args.out or ROOT / f"step-c/{label}").resolve()
    args.data, args.model = args.data.resolve(), args.model.resolve()
    if not args.out.is_relative_to(common.HERE / "runs"):
        raise RuntimeError("OUTPUT_MUST_BE_UNDER_RESEARCH_RUNS")
    if args.stage == "report":
        print(json.dumps(report(args), ensure_ascii=False))
    else:
        with common.limits():
            if args.stage == "verify-core":
                verify_core(args)
            else:
                run(args)


if __name__ == "__main__":
    main()
