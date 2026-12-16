"""Aggregate completed and partial A/B/C artifacts without inventing missing measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs/librarian-round3"


def optional(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def summarize(root=RUN):
    a = optional(root / "step-a/report.json")
    a_config = optional(root / "step-a/manifest.json")
    train = optional(HERE / "runs/librarian-model/round3/train.json")
    exported = optional(HERE / "runs/librarian-model/round3-onnx/export.json")
    result = {"complete": False, "step_a": a, "step_a_config": a_config,
              "step_b": {"ran": train is not None,
                         "training_complete": bool(train and train.get("complete")),
                         "complete": bool(train and train.get("complete") and exported and exported.get("complete")),
                         "reason": a.get("step_b") if a else "Step A has no report"},
              "three_tiers": None, "step_c": {}, "recommendation": "Step A 완료를 기다린다"}
    result["execution_state"] = optional(root / "continuation.json")
    result["step_a_interrupted_attempt"] = optional(root / "step-a/strict-core-embedding-amendment.json")
    history = root / "continuation-history.jsonl"
    result["continuation_history"] = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()
                                      if line.strip()] if history.exists() else []
    if a and "parity" in a:
        result["core_python_packet_parity"] = {
            "label": f"코어 패킷 = Python 패킷: {a['parity']['both_sizes_same']}/500",
            "compared_so_far": a["parity"]["compared"], "expected": 500,
            "by_arm": a["parity"]["by_arm"], "differences": a["parity"]["differences"]}
    if train:
        tiers = exported.get("quantized_tiers", {}) if exported else {}
        result["three_tiers"] = {"metric": "int8 synthetic first-right ranking, distinct from E2E accuracy",
                                 "training": tiers.get("train"), "same_kind_new": tiers.get("test"),
                                 "unseen_new_domains": tiers.get("unseen"),
                                 "existing_HELD_OUT": tiers.get("old_heldout"),
                                 "fp32_selection_diagnostics": {
                                     "dev_before": train.get("dev_before"), "epochs": train.get("epochs")}}
        result["step_b"]["selected_epoch"] = train.get("best_epoch")
        result["step_b"]["export_complete"] = bool(exported and exported.get("complete"))
    selected = optional(root / "step-c/selected-top.json")
    core_parity = optional(root / "step-c/core-baseline-parity/report.json")
    result["step_c_research_core_vs_official_A_parity"] = core_parity
    result["final_evaluation_top_selection"] = selected
    for dataset in ("longmemeval", "locomo"):
        for top in (10, 30):
            label = f"{dataset}-top{top}"
            current = optional(root / "step-c" / label / "report.json")
            config = optional(root / "step-c" / label / "manifest.json")
            entry = {"ran": current is not None, "report": current, "config": config}
            if dataset == "longmemeval" and a and current:
                comparable = bool(a.get("complete") and current.get("complete") and
                                  a_config and config and
                                  all(a_config[k] == config[k] for k in ("reader", "judge", "sizes")))
                entry["same_reader_judge_sizes_complete"] = comparable
                entry["same_packet_backend"] = current.get("packet_source") == a.get("packet_source")
                entry["comparable_completed_A_C"] = bool(comparable and entry["same_packet_backend"]
                    and core_parity and core_parity.get("complete") and core_parity.get("both_sizes_same") == 500)
                if comparable:
                    entry["delta_accuracy_pp"] = {arm: 100 * (current["arms"][arm]["accuracy"] -
                                                              a["arms"][arm]["accuracy"])
                                                  for arm in ("brain_context", "hook")
                                                  if current["arms"][arm]["judged"] == 500}
            result["step_c"][label] = entry
    totals, roles, usage = {"started": 0, "ok": 0, "failed": 0, "timeout": 0}, {}, {}
    for path in root.rglob("calls.jsonl"):
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            call = json.loads(line)
            totals[call["status"]] = totals.get(call["status"], 0) + 1
            role = call.get("role", "unknown")
            if call["status"] == "started":
                roles[role] = roles.get(role, 0) + 1
            if call["status"] == "ok":
                for key, value in call.get("usage", {}).items():
                    if isinstance(value, (int, float)):
                        usage[key] = usage.get(key, 0) + value
    result["cost"] = {"evaluation_and_synthesis_calls": totals, "by_role_attempted": roles,
                      "preflight_successful_calls_not_in_call_logs": 2,
                      "total_calls_including_preflight": totals["started"] + 2,
                      "successful_usage_from_call_logs": usage,
                      "currency": "Codex CLI는 실제 청구 금액을 제공하지 않아 산출하지 않음"}
    result["cost"]["exact_prompt_cache_hits"] = sum(
        len([line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()])
        for p in root.rglob("cache-hits.jsonl"))
    result["cost"]["target_calls_approximate"] = 6000
    result["cost"]["uncached_full_schedule_estimate_including_synthesis_and_preflight"] = 8286
    result["scope"] = {"longmemeval_rank": "500 x both sizes x TOP 10/30",
                        "longmemeval_e2e": "500 x both default TOPs, plus selected TOP hook",
                        "locomo_rank": "1986 x both sizes x TOP 10/30; category 5 evidence is a lure diagnostic",
                        "locomo_e2e": "1540 categories 1-4 x selected TOP default size only"}
    a_packets = root / "step-a/packets"
    if a_packets.exists():
        records = [optional(path) for path in a_packets.glob("*.json")]
        eligible = [r for r in records if not r["abstention"] and r["gold_turn_ids"]]
        n = len(eligible)
        result["step_a_answerable_rank_diagnostics"] = {
            "prepared": len(records), "answerable_annotated": n,
            "abstention_or_unmarked": len(records) - n,
            "answer_found_first30_count": sum(bool(r["answer_search_ranks"]) for r in eligible),
            "answer_found_first30": sum(bool(r["answer_search_ranks"]) for r in eligible) / n if n else None,
            "answer_in_packet": {arm: sum(r["packets"][arm]["answer_in_packet"] for r in eligible) / n if n else None
                                 for arm in ("brain_context", "hook")}}
    required_c = bool(core_parity and core_parity.get("complete")) and all(e["report"] and e["report"].get("rank_complete")
                     for e in result["step_c"].values())
    if selected:
        chosen = selected["top"]
        required_c = bool(required_c and all(result["step_c"][f"longmemeval-top{top}"]["report"].get("complete")
                                             for top in (10, 30))
                          and result["step_c"][f"longmemeval-top{chosen}"]["report"].get("hook_e2e_complete")
                          and result["step_c"][f"locomo-top{chosen}"]["report"].get("e2e_complete"))
    else:
        required_c = False
    if a and a.get("complete"):
        if a["step_b"] == "stop_gap_below_2pp":
            result["complete"] = True
            result["recommendation"] = "선택 gap이 2%p 미만이므로 학습하지 않고 A에서 종료한다"
        elif train and train.get("complete") and exported and exported.get("complete") and required_c:
            result["complete"] = True
            result["recommendation"] = "검증 및 미학습 시험 결과와 CPU 시간을 함께 검토하고 배포는 보류한다"
        else:
            result["recommendation"] = "선택 gap 조건은 충족했지만 B/C를 완료하기 전에는 성능 개선을 주장하지 않는다"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN / "summary.json")
    args = parser.parse_args()
    result = summarize()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"complete": result["complete"], "recommendation": result["recommendation"],
                      "cost": result["cost"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
