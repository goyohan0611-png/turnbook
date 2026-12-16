"""LoCoMo Step C: rank all 1,986; E2E only the selected default size's 1,540.

Evaluation only, after round three was selected on synthetic validation. No LoCoMo content
is passed to the synthesis/training scripts; no candidate/threshold sweep is implemented.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import librarian_gap_eval as common
import librarian_core_gap_eval as rust
import librarian_research_core as research_core
from librarian_call_cache import ExactCache, reader_prompt

DATA = HERE / "external/locomo/locomo10.json"
SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"


def fill_conversation(path, sample):
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.warmup import turn_pieces
    talk, texts, latest = sample["conversation"], [], None
    with ConversationMemoryStore(path) as store:
        sessions = sorted(int(k.split("_")[1]) for k, v in talk.items()
                          if re.fullmatch(r"session_[0-9]+", k) and isinstance(v, list))
        for number in sessions:
            at = datetime.strptime(talk[f"session_{number}_date_time"], "%I:%M %p on %d %B, %Y")
            for index, turn in enumerate(talk[f"session_{number}"]):
                happened = at + timedelta(seconds=30 * index)
                latest = max(latest or happened, happened)
                text = f"{turn['speaker']}: {turn['text']}"
                if turn.get("blip_caption"):
                    text += f" [shares a photo: {turn['blip_caption']}]"
                texts.extend(p for _, p in turn_pieces(text))
                store.record({"turn_id": turn["dia_id"], "client": "locomo",
                              "client_session_id": f"s{number:04d}", "scope": "global",
                              "role": "user", "content_redacted": text,
                              "raw_sha256": turn["dia_id"], "source_path": f"s{number:04d}",
                              "happened_at": happened.isoformat(), "known_at": happened.isoformat(),
                              "source_ordinal": index})
    return texts, (latest + timedelta(minutes=1)).isoformat()


def evidence_ids(qa):
    result = set()
    for value in qa.get("evidence", []):
        result.update(p.strip() for p in str(value).replace(",", ";").split(";") if p.strip())
    return result


def metadata(text, gold, footer_ids, *, ids=None, chars=1200):
    items = []
    for section in re.split(r"\n\n(?=\[CONVERSATION_TURN \|)", rust.packet_body(text)):
        if not section.startswith("[CONVERSATION_TURN |"):
            continue
        content, separator, footer = section.rpartition("\nSource: locomo / ")
        if not separator or footer not in footer_ids:
            raise RuntimeError("LOCOMO_CORE_PACKET_FOOTER_NOT_RECOGNIZED")
        items.append({"id": footer_ids[footer], "content": content.split("\n", 1)[1]})
    selected = [item["id"] for item in items]
    if ids is not None and selected != ids:
        raise RuntimeError("LOCOMO_CORE_STRUCTURED_IDS_AND_FOOTERS_DISAGREE")
    return {"context": text, "selected_ids": selected, "selected_items": len(items),
            "used_chars": len(rust.packet_body(text)), "char_budget": chars,
            "answer_in_packet": bool(gold.intersection(selected)),
            "all_answer_turns_in_packet": bool(gold) and gold.issubset(selected),
            "answer_truncated": any(i["id"] in gold and i["content"].endswith("…[TRUNCATED]") for i in items)}


def packets(db, qa, at, args, home):
    # Category-5 evidence is related/lure evidence, never a supporting answer.
    gold = evidence_ids(qa)
    with sqlite3.connect(db) as connection:
        footer_ids = {f"{source}:{ordinal}": tid for source, ordinal, tid in connection.execute(
            "SELECT source_path, source_ordinal, turn_id FROM conversation_turns")}
    with rust.live_core(db, args, home) as live:
        request = {"query": qa["question"], "as_of": at}
        context = live.ask(timeout=60, op="tool", name="brain_context", args=request)["result"]["structuredContent"]
        hook = live.context(qa["question"], at, timeout=60)
        recalled = live.ask(timeout=60, op="tool", name="brain_recall",
                            args={**request, "limit": 30})["result"]["structuredContent"]
        ranks = [i + 1 for i, t in enumerate(recalled.get("conversation_turns", [])[:30]) if t["turn_id"] in gold]
        probe = live.rank("What is the project budget?", ["The budget is 300 units.", "The meeting is Friday."], timeout=30)
        if probe is None or len(probe) != 2:
            raise RuntimeError("LOCOMO_CORE_LIBRARIAN_NOT_LOADED")
    return {"answer_search_ranks": ranks, "answer_search_rank": min(ranks) if ranks else ">30",
            "answer_librarian_ranks": ranks, "search_rank_basis": "Rust brain_recall, librarian ON, post-librarian",
            "gold_turn_ids": sorted(gold), "abstention": qa["category"] == 5,
            "librarian_attempts": 3, "librarian_scored": None, "core_librarian_rpc_usable": True,
            "packets": {"brain_context": metadata(context["context"], gold, footer_ids,
                                                     ids=context["ids"], chars=30000),
                        "hook": metadata(hook, gold, footer_ids)}}


def report(args, quiet=False):
    judged = {(j["question_id"], j["arm"]): j for j in common.read_jsonl(args.out / "judged.jsonl")}
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in (args.out / "packets").glob("*.json")]
    result = {"complete": False, "expected_questions": 1986, "conversations": 10,
              "adversarial_expected": 446, "answerable_expected": 1540, "arms": {},
              "rank_complete": len(records) == 1986, "rank": {},
              "packet_source": "Rust core:true",
              "wrong_answers": [],
              "category_5_rank_note": "Annotated related/lure evidence only: no supporting answer exists",
              "e2e_expected": 1540 if args.e2e else 0, "e2e_arm": "brain_context" if args.e2e else None}
    for arm in ("brain_context", "hook"):
        part = [j for (qid, a), j in judged.items() if a == arm]
        result["arms"][arm] = {}
        for name, rows in (("all", part), ("answerable", [j for j in part if j["category"] != 5]),
                           ("adversarial", [j for j in part if j["category"] == 5])):
            right = sum(j["label"] for j in rows)
            result["arms"][arm][name] = {"n": len(rows), "correct": right,
                                        "accuracy": right / len(rows) if rows else None}
        misses = [r for r in records if (r["question_id"], arm) in judged
                  and not judged[(r["question_id"], arm)]["label"]]
        result["arms"][arm]["wrong_gap_counts"] = dict(Counter(
            common.gap_category(r, r["packets"][arm]) for r in misses))
        for r in misses:
            packet = r["packets"][arm]
            result["wrong_answers"].append({"question_id": r["question_id"], "category": r["category"],
                "arm": arm, "answer_search_rank": r["answer_search_rank"],
                "answer_in_packet": packet["answer_in_packet"],
                "all_answer_turns_in_packet": packet["all_answer_turns_in_packet"],
                "answer_truncated": packet["answer_truncated"], "gap": common.gap_category(r, packet)})
        result["rank"][arm] = {}
        for name, rows in (("all_annotated_evidence", records),
                           ("answerable", [r for r in records if r["category"] != 5]),
                           ("adversarial_lure_evidence", [r for r in records if r["category"] == 5])):
            marked = [r for r in rows if r["gold_turn_ids"]]
            n = len(marked)
            first = sum(1 in r["answer_librarian_ranks"] for r in marked)
            inside = sum(r["packets"][arm]["answer_in_packet"] for r in marked)
            result["rank"][arm][name] = {"n": len(rows), "annotated": n,
                "first_right_count": first, "first_right": first / n if n else None,
                "answer_in_packet_count": inside, "answer_in_packet": inside / n if n else None}
    result["e2e_complete"] = result["arms"]["brain_context"]["answerable"]["n"] == 1540
    result["complete"] = result["rank_complete"] and (not args.e2e or result["e2e_complete"])
    calls = common.read_jsonl(args.out / "calls.jsonl")
    result["codex_calls_started"] = sum(c["status"] == "started" for c in calls)
    result["codex_calls_succeeded"] = sum(c["status"] == "ok" for c in calls)
    common.write_json(args.out / "report.json", result)
    if not quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2))


def run(args):
    if common.sha(DATA) != SHA256:
        raise RuntimeError("LOCOMO_PIN_MISMATCH")
    trained = json.loads((HERE / "runs/librarian-model/round3/train.json").read_text(encoding="utf-8"))
    if not trained.get("complete"):
        raise RuntimeError("COMPLETE_SYNTHETIC_TRAINING_REQUIRED")
    if args.e2e:
        from librarian_step_c import selected_top_for_model
        if args.top != selected_top_for_model(args.model):
            raise RuntimeError("LOCOMO_E2E_ONLY_FOR_SELECTED_TOP")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"dataset_sha256": SHA256, "model_sha256": common.sha(args.model / "model.int8.onnx"),
              "tokenizer_sha256": common.sha(args.model / "tokenizer.json"), "top": args.top,
              "reader": args.reader, "judge": args.judge, "expected": 1986,
              "source_sha256": common.sha(Path(__file__)), "all_categories_rank": True,
              "e2e_policy": "selected TOP brain_context only; categories 1-4 only",
              "packet_source": "Rust core:true",
              "research_core_build": json.loads((research_core.OUT / "build.json").read_text(encoding="utf-8")),
              "core_runtime_source_sha256": common.sha(HERE / "librarian_research_core.py"),
              "rust_packet_harness_sha256": common.sha(HERE / "librarian_core_gap_eval.py"),
              "cache_source_sha256": common.sha(HERE / "librarian_call_cache.py")}
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("CONFIG_CHANGED_USE_NEW_OUTPUT_DIRECTORY")
    common.write_json(path, config)
    cache = ExactCache()
    home = args.out / "throwaway-home"
    home.mkdir(exist_ok=True)
    answered = {(a["question_id"], a["arm"]): a for a in common.read_jsonl(args.out / "answers.jsonl")}
    judged = {(j["question_id"], j["arm"]): j for j in common.read_jsonl(args.out / "judged.jsonl")}
    from official_judge_v073 import get_anscheck_prompt
    with research_core.environment(args, home):
        from turnbook.local_embedder import LocalEmbedder
        for conversation, sample in enumerate(json.loads(DATA.read_text(encoding="utf-8"))):
            common.wait_for_cpu(args.out)
            db = home / f"conversation-{conversation}.sqlite"
            texts, at = fill_conversation(db, sample)
            other = 30 if args.top == 10 else 10
            seed_home = HERE / f"runs/librarian-round3/step-c/locomo-top{other}/throwaway-home"
            embedder = research_core.vectors(db, seed_home)
            missing = list(dict.fromkeys(t for t in texts if embedder._key(t.strip()[:2000]) not in embedder.cache))
            if missing:
                with rust.live_core(db, args, home):
                    for offset in range(0, len(missing), 2):
                        common.wait_for_cpu(args.out)
                        rust.keep_core_vectors(LocalEmbedder.CORE, embedder, missing[offset:offset + 2],
                                               args.out, f"locomo-conversation-{conversation}")
                        if offset % 16 == 14:
                            embedder.flush()
                    embedder.flush()
            for number, qa in enumerate(sample["qa"]):
                common.wait_for_cpu(args.out)
                qid = f"locomo-{conversation}-{number}"
                path = args.out / "packets" / f"{qid}.json"
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                else:
                    record = packets(db, qa, at, args, home)
                    record["category"] = qa["category"]
                    record["question_id"] = qid
                    common.write_json(path, record)
                for arm, packet in record["packets"].items():
                    if not args.e2e or arm != "brain_context" or qa["category"] == 5:
                        continue
                    key = (qid, arm)
                    if key not in answered:
                        prompt = reader_prompt(at, qa["question"], packet["context"])
                        reply = cache.call(prompt, args.reader, args.out, "reader", qid, arm)
                        match = re.search(r"\{.*\}", reply, re.S)
                        value = json.loads(match[0]) if match else {"answer": reply}
                        answered[key] = {"question_id": qid, "arm": arm, "model": args.reader,
                                         "answer": value.get("answer", ""),
                                         "abstained": value.get("abstained")}
                        common.append(args.out / "answers.jsonl", answered[key])
                    if key not in judged:
                        kind, gold = "locomo", str(qa.get("answer", ""))
                        prompt = get_anscheck_prompt(kind, qa["question"], gold, answered[key]["answer"])
                        reply = cache.call(prompt, args.judge, args.out, "judge", qid, arm)
                        label = reply.strip().lower().rstrip(".! ")
                        if label not in ("yes", "no"):
                            raise RuntimeError("INVALID_JUDGE_LABEL")
                        judged[key] = {"question_id": qid, "arm": arm, "model": args.judge,
                                       "category": qa["category"], "label": label == "yes"}
                        common.append(args.out / "judged.jsonl", judged[key])
                report(args, quiet=True)
                print(json.dumps({"conversation": conversation, "question": number}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=HERE / "runs/librarian-model/round3-onnx")
    parser.add_argument("--top", type=int, choices=(10, 30), default=10)
    parser.add_argument("--reader", default=common.READER)
    parser.add_argument("--judge", default=common.JUDGE)
    parser.add_argument("--e2e", action="store_true", help="Selected TOP default arm, categories 1-4 only")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(HERE / "runs"):
        raise RuntimeError("OUTPUT_MUST_BE_UNDER_RESEARCH_RUNS")
    if args.stage == "report":
        report(args)
    else:
        with common.limits():
            run(args)


if __name__ == "__main__":
    main()
