"""Step A via a real turnbook-brain (core:true), with per-question Python packet parity.

Only Rust packets reach the reader. Old Python reader/judge results are reused only when the
complete reader input is byte-identical; mismatches are recorded and evaluated through Rust.
One heavy CPU phase at a time, below normal priority, and the core is restricted to two CPUs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import difflib
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import librarian_gap_eval as common


def packet_body(text):
    if text.startswith("Turnbook memory:"):
        return text.split("\n\n", 2)[-1]
    return text


def packet_items(text):
    """Recover this turn-only corpus's item IDs from each trusted section's final footer."""
    items = []
    body = packet_body(text)
    for section in re.split(r"\n\n(?=\[CONVERSATION_TURN \|)", body):
        if not section.startswith("[CONVERSATION_TURN |"):
            continue
        content, separator, footer = section.rpartition("\nSource: ")
        matched = re.fullmatch(r"longmemeval / (s[0-9]+):([0-9]+)", footer)
        if not separator or matched is None:
            raise RuntimeError("CORE_PACKET_FOOTER_NOT_RECOGNIZED")
        body_text = content.split("\n", 1)[1]
        items.append({"id": matched[1] + "::" + matched[2], "content": body_text,
                      "truncated": body_text.endswith("…[TRUNCATED]")})
    return items


def packet_metadata(text, gold, *, ids=None, chars=1200):
    items = packet_items(text)
    parsed_ids = [item["id"] for item in items]
    if ids is not None and parsed_ids != ids:
        raise RuntimeError("CORE_STRUCTURED_IDS_AND_PACKET_FOOTERS_DISAGREE")
    return {"context": text, "selected_ids": parsed_ids, "selected_items": len(items),
            "used_chars": len(packet_body(text)), "char_budget": chars,
            "answer_in_packet": bool(gold.intersection(parsed_ids)),
            "all_answer_turns_in_packet": bool(gold) and gold.issubset(parsed_ids),
            "answer_truncated": any(item["id"] in gold and item["truncated"] for item in items),
            "items": items, "packet_source": "Rust turnbook-brain"}


def compare_packets(core_record, python_record):
    arms = {}
    for arm in ("brain_context", "hook"):
        core, python = core_record["packets"][arm], python_record["packets"][arm]
        same = core["context"] == python["context"]
        difference = None
        if not same:
            index = next((i for i, (a, b) in enumerate(zip(core["context"], python["context"]))
                          if a != b), min(len(core["context"]), len(python["context"])))
            difference = {"first_different_char": index,
                          "core_context_chars": len(core["context"]),
                          "python_context_chars": len(python["context"]),
                          "core_ids": core["selected_ids"], "python_ids": python["selected_ids"],
                          "core_excerpt": core["context"][max(0, index - 60):index + 180],
                          "python_excerpt": python["context"][max(0, index - 60):index + 180]}
        arms[arm] = {"same": same, "difference": difference}
    return {"question_id": core_record["question_id"], "both_sizes_same": all(a["same"] for a in arms.values()),
            "arms": arms}


def pin_binary(args, home):
    source = ROOT / "native/core/target/release/turnbook-brain.exe"
    target = home / "native" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
        if common.sha(source) != common.sha(target):
            raise RuntimeError("CORE_BINARY_CHANGED_WHILE_COPYING_RETRY_AFTER_BUILD")
    return target


def clear_python_models():
    from turnbook import librarian
    from turnbook.local_embedder import LocalEmbedder
    # A Python comparison may leave ready()'s loader thread finishing asynchronously.
    # Join its loading lock before clearing; otherwise it can install a Python session
    # after the next Rust phase has started and falsely resemble a fallback/overlap.
    with LocalEmbedder._loading:
        with LocalEmbedder._lock:
            LocalEmbedder.CORE = None
            LocalEmbedder._model = LocalEmbedder._tok = None
            LocalEmbedder._loaded.clear()
    librarian._loaded.clear()
    gc.collect()


def keep_core_vectors(live, embedder, texts, out, question_id):
    """Prewarm only via Rust; never invoke LocalEmbedder's silent fallback path."""
    from turnbook.local_embedder import LocalEmbedder
    selected = [t.strip()[:2000] for t in texts]
    try:
        vectors = live.ask(timeout=180, op="embed", texts=selected, query=False)["vectors"]
    except Exception as error:
        message = str(error).lower()
        common.append(out / "core-embedding-failures.jsonl", {
            "question_id": question_id, "batch": len(selected),
            "error_class": type(error).__name__, "core_alive": live.alive(),
            "core_exit_code": live.process.poll(),
            "low_memory_indicated": any(s in message for s in ("memory", "alloc", "bad_alloc"))})
        raise RuntimeError("CORE_EMBED_RPC_FAILED:" + type(error).__name__) from None
    if len(vectors) != len(selected):
        raise RuntimeError("CORE_EMBED_VECTOR_COUNT_MISMATCH")
    if LocalEmbedder._model is not None:
        raise RuntimeError("BACKGROUND_PYTHON_MODEL_LOADED_DURING_CORE_PHASE")
    embedder._keep(selected, vectors)


@contextmanager
def live_core(db, args, home):
    from turnbook import core, librarian
    from turnbook.local_embedder import LocalEmbedder
    import psutil
    clear_python_models()
    process = psutil.Process()
    affinity = process.cpu_affinity()
    # Rust chooses half the available CPUs for embedding. Initialize with at most four
    # visible CPUs (therefore at most two inference threads), then pin the ready core to
    # two CPUs before any embed/rank request. Two visible CPUs would unnecessarily pick one.
    process.cpu_affinity(affinity[:4])
    original_popen = subprocess.Popen

    def low_priority_popen(*positional, **keywords):
        keywords["creationflags"] = keywords.get("creationflags", 0) | getattr(
            subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        return original_popen(*positional, **keywords)

    live = None
    try:
        with patch.object(librarian, "folder", lambda: args.model), \
                patch.object(subprocess, "Popen", low_priority_popen):
            live = core.start(db)
        process.cpu_affinity(affinity)
        if live is None or not live.alive():
            raise RuntimeError("CORE_START_FAILED_NO_PYTHON_FALLBACK_ALLOWED")
        worker = psutil.Process(live.process.pid)
        worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        # Windows topology on this four-core PC: 0/1 are siblings, 0/2 are separate cores.
        # Two inference threads use two physical cores, still pinned to only two CPUs.
        inference_cpus = affinity[::2][:2] if len(affinity) >= 4 else affinity[:2]
        worker.cpu_affinity(inference_cpus)
        if len(worker.cpu_affinity()) > 2:
            raise RuntimeError("CORE_CPU_AFFINITY_LIMIT_NOT_INHERITED")
        LocalEmbedder.CORE = live
        yield live
    finally:
        process.cpu_affinity(affinity)
        LocalEmbedder.CORE = None
        if live is not None:
            if live.process.stdin:
                live.process.stdin.close()
            try:
                live.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                live.process.kill()
                live.process.wait(timeout=10)


def core_packets(row, args, home, embedder):
    from turnbook.local_embedder import LocalEmbedder
    from turnbook.warmup import turn_pieces
    db = home / "question.sqlite"
    for suffix in ("", "-wal", "-shm"):
        db.with_name(db.name + suffix).unlink(missing_ok=True)
    gold, _ = common.fill(db, row)
    texts = list(dict.fromkeys(piece for session in row["haystack_sessions"]
                              for turn in session if turn["role"] == "user"
                              for _, piece in turn_pieces(turn["content"])))
    missing = [text for text in texts if embedder._key(text.strip()[:2000]) not in embedder.cache]
    print(json.dumps({"question_id": row["question_id"], "core_embedding_pieces": len(missing)}), flush=True)
    at = common.iso(row["question_date"])
    with live_core(db, args, home) as live:
        for offset in range(0, len(missing), 2):
            keep_core_vectors(live, embedder, missing[offset:offset + 2], args.out, row["question_id"])
            if offset % 16 == 14:
                embedder.flush()
            if offset % 64 == 62:
                print(json.dumps({"question_id": row["question_id"], "core_embedded": offset + 2,
                                  "of": len(missing)}), flush=True)
        embedder.flush()
        request = {"query": row["question"], "as_of": at}
        context = live.ask(timeout=60, op="tool", name="brain_context", args=request)["result"]
        context = context["structuredContent"]
        hook = live.context(row["question"], at, timeout=60)
        found = live.ask(timeout=60, op="tool", name="brain_recall",
                         args={**request, "limit": 30})["result"]["structuredContent"]
        turns = found.get("conversation_turns", [])
        ranks = [i + 1 for i, turn in enumerate(turns[:30]) if turn["turn_id"] in gold]
        # Check after measuring the packets, so a synthetic warm-up does not alter their
        # first-query timeout behavior. Missing librarians never masquerade as the ON arm.
        probe = live.rank("What is the project budget?", ["The budget is 300 units.",
                          "The meeting is on Friday."], timeout=30)
        if probe is None or len(probe) != 2:
            raise RuntimeError("CORE_LIBRARIAN_NOT_LOADED")
    return {"question_id": row["question_id"], "question": row["question"],
            "question_date": row["question_date"], "type": row["question_type"],
            "gold_answer": row["answer"], "gold_turn_ids": sorted(gold),
            "abstention": row["question_id"].endswith("_abs"),
            "answer_search_ranks": ranks, "answer_search_rank": min(ranks) if ranks else ">30",
            "search_rank_basis": "Rust brain_recall, librarian ON, post-librarian search order",
            "librarian_attempts": 3, "librarian_scored": None,
            "core_librarian_rpc_usable": True, "embedded_new_pieces_through_core": len(missing),
            "packets": {"brain_context": packet_metadata(context["context"], gold,
                                       ids=context["ids"], chars=30000),
                        "hook": packet_metadata(hook, gold, chars=1200)}}


def report(args, quiet=False):
    # Core does not expose whether each packet's timed scoring was used. Do not fabricate
    # that counter; librarian presence is checked by a separate successful rank RPC.
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (args.out / "packets").glob("*.json")}
    parity = [json.loads(p.read_text(encoding="utf-8")) for p in (args.out / "parity").glob("*.json")]
    judged = {(j["question_id"], j["arm"]): j for j in common.read_jsonl(args.out / "judged.jsonl")}
    result = {"complete": False, "expected_questions": 500, "prepared_questions": len(records),
              "packet_source": "Rust core:true", "arms": {}, "wrong_answers": [],
              "step_b": "pending_complete_A", "parity": {"compared": len(parity),
                "both_sizes_same": sum(p["both_sizes_same"] for p in parity),
                "expected": 500, "by_arm": {arm: sum(p["arms"][arm]["same"] for p in parity)
                                            for arm in ("brain_context", "hook")},
                "differences": [p for p in parity if not p["both_sizes_same"]]}}
    for arm in ("brain_context", "hook"):
        available = [r for q, r in records.items() if (q, arm) in judged]
        wrong = [r for r in available if not judged[(r["question_id"], arm)]["label"]]
        groups = {key: 0 for key in ("1_found_not_in_packet", "2_in_packet_wrong",
                                    "3_not_found_first30", "abstention_or_unmarked")}
        for record in wrong:
            packet = record["packets"][arm]
            category = common.gap_category(record, packet)
            groups[category] += 1
            result["wrong_answers"].append({"question_id": record["question_id"], "arm": arm,
                "answer_search_rank": record["answer_search_rank"],
                "answer_search_ranks": record["answer_search_ranks"],
                "search_rank_basis": record["search_rank_basis"],
                "python_pre_librarian_search_rank": record.get("python_pre_librarian_search_rank"),
                "answer_in_packet": packet["answer_in_packet"],
                "all_answer_turns_in_packet": packet["all_answer_turns_in_packet"],
                "answer_truncated": packet["answer_truncated"], "gap": category})
        result["arms"][arm] = {"judged": len(available), "correct": len(available) - len(wrong),
            "accuracy": (len(available) - len(wrong)) / len(available) if available else None,
            "wrong_gap_counts": groups, "wrong_gap_percentage_points_of_500": {k: v / 5 for k, v in groups.items()},
            "answer_found_first30": sum(bool(r["answer_search_ranks"]) for r in available),
            "answer_in_packet": sum(r["packets"][arm]["answer_in_packet"] for r in available),
            "core_librarian_loaded_questions": sum(r["core_librarian_rpc_usable"] for r in available),
            "librarian_timed_scoring_used": "not exposed by core protocol"}
    result["complete"] = (all(a["judged"] == 500 for a in result["arms"].values()) and len(parity) == 500)
    if result["complete"]:
        result["step_b"] = "run_new_synthetic_only" if any(a["wrong_gap_counts"]["1_found_not_in_packet"] >= 10
                                        for a in result["arms"].values()) else "stop_gap_below_2pp"
    calls = common.read_jsonl(args.out / "calls.jsonl")
    result["cost"] = {"new_codex_calls_started": sum(c["status"] == "started" for c in calls),
                      "new_codex_calls_succeeded": sum(c["status"] == "ok" for c in calls),
                      "reused_identical_python_answers": sum(j.get("reused_identical_python_packet", False)
                                                               for j in judged.values())}
    common.write_json(args.out / "report.json", result)
    if not quiet:
        print(json.dumps({k: v for k, v in result.items() if k not in ("wrong_answers", "parity")}, indent=2))


def run(args):
    from longmemeval_m_fetch import stream_instances
    from official_judge_v073 import get_anscheck_prompt
    args.out.mkdir(parents=True, exist_ok=True)
    home = args.out / "throwaway-home"
    home.mkdir(exist_ok=True)
    os.environ.update(TURNBOOK_HOME=str(home), TURNBOOK_DB=str(home / "question.sqlite"),
                      TURNBOOK_MODEL="gemma", TURNBOOK_INJECT="4,1200", TURNBOOK_LIBRARIAN_WAIT="1.5")
    os.environ.pop("TURNBOOK_FOLDER", None)
    os.environ["TURNBOOK_CONFIG"] = str(home / "config.json")
    common.write_json(home / "config.json", {"core": True, "librarian": True})
    os.environ["PATH"] = str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"]
    binary = pin_binary(args, home)
    os.environ["TURNBOOK_NATIVE_DIR"] = str(binary.parent)
    config = common.manifest(args)
    config.update(packet_source="Rust core:true", core_binary_sha256=common.sha(binary),
                  core_cpu_affinity=2, core_harness_sha256=common.sha(Path(__file__)),
                  core_initialization_affinity=4, core_embedding_intra_threads=2,
                  core_embedding_batch=2,
                  core_inference_logical_cpus=[0, 2],
                  search_rank_basis="Rust brain_recall result with librarian ON")
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("CONFIG_CHANGED_USE_NEW_CORE_OUTPUT_DIRECTORY")
    common.write_json(path, config)
    from turnbook.local_embedder import default_embedder
    embedder = default_embedder(home / "question.sqlite")
    old_cache = args.python_run / "throwaway-home/embeddings.vec"
    # Import prior public-corpus vectors, preserving float32 bytes, rather than repeating
    # their expensive embedding. Atomic index replacement keeps the archived prefix valid.
    if not len(embedder.cache) and old_cache.exists():
        shutil.copytree(old_cache, embedder.cache.dir, dirs_exist_ok=True, copy_function=os.link)
        embedder = default_embedder(home / "question.sqlite")
    old_answers = {(r["question_id"], r["arm"]): r for r in common.read_jsonl(args.python_run / "answers.jsonl")}
    old_judged = {(r["question_id"], r["arm"]): r for r in common.read_jsonl(args.python_run / "judged.jsonl")}
    answered = {(r["question_id"], r["arm"]): r for r in common.read_jsonl(args.out / "answers.jsonl")}
    judged = {(r["question_id"], r["arm"]): r for r in common.read_jsonl(args.out / "judged.jsonl")}
    for position, row in enumerate(stream_instances(args.data), 1):
        if args.n and position > args.n:
            break
        common.wait_for_cpu(args.out)
        qid = row["question_id"]
        common.write_json(args.out / "run-state.json", {"status": "running_core", "position": position,
                                                       "question_id": qid})
        core_path, parity_path = args.out / "packets" / f"{qid}.json", args.out / "parity" / f"{qid}.json"
        if core_path.exists() and parity_path.exists():
            record = json.loads(core_path.read_text(encoding="utf-8"))
            parity = json.loads(parity_path.read_text(encoding="utf-8"))
        else:
            record = core_packets(row, args, home, embedder)
            python_path = args.out / "python-packets" / f"{qid}.json"
            archived = args.python_run / "packets" / f"{qid}.json"
            if archived.exists():
                python = json.loads(archived.read_text(encoding="utf-8"))
            elif python_path.exists():
                python = json.loads(python_path.read_text(encoding="utf-8"))
            else:
                with common.product_runtime(args.model, home, args.top):
                    python = common.prepare_one(row, args, home, embedder)
                common.write_json(python_path, python)
            record["python_pre_librarian_search_rank"] = python["answer_search_rank"]
            parity = compare_packets(record, python)
            common.write_json(core_path, record)
            common.write_json(parity_path, parity)
        # Reader/judge are remote, and another worker may run during the next pause.
        # Release comparison models now instead of keeping ~0.8 GiB resident while idle.
        clear_python_models()
        for arm, packet in record["packets"].items():
            key = (qid, arm)
            reusable = (parity["arms"][arm]["same"] and key in old_answers and key in old_judged
                        and old_answers[key].get("model") == args.reader
                        and old_judged[key].get("model") == args.judge)
            if key not in answered:
                if reusable:
                    item = {**old_answers[key], "packet_source": "Rust core:true",
                            "reused_identical_python_packet": True}
                else:
                    prompt = (common.answer_prompt() + '\n\nReply with one JSON object {"answer":"...",'
                              '"abstained":true|false} and nothing else. Do not call tools.\n\n'
                              + json.dumps({"question_date": row["question_date"], "question": row["question"],
                                            "evidence_passages": packet["context"]}, ensure_ascii=False))
                    reply = common.call_codex(prompt, args.reader, args.out, "reader", qid, arm)
                    match = re.search(r"\{.*\}", reply, re.S)
                    value = json.loads(match[0]) if match else {"answer": reply}
                    item = {"question_id": qid, "arm": arm, "model": args.reader,
                            "answer": value.get("answer", ""), "abstained": value.get("abstained"),
                            "packet_source": "Rust core:true"}
                common.append(args.out / "answers.jsonl", item)
                answered[key] = item
            if key not in judged:
                if reusable:
                    item = {**old_judged[key], "reused_identical_python_packet": True}
                else:
                    kind = row["question_type"] + ("_abs" if record["abstention"] else "")
                    reply = common.call_codex(get_anscheck_prompt(kind, row["question"], row["answer"],
                                              answered[key]["answer"]), args.judge, args.out, "judge", qid, arm)
                    label = reply.strip().lower().rstrip(".! ")
                    if label not in ("yes", "no"):
                        raise RuntimeError("INVALID_JUDGE_LABEL")
                    item = {"question_id": qid, "arm": arm, "model": args.judge, "label": label == "yes"}
                common.append(args.out / "judged.jsonl", item)
                judged[key] = item
        report(args, quiet=True)
        print(json.dumps({"done": position, "question_id": qid, "core_equals_python": parity["both_sizes_same"]}), flush=True)
    report(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("--out", type=Path, default=HERE / "runs/librarian-round3/step-a")
    parser.add_argument("--python-run", type=Path, default=HERE / "runs/librarian-round3/step-a-python")
    parser.add_argument("--data", type=Path, default=common.DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=common.DEFAULT_MODEL)
    parser.add_argument("--reader", default=common.READER)
    parser.add_argument("--judge", default=common.JUDGE)
    parser.add_argument("--top", type=int, choices=(10,), default=10)
    parser.add_argument("--n", type=int, default=0)
    args = parser.parse_args()
    args.out, args.model, args.data, args.python_run = (p.resolve() for p in
                                                      (args.out, args.model, args.data, args.python_run))
    if not args.out.is_relative_to(HERE / "runs"):
        raise RuntimeError("OUTPUT_MUST_BE_UNDER_RESEARCH_RUNS")
    if args.stage == "report":
        report(args)
    else:
        with common.limits():
            run(args)


if __name__ == "__main__":
    main()
