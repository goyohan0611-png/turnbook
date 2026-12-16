"""Product-path, resumable librarian evaluation; one CPU job and one Codex call at a time.

python research/librarian_gap_eval.py run --out research/runs/librarian-round3/step-a
python research/librarian_gap_eval.py report --out research/runs/librarian-round3/step-a

Uses gather/build_context_pack and inject.context, with the installed model loaded from an
explicit research directory in a throwaway TURNBOOK_HOME. No benchmark content enters training.
Unlike librarian_e2e.py, archived benchmark packets are not treated as the product search.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "research"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_DATA = HERE / "external/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_MODEL = HERE / "runs/librarian-model/round2-onnx"
READER = "gpt-6.1-sol"
JUDGE = "gpt-6-luna"


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").split("\n") if s.strip()]


def append(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iso(date):
    return datetime.strptime(date, "%Y/%m/%d (%a) %H:%M").isoformat()


def limits():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import psutil
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    # The product's embedder chooses half the CPU's cores; cap its ORT session to two here.
    import onnxruntime as ort
    original = ort.SessionOptions

    def bounded_options():
        options = original()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return options

    return patch.object(ort, "SessionOptions", bounded_options)


def long_worker_job(name, command, age_seconds):
    """Coordinator amendment: builds/brief checks continue; only long CPU jobs pause us."""
    name = name.lower()
    if name in ("cargo.exe", "rustc.exe", "cargo", "rustc"):
        return False
    is_python = "python" in name
    if is_python and re.search(r"rust_[^\s/\\]*_check\.py(?:\s|$)", command):
        return True
    if (name in ("pytest.exe", "pytest") or
            is_python and re.search(r"(?:^|[ /\\])pytest(?:[ .]|$)", command)):
        # A whole-suite invocation pauses immediately. Explicit files/directories or
        # -k/-m selections get the coordinator's brief-check allowance (three minutes).
        tail = re.split(r"(?:^|[ /\\])pytest(?:\.exe)?(?:\s|$)", command, maxsplit=1)[-1]
        tail = re.sub(r'--ignore(?:=|\s+)(?:"[^"]+"|\S+)', '', tail)
        targeted = bool(re.search(r"\.py(?:[\"' :]|$)|::|(?:^|\s)-[km](?:\s|$)|[\\/]", tail))
        whole_tests = bool(re.search(r"(?:^|[\s/\\])tests[\"']?(?:\s|$)", tail))
        filtered = bool(re.search(r"(?:^|\s)-[km](?:\s|$)", tail))
        return (not filtered and (whole_tests or not targeted)) or age_seconds >= 180
    return is_python and bool(re.search(
        r"(?:^|[ /\\])[^\s/\\]*(?:train|embed)[^\s/\\]*\.py(?:\s|$)", command,
        re.IGNORECASE))


def competing_jobs():
    """Only names of known worker workloads; never print process command lines/secrets."""
    import psutil
    found = []
    for process in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            info = process.info
            if info["pid"] == os.getpid():
                continue
            name = (info["name"] or "").lower()
            command = " ".join(info["cmdline"] or [])
            age = time.time() - (info.get("create_time") or time.time())
            if long_worker_job(name, command, age):
                found.append({"pid": info["pid"], "name": "python-long-worker" if "python" in name else name})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def wait_for_cpu(out):
    # The coordinator explicitly authorized a five-minute process check interval. Complete
    # the current question before calling here, then wait without doing CPU work.
    while jobs := competing_jobs():
        write_json(out / "run-state.json", {"status": "waiting_for_other_worker", "jobs": jobs})
        print(json.dumps({"waiting_for_other_worker": jobs, "check_again_seconds": 300}), flush=True)
        time.sleep(300)


def answer_prompt():
    tree = ast.parse((HERE / "longmemeval_retrieval_executor.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                                                t.id == "ANSWER_PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ANSWER_PROMPT not found")


def call_codex(prompt, model, out, role, qid, arm, timeout=600):
    """Same isolation flags as state_layer_eval.codex; log calls, never subprocess stderr.

    Raw CLI errors can contain credentials or provider configuration. Persist only the exit
    code/error class, plus successful token counts from JSON events, never auth or API keys.
    """
    executable = shutil.which("codex.exe") or shutil.which("codex")
    if not executable:
        raise RuntimeError("CODEX_CLI_MISSING")
    entry = {"question_id": qid, "arm": arm, "role": role, "model": model,
             "started": datetime.now(timezone.utc).isoformat()}
    append(out / "calls.jsonl", {**entry, "status": "started"})
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="librarian-codex-") as folder:
        result = Path(folder) / "reply.txt"
        argv = [executable, "exec", "--ephemeral", "--ignore-user-config",
                "--skip-git-repo-check", "-s", "read-only", "-C", folder, "-m", model,
                "-c", 'model_reasoning_effort="low"', "--json", "-o", str(result), "-"]
        # Its own process group and no console: a Ctrl+C or console close aimed at another
        # process (a worker restarting in the same terminal) ended judges with 0xC000013A
        # (3221225786), 11-06. Below normal: it runs beside the user's work.
        flags = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                 | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                 | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        for attempt in range(3):
            try:
                done = subprocess.run(argv, input=prompt.encode("utf-8"), capture_output=True,
                                      timeout=timeout, creationflags=flags)
            except subprocess.TimeoutExpired:
                append(out / "calls.jsonl", {**entry, "status": "timeout", "seconds": timeout})
                raise RuntimeError("CODEX_TIMEOUT") from None
            if done.returncode not in (3221225786, -1073741510) or attempt == 2:
                break
            append(out / "calls.jsonl", {**entry, "status": "interrupted_retry",
                                         "exit_code": done.returncode, "attempt": attempt + 1})
            result.unlink(missing_ok=True)
        usage = {}
        for line in done.stdout.decode("utf-8", "replace").split("\n"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "turn.completed":
                usage = event.get("usage", {})
        success = done.returncode == 0 and result.exists()
        append(out / "calls.jsonl", {**entry, "status": "ok" if success else "failed",
                                     "exit_code": done.returncode, "usage": usage,
                                     "seconds": round(time.monotonic() - began, 3)})
        if not success:
            raise RuntimeError(f"CODEX_EXIT_{done.returncode}")
        return result.read_text(encoding="utf-8")


def fill(path, row):
    from turnbook.conversation_memory import ConversationMemoryStore
    gold, contents = set(), {}
    with ConversationMemoryStore(path) as store:
        for number, (date, turns) in enumerate(zip(row["haystack_dates"],
                                                  row["haystack_sessions"])):
            # Dataset session IDs can literally start 'answer_': never show that oracle cue.
            sid = f"s{number:04d}"
            for index, turn in enumerate(turns):
                if not turn["content"].strip():
                    continue
                tid = f"{sid}::{index}"
                store.record({"turn_id": tid, "client": "longmemeval", "client_session_id": sid,
                              "scope": "global", "role": turn["role"],
                              "content_redacted": turn["content"], "raw_sha256": tid,
                              "source_path": sid, "happened_at": iso(date),
                              "known_at": iso(date), "source_ordinal": index})
                if turn.get("has_answer"):
                    gold.add(tid)
                    contents[tid] = turn["content"]
    return gold, contents


@contextmanager
def product_runtime(model, home, top):
    os.environ["TURNBOOK_HOME"] = str(home)
    os.environ["TURNBOOK_MODEL"] = "gemma"
    from turnbook import librarian
    from turnbook.local_embedder import LocalEmbedder
    import onnxruntime as ort
    # Set explicit caps after product _load writes its own CPU-count-based default.
    original_session = ort.InferenceSession

    def bounded_session(path, sess_options=None, *args, **kwargs):
        if sess_options is not None:
            sess_options.intra_op_num_threads = 2
            sess_options.inter_op_num_threads = 1
        return original_session(path, sess_options, *args, **kwargs)

    with patch.object(ort, "InferenceSession", bounded_session), \
            patch.object(librarian, "folder", lambda: model), \
            patch.object(librarian, "IN_SERVICE", True), \
            patch.object(librarian, "LOCAL_WAIT", 1.5), \
            patch.object(LocalEmbedder, "CHUNK", 4):
        librarian._loaded.clear()
        if librarian._session() is None:
            raise RuntimeError("LIBRARIAN_MODEL_NOT_LOADED")
        if not librarian.enabled():
            raise RuntimeError("LIBRARIAN_DISABLED")
        yield


def prepare_one(row, args, home, embedder):
    from turnbook import context_packet, inject, librarian, mcp_server
    from turnbook.warmup import turn_pieces
    db = home / "question.sqlite"
    for suffix in ("", "-wal", "-shm"):
        db.with_name(db.name + suffix).unlink(missing_ok=True)
    gold, gold_texts = fill(db, row)
    # The default semantic search reads only user turns. Warm exactly those same pieces;
    # assistant turns remain available through the product's word search, as in the service.
    # Prewarming assistant prose would consume CPU without changing either requested path.
    texts = list(dict.fromkeys(piece for session in row["haystack_sessions"]
                              for turn in session if turn["role"] == "user"
                              for _, piece in turn_pieces(turn["content"])))
    missing = [t for t in texts if embedder._key(t.strip()[:2000]) not in embedder.cache]
    print(json.dumps({"question_id": row["question_id"], "embedding_pieces": len(missing)}),
          flush=True)
    for at_piece in range(0, len(missing), 4):
        embedder.embed(missing[at_piece:at_piece + 4])
        if at_piece % 16 == 12:
            embedder.flush()
        if at_piece % 64 == 60:
            print(json.dumps({"question_id": row["question_id"], "embedded": at_piece + 4,
                              "of": len(missing)}), flush=True)
    embedder.flush()
    before, after, attempts, actual_scores = [], [], 0, 0
    original_order, original_scores = librarian.reorder, librarian.scores

    def measured_scores(question, texts):
        nonlocal attempts, actual_scores
        attempts += 1
        result = original_scores(question, texts)
        actual_scores += int(result is not None)
        return result

    def measured_order(question, turns, top=args.top):
        nonlocal before, after
        before = turns[:]
        after = original_order(question, turns, top=top)
        return after

    packets = {}
    at = iso(row["question_date"])
    with patch.object(librarian, "reorder", measured_order), \
            patch.object(librarian, "scores", measured_scores), \
            patch.object(mcp_server, "_now", lambda: at):
        recalled = mcp_server.gather(db, row["question"], as_of=at,
                                     until=at, limit=mcp_server.CONTEXT_LIMIT,
                                     embedder=embedder, share=False)
        raw_search = before[:30]
        ranked = after[:]
        packet = context_packet.build_context_pack(recalled, max_chars=mcp_server.CONTEXT_CHARS)
        packets["brain_context"] = packet
        original_builder = context_packet.build_context_pack

        def captured_builder(*a, **kw):
            packet = original_builder(*a, **kw)
            packets["hook"] = packet
            return packet

        with patch.object(context_packet, "build_context_pack", captured_builder):
            hook_text = inject.context(row["question"], database=db, embedder=embedder)
        if "hook" not in packets:
            packets["hook"] = {"context": "", "items": [], "selected_items": 0,
                               "used_chars": 0, "char_budget": 1200}
        packets["hook"]["reader_context"] = hook_text
    search_gold = [i + 1 for i, turn in enumerate(raw_search) if turn["turn_id"] in gold]
    record = {"question_id": row["question_id"], "question": row["question"],
              "question_date": row["question_date"], "type": row["question_type"],
              "gold_answer": row["answer"], "abstention": row["question_id"].endswith("_abs"),
              "gold_turn_ids": sorted(gold), "answer_search_ranks": search_gold,
              "answer_search_rank": min(search_gold) if search_gold else ">30",
              "answer_librarian_ranks": [i + 1 for i, t in enumerate(ranked)
                                           if t["turn_id"] in gold],
              "librarian_attempts": attempts, "librarian_scored": actual_scores,
              "packets": {}}
    for name, packet in packets.items():
        selected = packet["items"]
        ids = [t["id"] for t in selected]
        record["packets"][name] = {
            "context": packet.get("reader_context", packet["context"]),
            "selected_ids": ids, "selected_items": packet["selected_items"],
            "used_chars": packet["used_chars"], "char_budget": packet["char_budget"],
            "answer_in_packet": bool(gold.intersection(ids)),
            "all_answer_turns_in_packet": bool(gold) and gold.issubset(ids),
            "answer_truncated": any(t["id"] in gold and t.get("truncated") for t in selected),
            "items": [{"id": t["id"], "content": t["content"],
                       "truncated": t.get("truncated", False)} for t in selected]}
    mcp_server._PIECES.pop(str(db), None)
    # A fresh DB reuses the same filename, so discard warmup's rowid progress.
    embedder._turn_progress = {}
    return record


def manifest(args):
    scripts = ["src/turnbook/librarian.py", "src/turnbook/mcp_server.py",
               "src/turnbook/context_packet.py", "src/turnbook/inject.py",
               "src/turnbook/local_embedder.py", "research/librarian_gap_eval.py"]
    return {"dataset": "LongMemEval_S", "data_sha256": sha(args.data),
            "reader": args.reader, "judge": args.judge, "top": args.top,
            "model": str(args.model), "model_sha256": sha(args.model / "model.int8.onnx"),
            "tokenizer_sha256": sha(args.model / "tokenizer.json"), "expected_questions": 500,
            "sizes": {"brain_context": {"limit": 60, "chars": 30000},
                      "hook": {"limit": 4, "chars": 1200}},
            "cpu_threads": 2, "priority": "below_normal", "parallel_jobs": 1,
            "product_timeout_seconds": 1.5,
            "product_source_sha256": {s: sha(ROOT / s) for s in scripts}}


def run(args):
    from longmemeval_m_fetch import stream_instances
    from official_judge_v073 import get_anscheck_prompt
    args.out.mkdir(parents=True, exist_ok=True)
    config = manifest(args)
    config_path = args.out / "manifest.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("CONFIG_CHANGED_USE_NEW_OUTPUT_DIRECTORY")
    write_json(config_path, config)
    answered = {(a["question_id"], a["arm"]): a for a in read_jsonl(args.out / "answers.jsonl")}
    judged = {(j["question_id"], j["arm"]): j for j in read_jsonl(args.out / "judged.jsonl")}
    prompt_base = answer_prompt()
    # A persistent throwaway home permits safe restart without reading the user's memory.
    home = args.out / "throwaway-home"
    home.mkdir(exist_ok=True)
    os.environ["LONGMEMEVAL_S"] = str(args.data)
    with product_runtime(args.model, home, args.top):
        from turnbook.local_embedder import LocalEmbedder
        embedder = LocalEmbedder(home / "embeddings.json")
        began = time.monotonic()
        for index, row in enumerate(stream_instances(args.data)):
            if args.n and index >= args.n:
                break
            qid = row["question_id"]
            wait_for_cpu(args.out)
            write_json(args.out / "run-state.json", {"status": "running", "question_id": qid,
                                                     "position": index + 1})
            packet_path = args.out / "packets" / f"{qid}.json"
            if packet_path.exists():
                record = json.loads(packet_path.read_text(encoding="utf-8"))
            else:
                record = prepare_one(row, args, home, embedder)
                write_json(packet_path, record)
            for arm, packet in record["packets"].items():
                key = (qid, arm)
                if key not in answered:
                    prompt = (prompt_base + '\n\nReply with one JSON object {"answer":"...",'
                              '"abstained":true|false} and nothing else. Do not call tools.\n\n'
                              + json.dumps({"question_date": row["question_date"],
                                            "question": row["question"],
                                            "evidence_passages": packet["context"]},
                                           ensure_ascii=False))
                    reply = call_codex(prompt, args.reader, args.out, "reader", qid, arm)
                    match = re.search(r"\{.*\}", reply, re.S)
                    parsed = json.loads(match[0]) if match else {"answer": reply}
                    item = {"question_id": qid, "arm": arm, "model": args.reader,
                            "answer": parsed.get("answer", ""),
                            "abstained": parsed.get("abstained")}
                    append(args.out / "answers.jsonl", item)
                    answered[key] = item
                if key not in judged:
                    kind = row["question_type"] + ("_abs" if record["abstention"] else "")
                    prompt = get_anscheck_prompt(kind, row["question"], row["answer"],
                                                answered[key]["answer"])
                    reply = call_codex(prompt, args.judge, args.out, "judge", qid, arm)
                    label = reply.strip().lower().rstrip(".! ")
                    if label not in ("yes", "no"):
                        raise RuntimeError("INVALID_JUDGE_LABEL")
                    item = {"question_id": qid, "arm": arm, "model": args.judge,
                            "label": label == "yes"}
                    append(args.out / "judged.jsonl", item)
                    judged[key] = item
            print(json.dumps({"done": index + 1, "question_id": qid,
                              "minutes": round((time.monotonic() - began) / 60, 1),
                              "rank": record["answer_search_rank"]}), flush=True)
            report(args, quiet=True)
        embedder.flush()
    report(args)
    write_json(args.out / "run-state.json", {"status": "finished", "complete": not bool(args.n)})


def gap_category(record, packet):
    if record["abstention"] or not record["gold_turn_ids"]:
        return "abstention_or_unmarked"
    if not record["answer_search_ranks"]:
        return "3_not_found_first30"
    return "2_in_packet_wrong" if packet["answer_in_packet"] else "1_found_not_in_packet"


def report(args, quiet=False):
    judged = {(j["question_id"], j["arm"]): j for j in read_jsonl(args.out / "judged.jsonl")}
    records = {r["question_id"]: r for r in
               (json.loads(p.read_text(encoding="utf-8")) for p in
                sorted((args.out / "packets").glob("*.json")))}
    result = {"complete": False, "expected_questions": 500, "prepared_questions": len(records),
              "arms": {}, "step_b": "pending_complete_A", "wrong_answers": []}
    for arm in ("brain_context", "hook"):
        available = [r for qid, r in records.items() if (qid, arm) in judged]
        wrong = [r for r in available if not judged[(r["question_id"], arm)]["label"]]
        groups = Counter(gap_category(r, r["packets"][arm]) for r in wrong)
        result["arms"][arm] = {
            "judged": len(available), "correct": len(available) - len(wrong),
            "accuracy": (len(available) - len(wrong)) / len(available) if available else None,
            "wrong_gap_counts": dict(groups),
            "wrong_gap_percentage_points_of_500": {k: n / 5 for k, n in groups.items()},
            "answer_found_first30": sum(bool(r["answer_search_ranks"]) for r in available),
            "answer_in_packet": sum(r["packets"][arm]["answer_in_packet"] for r in available),
            "librarian_attempts": sum(r["librarian_attempts"] for r in available),
            "librarian_scored": sum(r["librarian_scored"] for r in available)}
        for r in wrong:
            packet = r["packets"][arm]
            result["wrong_answers"].append({"question_id": r["question_id"], "arm": arm,
                "answer_search_rank": r["answer_search_rank"],
                "answer_search_ranks": r["answer_search_ranks"],
                "answer_in_packet": packet["answer_in_packet"],
                "all_answer_turns_in_packet": packet["all_answer_turns_in_packet"],
                "answer_truncated": packet["answer_truncated"],
                "gap": gap_category(r, packet)})
    result["complete"] = all(a["judged"] == 500 for a in result["arms"].values())
    calls = read_jsonl(args.out / "calls.jsonl")
    result["cost"] = {"codex_calls_started": sum(c["status"] == "started" for c in calls),
                      "codex_calls_succeeded": sum(c["status"] == "ok" for c in calls),
                      "codex_calls_failed": sum(c["status"] in ("failed", "timeout") for c in calls),
                      "currency": "not available from Codex CLI"}
    if result["complete"]:
        # Either requested packet size can expose the selection gap; no other Step-A-derived
        # choice (hyperparameters, threshold, or candidate count) is permitted.
        qualifies = any(a["wrong_gap_counts"].get("1_found_not_in_packet", 0) >= 10
                        for a in result["arms"].values())
        result["step_b"] = "run_new_synthetic_only" if qualifies else "stop_gap_below_2pp"
    write_json(args.out / "report.json", result)
    if not quiet:
        print(json.dumps({k: v for k, v in result.items() if k != "wrong_answers"},
                         ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reader", default=READER)
    parser.add_argument("--judge", default=JUDGE)
    parser.add_argument("--top", type=int, choices=(10, 30), default=10)
    parser.add_argument("--n", type=int, default=0, help="Smoke test only; zero means all 500")
    args = parser.parse_args()
    args.out, args.data, args.model = (p.resolve() for p in (args.out, args.data, args.model))
    if not args.out.is_relative_to(HERE / "runs"):
        raise RuntimeError("OUTPUT_MUST_BE_UNDER_RESEARCH_RUNS")
    if args.stage == "report":
        report(args)
        return
    with limits():
        run(args)


if __name__ == "__main__":
    main()
