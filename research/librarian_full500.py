"""Resumable, isolated 1.2.0 / round-3 LongMemEval retrieval measurement.

No API calls. The frozen shipped packets are replayed, never regenerated with new code.
The actual current core builds the candidate packets after its ordinary unit/label worker
has drained. No as_of/knowledge_cutoff is sent: the old full500 gather had until=None.
Question/session dates remain unmodified for the historical answer_body reader.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research"
OUT = HERE / "runs/librarian-full500-120-round3-20261110"
BASE = HERE / "runs/graph-v9.14-full500-mpnet8-gemma"
MODEL = HERE / "runs/librarian-units-round3-20261109/weights/onnx"
SEED = HERE / "runs/librarian-round3/step-a/throwaway-home"
sys.path[:0] = [str(HERE), str(ROOT / "src")]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def loadl(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as source:
        return {
            row["question_id"]: row for line in source if line.strip() for row in [json.loads(line)]
        }


def kind(row):
    return "abstention" if row["question_id"].endswith("_abs") else row["question_type"]


def evidence(row, passages):
    """Use the same excerpt-to-annotated-turn test for archived and new packets.

    A partial gold turn is counted only as partial evidence, never as proof that the
    answer string itself survived. Session/role constrain matching; gold flags are never
    supplied to the retriever. Empty excerpts never count as hits.
    """
    gold = [
        (sid, turn["role"], turn["content"])
        for sid, session in zip(row["haystack_session_ids"], row["haystack_sessions"])
        for turn in session
        if turn.get("has_answer") and turn["content"].strip()
    ]
    hit, full = [], []
    for sid, role, text in gold:
        excerpts = [
            p["text"].removesuffix("…[TRUNCATED]").strip()
            for p in passages
            if p["session_id"] == sid and p["speaker"] == role
        ]
        hit.append(any(excerpt and excerpt in text for excerpt in excerpts))
        full.append(any(text.strip() in excerpt for excerpt in excerpts))
    sessions = list(dict.fromkeys(p["session_id"] for p in passages))
    gold_sessions = set(row["answer_session_ids"])
    first = next((i + 1 for i, sid in enumerate(sessions) if sid in gold_sessions), None)
    return {
        "question_id": row["question_id"],
        "type": kind(row),
        "gold_turns": len(gold),
        "gold_turns_any_excerpt": sum(hit),
        "gold_turns_full_text": sum(full),
        "answer_evidence_any": any(hit),
        "answer_evidence_all": bool(gold) and all(hit),
        "answer_turns_all_full": bool(gold) and all(full),
        "gold_session_first_rank": first,
        "packet_session_hit5": first is not None and first <= 5,
        "packet_session_hit10": first is not None and first <= 10,
        "all_answer_sessions_in_packet": gold_sessions.issubset(sessions),
    }


def aggregate(records):
    positive = [r for r in records if r["type"] != "abstention"]
    evidence_rows = [r for r in positive if r["gold_turns"]]

    def fraction(rows, field):
        n = len(rows)
        count = sum(bool(r[field]) for r in rows)
        return {"count": count, "n": n, "rate": count / n if n else None}

    def summary(rows):
        eligible = [r for r in rows if r["gold_turns"]]
        gold = sum(r["gold_turns"] for r in eligible)
        got = sum(r["gold_turns_any_excerpt"] for r in eligible)
        return {
            "questions": len(rows),
            "annotated_questions": len(eligible),
            "evidence_any": fraction(eligible, "answer_evidence_any"),
            "evidence_all": fraction(eligible, "answer_evidence_all"),
            "all_full_turns": fraction(eligible, "answer_turns_all_full"),
            "turn_coverage": {"count": got, "n": gold, "rate": got / gold if gold else None},
            "packet_session_hit5": fraction(rows, "packet_session_hit5"),
            "packet_session_hit10": fraction(rows, "packet_session_hit10"),
            "all_answer_sessions": fraction(rows, "all_answer_sessions_in_packet"),
        }

    return {
        "packets": len(records),
        "abstention_excluded": len(records) - len(positive),
        "non_abstention_without_annotated_turn": len(positive) - len(evidence_rows),
        "overall": summary(positive),
        "by_type": {
            t: summary([r for r in positive if r["type"] == t])
            for t in sorted({r["type"] for r in positive})
        },
    }


def report(out):
    result = {
        "candidate": aggregate(list(loadl(out / "retrieval.jsonl").values())),
        "shipped": aggregate(list(loadl(out / "shipped-retrieval.jsonl").values())),
        "calls": {"reader": 0, "judge": 0, "api_tokens": 0},
        "claim": "근거 발화의 발췌 포함률이며 최종 답변 정확도나 정답 문자열 보존률이 아니다",
        "shipped_run": BASE.name,
        "shipped_accuracy": {"correct": 459, "n": 500, "rate": 0.918},
        "shipped_is_blind": False,
        "librarian_trained_or_selected_with_longmemeval": False,
    }
    write(out / "retrieval-report.json", result)
    return result


def replay_shipped(args):
    from longmemeval_m_fetch import stream_instances
    import librarian_gap_eval as common

    baseline = loadl(BASE / "spans.jsonl")
    done = loadl(args.out / "shipped-retrieval.jsonl")
    for row in stream_instances(args.data):
        qid = row["question_id"]
        if qid in baseline and qid not in done:
            common.append(
                args.out / "shipped-retrieval.jsonl", evidence(row, baseline[qid]["passages"])
            )
    return report(args.out)


def setup(args):
    """Set isolation BEFORE any product module can inspect default user paths."""
    home = args.out / "throwaway-home"
    home.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        TURNBOOK_HOME=str(home),
        TURNBOOK_DB=str(home / "question.sqlite"),
        TURNBOOK_CONFIG=str(home / "config.json"),
        TURNBOOK_MODEL="gemma",
        TURNBOOK_LIBRARIAN_SOURCE=str(MODEL),
        TURNBOOK_LIBRARIAN_WAIT="1.5",
        HF_HOME=str(args.out / "hf-cache"),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    for name in ("TURNBOOK_FOLDER", "TURNBOOK_RESEARCH_TOP"):
        os.environ.pop(name, None)
    os.environ["PATH"] = str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"]
    write(home / "config.json", {"core": True, "librarian": True, "librarian_save": True})
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from librarian_core_gap_eval import pin_binary

    binary = pin_binary(args, home)
    os.environ["TURNBOOK_NATIVE_DIR"] = str(binary.parent)
    return home, binary


def warm_state(db):
    with closing(sqlite3.connect(db)) as connection:
        return {
            name: connection.execute("SELECT count(*) FROM " + name).fetchone()[0]
            for name in (
                "conversation_turns",
                "librarian_units",
                "librarian_unit_jobs",
                "librarian_relation_jobs",
                "librarian_relations",
            )
        } | {
            "unseeded": connection.execute(
                "SELECT count(*) FROM conversation_turns WHERE revision>"
                "COALESCE((SELECT CAST(value AS INTEGER) FROM store_flags "
                "WHERE name='librarian_seed'),0)"
            ).fetchone()[0]
        }


def candidate(row, args, home, embedder):
    import librarian_core_gap_eval as native
    import librarian_gap_eval as common

    from turnbook.warmup import turn_pieces

    qid = row["question_id"]
    db = home / "question.sqlite"
    state = args.out / "active-question.json"
    previous = json.loads(state.read_text("utf-8")) if state.exists() else {}
    if previous.get("question_id") != qid or not db.exists():
        for suffix in ("", "-wal", "-shm"):
            db.with_name(db.name + suffix).unlink(missing_ok=True)
        common.fill(db, row)
        write(state, {"question_id": qid})
    # Product-managed native background work prepares exchange units and newer_value labels.
    # The foreground only embeds missing ordinary search pieces, in batches of two.
    texts = list(
        dict.fromkeys(
            piece
            for session in row["haystack_sessions"]
            for turn in session
            if turn["role"] == "user"
            for _, piece in turn_pieces(turn["content"])
        )
    )
    missing = [text for text in texts if embedder._key(text.strip()[:2000]) not in embedder.cache]
    began = time.monotonic()
    with native.live_core(db, args, home) as live:
        for offset in range(0, len(missing), 2):
            native.keep_core_vectors(live, embedder, missing[offset : offset + 2], args.out, qid)
            if offset % 32 == 30:
                embedder.flush()
                write(
                    args.out / "run-state.json",
                    {
                        "status": "warming_pieces",
                        "question_id": qid,
                        "embedded": offset + 2,
                        "missing": len(missing),
                    },
                )
        embedder.flush()
        while True:
            counts = warm_state(db)
            write(
                args.out / "run-state.json",
                {
                    "status": "warming_units_and_newer_labels",
                    "question_id": qid,
                    "counts": counts,
                    "seconds": round(time.monotonic() - began),
                },
            )
            if not any(
                counts[name]
                for name in ("librarian_unit_jobs", "librarian_relation_jobs", "unseeded")
            ):
                break
            if (args.out / "STOP").exists():
                raise RuntimeError("OPERATOR_STOP_CHECKPOINT_PRESERVED")
            time.sleep(10)
        # Verify real weights load; do not silently measure a missing librarian.
        probe = live.rank("What is the budget?", ["The budget is 300.", "We met Friday."], 30)
        if probe is None or len(probe) != 2:
            raise RuntimeError("CORE_LIBRARIAN_NOT_LOADED")
        # Same historical no-until handling; the dataset already defines the haystack.
        request = {"query": row["question"], "about_assistant": asks_assistant(row["question"])}
        result = live.ask(timeout=120, op="tool", name="brain_context", args=request)["result"]
        packet = result["structuredContent"]
        items = native.packet_items(packet["context"])
        if [item["id"] for item in items] != packet["ids"]:
            raise RuntimeError("CORE_PACKET_IDS_DO_NOT_MATCH_TEXT")
        passages = []
        reader_passages = []
        for item in items:
            session, ordinal = item["id"].split("::")
            index = int(session[1:])
            turn = row["haystack_sessions"][index][int(ordinal)]
            passages.append(
                {
                    "session_id": row["haystack_session_ids"][index],
                    "session_date": common.iso(row["haystack_dates"][index]),
                    "speaker": turn["role"],
                    "text": item["content"],
                }
            )
            reader_passages.append({**passages[-1], "session_id": session})
        # Preserve the database once its worker has drained; no auth/endpoint files are copied.
    destination = args.out / "stores" / (qid + ".sqlite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as source, closing(sqlite3.connect(destination)) as target:
        source.backup(target)
    return {
        "question_id": qid,
        "packet": packet,
        "passages": passages,
        "reader_passages": reader_passages,
        "counts": counts,
        "seconds": round(time.monotonic() - began, 3),
        "store_sha256": sha(destination),
        "new_pieces": len(missing),
    }


def asks_assistant(question):
    from longmemeval_retrieval_executor import asks_assistant_history

    return asks_assistant_history(question)


def run(args):
    home, binary = setup(args)
    write(
        args.out / "run-state.json",
        {"status": "preparing_local_assets_and_tokenizer", "api_calls": 0},
    )
    from longmemeval_m_fetch import stream_instances
    import librarian_gap_eval as common

    from turnbook import librarian_assets, local_embedder

    # Only the documented local-source setting installs the pinned release librarian bytes.
    installed = librarian_assets.prepare()
    args.model = installed
    from huggingface_hub import hf_hub_download

    tokenizer = hf_hub_download("onnx-community/embeddinggemma-300m-ONNX", "tokenizer.json")
    model_dir = SEED / "models/35dfdd56a29b1c3b"
    if not (model_dir / "model_q4.onnx_data").exists():
        raise RuntimeError("RESEARCH_EMBEDDER_MODEL_REQUIRED")
    paths = (str(Path(tokenizer).resolve()), str((model_dir / "model_q4.onnx").resolve()))
    manifest = {
        "product_head": __import__("subprocess")
        .check_output(
            ["git", "log", "-1", "--format=%H", "--", "src/turnbook", "native/core", "native/src"],
            cwd=ROOT,
            text=True,
        )
        .strip(),
        "core_sha256": sha(binary),
        "harness_sha256": sha(Path(__file__)),
        "data_sha256": sha(args.data),
        "baseline": BASE.name,
        "baseline_spans_sha256": sha(BASE / "spans.jsonl"),
        "ids_sha256": sha(HERE / "runs/graph-v7.0-full500-30/ids.json"),
        "core": True,
        "librarian": True,
        "librarian_save": True,
        "recall_top": 10,
        "max_tokens": 128,
        "context_limit": 60,
        "context_chars": 30000,
        "date_handling": (
            "original dates; no as_of/knowledge_cutoff/until (historical gather until=None)"
        ),
        "weights": librarian_assets.MANIFEST,
        "source": str(MODEL),
        "threads": 2,
        "reader": "gpt-5-mini",
        "judge": "gpt-6-luna",
        "api_calls": 0,
        "steady_state": "native product unit and relation jobs fully drained",
    }
    old = args.out / "manifest.json"
    if old.exists() and json.loads(old.read_text("utf-8")) != manifest:
        raise RuntimeError("MANIFEST_CHANGED_USE_NEW_OUTPUT_DIRECTORY")
    write(old, manifest)
    # Import only a disposable prior research cache, byte-for-byte; never user memory.
    cache = home / "question.semantic-embed-embeddinggemma-300m-ONNX.vec"
    seed = SEED / cache.name
    if not (cache / "index.json").exists() and seed.exists():
        shutil.copytree(seed, cache, copy_function=shutil.copyfile, dirs_exist_ok=True)
    embedder = local_embedder.default_embedder(home / "question.sqlite")
    baseline = loadl(BASE / "spans.jsonl")
    ids = json.loads((HERE / "runs/graph-v7.0-full500-30/ids.json").read_text("utf-8"))[
        "question_ids"
    ]
    if len(ids) != 500 or len(set(ids)) != 500 or set(ids) != set(baseline):
        raise RuntimeError("FULL500_ID_SET_MISMATCH")
    records = loadl(args.out / "retrieval.jsonl")
    # Complete the API-free shipped evidence measurement first; it is cheap and immutable.
    replay_shipped(args)
    with patch.object(local_embedder, "model_paths", lambda model=None: paths), common.limits():
        for row in stream_instances(args.data):
            qid = row["question_id"]
            if qid not in baseline or qid in records:
                continue
            if args.limit and len(records) >= args.limit:
                break
            if (args.out / "STOP").exists():
                raise RuntimeError("OPERATOR_STOP_CHECKPOINT_PRESERVED")
            while jobs := common.competing_jobs():
                write(
                    args.out / "run-state.json", {"status": "waiting_for_other_job", "jobs": jobs}
                )
                if (args.out / "STOP").exists():
                    raise RuntimeError("OPERATOR_STOP_CHECKPOINT_PRESERVED")
                time.sleep(30)
            path = args.out / "packets" / (qid + ".json")
            if path.exists():
                packed = json.loads(path.read_text("utf-8"))
            else:
                packed = candidate(row, args, home, embedder)
                write(path, packed)
            record = evidence(row, packed["passages"])
            common.append(args.out / "retrieval.jsonl", record)
            records[qid] = record
            report(args.out)
            print(
                json.dumps(
                    {
                        "completed": len(records),
                        "question_id": qid,
                        "evidence_any": record["answer_evidence_any"],
                        "seconds": packed["seconds"],
                    }
                ),
                flush=True,
            )
    write(
        args.out / "run-state.json",
        {
            "status": "retrieval_complete" if len(records) == 500 else "partial",
            "packets": len(records),
            "api_calls": 0,
        },
    )
    report(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report", "shipped"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--data", type=Path, default=HERE / "external/longmemeval/longmemeval_s_cleaned.json"
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out, args.data = args.out.resolve(), args.data.resolve()
    if not args.out.is_relative_to(HERE / "runs"):
        raise RuntimeError("OUTPUT_MUST_BE_DISPOSABLE_RESEARCH_RUN")
    if args.command == "report":
        print(json.dumps(report(args.out), ensure_ascii=False, indent=2))
    elif args.command == "shipped":
        print(json.dumps(replay_shipped(args)["shipped"], ensure_ascii=False, indent=2))
    else:
        try:
            run(args)
        except BaseException as exc:
            write(
                args.out / "run-state.json",
                {
                    "status": "stopped",
                    "error": str(exc),
                    "error_class": type(exc).__name__,
                    "at": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise


if __name__ == "__main__":
    main()
