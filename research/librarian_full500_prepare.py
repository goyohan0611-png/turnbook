"""Accelerated product preparation, gated by three full stock-native comparisons.

Preparation receives a SQLite path, never questions, answers or has_answer labels.
Product backfill/shelve functions are unchanged. Only pacing is disabled, and identical
encoder inputs / save pairs are memoized. Inference stays sequential and BelowNormal.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import argparse
import gc
import hashlib
import json
import sqlite3
import struct
import time

import librarian_full500 as harness


class Preparation:
    def __init__(self, args):
        from turnbook import librarian_assets
        from turnbook.librarian_tokenizer import CompactTokenizer
        from turnbook.local_embedder import GEMMA

        self.args, self.model = args, GEMMA
        self.tokenizer = CompactTokenizer(args.model / "sentencepiece.bpe.model")
        self.tokenizer_sha = harness.sha(args.model / "sentencepiece.bpe.model")
        self.model_sha = librarian_assets.MANIFEST["files"][0]["sha256"]
        self.encoder = None
        self.cache = sqlite3.connect(args.out / "preparation-cache.sqlite")
        self.cache.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)"
        )
        self.cache.execute(
            "CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.calls = dict(unit_encode=0, unit_cache_hits=0, save_score=0, save_cache_hits=0)

    def encode(self, texts):
        from turnbook.librarian_vectors import UnitEncoder

        result = []
        for text in texts:
            canonical = text.strip()[:2000]
            key = hashlib.sha256((self.model + "\0" + canonical).encode()).hexdigest()
            cached = self.cache.execute("SELECT value FROM vectors WHERE key=?", (key,)).fetchone()
            if cached:
                blob = cached[0]
                vector = list(struct.unpack("<" + "f" * (len(blob) // 4), blob))
                self.calls["unit_cache_hits"] += 1
            else:
                if self.encoder is None:
                    self.encoder = UnitEncoder(self.model)
                vector = self.encoder.encode([canonical])[0]
                blob = struct.pack("<" + "f" * len(vector), *vector)
                with self.cache:
                    self.cache.execute("INSERT OR REPLACE INTO vectors VALUES(?,?)", (key, blob))
                self.calls["unit_encode"] += 1
            result.append(vector)
        return result

    def score(self, first, second):
        from turnbook import librarian_shelving

        key = hashlib.sha256((self.model_sha + "\0" + first + "\0" + second).encode()).hexdigest()
        cached = self.cache.execute("SELECT value FROM scores WHERE key=?", (key,)).fetchone()
        if cached:
            self.calls["save_cache_hits"] += 1
            return json.loads(cached[0])
        scorer, model_sha = librarian_shelving.scorer()
        if model_sha != self.model_sha:
            raise RuntimeError("SAVE_MODEL_HASH_MISMATCH")
        values = scorer(first, second)
        with self.cache:
            self.cache.execute(
                "INSERT OR REPLACE INTO scores VALUES(?,?)", (key, json.dumps(values))
            )
        self.calls["save_score"] += 1
        return values

    def unload(self):
        import librarian_core_gap_eval as native

        from turnbook import librarian_shelving

        self.encoder = None
        librarian_shelving.unload()
        native.clear_python_models()
        gc.collect()

    def prepare(self, path, qid):
        from turnbook import librarian_shelving, librarian_units

        began = time.monotonic()
        before = self.calls.copy()
        iteration = 0
        with closing(sqlite3.connect(path)) as db:
            librarian_units.schema(db)
            while librarian_units.pending_units(db) or librarian_shelving.pending_relations(db):
                stop(self.args)
                # Match native order: one source backfill (including seed(32)), then one
                # relation job. This matters because replacing a unit invalidates relations.
                if librarian_units.pending_units(db):
                    librarian_units.backfill(
                        db, self.tokenizer, self.tokenizer_sha, self.encode, self.model, paced=False
                    )
                if librarian_shelving.pending_relations(db):
                    librarian_shelving.shelve(
                        db, self.score, self.model_sha, active=True, paced=False
                    )
                iteration += 1
                harness.write(
                    self.args.out / "run-state.json",
                    {
                        "status": "accelerated_product_preparation",
                        "question_id": qid,
                        "iterations": iteration,
                        "counts": harness.warm_state(path),
                        "seconds": round(time.monotonic() - began),
                        "local_calls": self.calls,
                    },
                )
        result = {
            "seconds": round(time.monotonic() - began, 3),
            "calls": {k: self.calls[k] - before[k] for k in self.calls},
            "counts": harness.warm_state(path),
        }
        self.unload()
        return result


def stop(args):
    if (args.out / "STOP").exists():
        raise RuntimeError("OPERATOR_STOP_CHECKPOINT_PRESERVED")


@contextmanager
def runtime(args):
    home, binary = harness.setup(args)
    from turnbook import librarian_assets, local_embedder

    args.model = librarian_assets.prepare()
    tokenizer = next(
        (args.out / "hf-cache").glob(
            "hub/models--onnx-community--embeddinggemma-300m-ONNX/snapshots/*/tokenizer.json"
        )
    )
    graph = harness.SEED / "models/35dfdd56a29b1c3b/model_q4.onnx"
    paths = (str(tokenizer.resolve()), str(graph.resolve()))
    import psutil

    process = psutil.Process()
    # live_core initializes with four visible CPUs (the product chooses half), then
    # pins the ready core to physical CPUs 0/2. Python inference is capped separately.
    process.cpu_affinity(process.cpu_affinity()[:4])
    import onnxruntime as ort

    original = ort.InferenceSession

    def bounded(path, sess_options=None, *values, **kwargs):
        if sess_options is not None:
            sess_options.intra_op_num_threads = min(2, max(1, sess_options.intra_op_num_threads))
            sess_options.inter_op_num_threads = 1
        return original(path, sess_options, *values, **kwargs)

    manifest = {
        "product_head": json.loads((args.out / "manifest.json").read_text("utf-8"))["product_head"],
        "harness_sha256": harness.sha(Path(__file__)),
        "core_sha256": harness.sha(binary),
        "support_harness_sha256": harness.sha(Path(harness.__file__)),
        "preparation": (
            "unchanged product Python backfill/shelve, paced=False; same native interleaving"
        ),
        "caches": "exact unit encoder inputs and ordered save text pairs; model-keyed",
        "gold_used_in_preparation": False,
        "packet_source": "actual product Rust core only",
        "gate": "three fully drained stock-native stores compared with accelerated clones",
        "thresholds_changed": False,
        "api_calls": 0,
    }
    target = args.out / "acceleration-manifest.json"
    if target.exists() and json.loads(target.read_text("utf-8")) != manifest:
        raise RuntimeError("ACCELERATION_MANIFEST_CHANGED")
    harness.write(target, manifest)
    with (
        patch.object(local_embedder, "model_paths", lambda model=None: paths),
        patch.object(ort, "InferenceSession", bounded),
    ):
        yield home


def compare(native, accelerated):
    """All unit fields and stored float32 bytes, plus persisted relation fields."""
    result = {}
    with closing(sqlite3.connect(native)) as first, closing(sqlite3.connect(accelerated)) as second:
        for table in (
            "conversation_turns",
            "librarian_units",
            "librarian_relations",
            "librarian_unit_jobs",
            "librarian_relation_jobs",
        ):
            names = [r[1] for r in first.execute("PRAGMA table_info(" + table + ")")]
            rows1 = first.execute("SELECT * FROM " + table + " ORDER BY 1,2").fetchall()
            rows2 = second.execute("SELECT * FROM " + table + " ORDER BY 1,2").fetchall()
            differences = []
            for i in range(max(len(rows1), len(rows2))):
                a = rows1[i] if i < len(rows1) else None
                b = rows2[i] if i < len(rows2) else None
                if a is None or b is None:
                    differences.append(
                        {"row": i, "missing": "native" if a is None else "accelerated"}
                    )
                    continue
                for name, x, y in zip(names, a, b):
                    if x == y:
                        continue
                    if name in ("unit_json", "logits_json") and json.loads(x) == json.loads(y):
                        # Key order/escaping has no semantic difference; hashes checked separately.
                        continue
                    difference = {"row": i, "id": a[0], "field": name}
                    if isinstance(x, bytes) and isinstance(y, bytes):
                        difference.update(
                            native_sha256=hashlib.sha256(x).hexdigest(),
                            accelerated_sha256=hashlib.sha256(y).hexdigest(),
                        )
                        if name == "vector" and len(x) == len(y):
                            xs = struct.unpack("<" + "f" * (len(x) // 4), x)
                            ys = struct.unpack("<" + "f" * (len(y) // 4), y)
                            difference["max_abs_component"] = max(
                                abs(a - b) for a, b in zip(xs, ys)
                            )
                    else:
                        difference.update(native=str(x)[:400], accelerated=str(y)[:400])
                    differences.append(difference)
            result[table] = {
                "native_rows": len(rows1),
                "accelerated_rows": len(rows2),
                "difference_count": len(differences),
                "examples": differences[:20],
            }
    return {"equal": all(r["difference_count"] == 0 for r in result.values()), "tables": result}


def backup(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source)) as first, closing(sqlite3.connect(destination)) as second:
        first.backup(second)


def native_packet(row, args, home, embedder):
    import librarian_core_gap_eval as native
    import librarian_gap_eval as common

    from turnbook.warmup import turn_pieces

    db = home / "question.sqlite"
    qid = row["question_id"]
    roles = {"user", "assistant"} if harness.asks_assistant(row["question"]) else {"user"}
    texts = list(
        dict.fromkeys(
            piece
            for session in row["haystack_sessions"]
            for turn in session
            if turn["role"] in roles
            for _, piece in turn_pieces(turn["content"])
        )
    )
    missing = [t for t in texts if embedder._key(t.strip()[:2000]) not in embedder.cache]
    began = time.monotonic()
    with native.live_core(db, args, home) as live:
        for i in range(0, len(missing), 2):
            stop(args)
            native.keep_core_vectors(live, embedder, missing[i : i + 2], args.out, qid)
            if i % 32 == 30:
                embedder.flush()
            harness.write(
                args.out / "run-state.json",
                {
                    "status": "native_piece_warmup",
                    "question_id": qid,
                    "embedded": min(i + 2, len(missing)),
                    "missing": len(missing),
                },
            )
        embedder.flush()
        counts = harness.warm_state(db)
        if any(counts[k] for k in ("librarian_unit_jobs", "librarian_relation_jobs", "unseeded")):
            raise RuntimeError("PREPARATION_NOT_COMPLETE_BEFORE_NATIVE_PACKET")
        # Loading is asynchronous by design; wait for readiness without extending the
        # product's 1.5-second scoring deadline or changing inference behavior.
        deadline = time.monotonic() + 60
        while True:
            try:
                scores = live.rank(
                    "What is the budget?", ["The budget is 300.", "We met Friday."], 30
                )
                if len(scores) != 2:
                    raise RuntimeError("CORE_LIBRARIAN_PROBE_SIZE")
                break
            except RuntimeError as exc:
                if "no_librarian" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)
        result = live.ask(
            timeout=120,
            op="tool",
            name="brain_context",
            args={
                "query": row["question"],
                "about_assistant": harness.asks_assistant(row["question"]),
            },
        )["result"]
        packet = result["structuredContent"]
        items = native.packet_items(packet["context"])
        if packet["ids"] != [item["id"] for item in items]:
            raise RuntimeError("PACKET_IDS_TEXT_MISMATCH")
        passages, reader_passages = [], []
        for item in items:
            sid, ordinal = item["id"].split("::")
            index = int(sid[1:])
            turn = row["haystack_sessions"][index][int(ordinal)]
            passage = {
                "session_id": row["haystack_session_ids"][index],
                "session_date": datetime.fromisoformat(
                    common.iso(row["haystack_dates"][index])
                ).isoformat(timespec="microseconds"),
                "speaker": turn["role"],
                "text": item["content"],
            }
            passages.append(passage)
            reader_passages.append({**passage, "session_id": sid})
    destination = args.out / "stores" / (qid + ".sqlite")
    backup(db, destination)
    return {
        "question_id": qid,
        "packet": packet,
        "passages": passages,
        "reader_passages": reader_passages,
        "counts": counts,
        "new_pieces": len(missing),
        "seconds": round(time.monotonic() - began, 3),
        "store_sha256": harness.sha(destination),
        "librarian_loaded": True,
        "scoring_deadline_unchanged": True,
        "packet_timed_scores_applied": "not exposed by product protocol",
    }


def select_questions(args):
    from longmemeval_m_fetch import stream_instances

    path = args.out / "equivalence/selection.json"
    if path.exists():
        return json.loads(path.read_text("utf-8"))["question_ids"]
    structural = sorted(
        (sum(len(s) for s in row["haystack_sessions"]), row["question_id"])
        for row in stream_instances(args.data)
    )
    ids = [qid for _, qid in structural[:3]]
    harness.write(
        path,
        {
            "selection": "three smallest haystack turn counts; no answer or quality inspected",
            "questions": structural[:3],
            "question_ids": ids,
        },
    )
    return ids


def parity(args, home, preparation):
    from longmemeval_m_fetch import stream_instances
    import librarian_core_gap_eval as native
    import librarian_gap_eval as common

    chosen = select_questions(args)
    results = []
    for row in stream_instances(args.data):
        qid = row["question_id"]
        if qid not in chosen:
            continue
        target = args.out / "equivalence" / qid
        target.mkdir(parents=True, exist_ok=True)
        base, fast, stock = (
            target / name for name in ("input.sqlite", "accelerated.sqlite", "native.sqlite")
        )
        if not base.exists():
            common.fill(base, row)  # only raw text/metadata enters storage; return value ignored
        if not fast.exists():
            backup(base, fast)
        if not (target / "accelerated.json").exists():
            harness.write(target / "accelerated.json", preparation.prepare(fast, qid))
        if not stock.exists():
            backup(base, stock)
        if not (target / "native.json").exists():
            began = time.monotonic()
            history = common.read_jsonl(target / "native-progress.jsonl")
            prior_seconds = history[-1]["seconds"] if history else 0
            counts_before = harness.warm_state(stock)
            with native.live_core(stock, args, home) as live:
                while True:
                    stop(args)
                    counts = harness.warm_state(stock)
                    sample = {
                        "question_id": qid,
                        "seconds": round(prior_seconds + time.monotonic() - began, 3),
                        "attempt_seconds": round(time.monotonic() - began, 3),
                        "counts": counts,
                        "core_pid": live.process.pid,
                    }
                    common.append(target / "native-progress.jsonl", sample)
                    harness.write(
                        args.out / "run-state.json",
                        {"status": "equivalence_native_drain", **sample},
                    )
                    if not any(
                        counts[k]
                        for k in ("librarian_unit_jobs", "librarian_relation_jobs", "unseeded")
                    ):
                        break
                    if not live.alive():
                        raise RuntimeError("PARITY_NATIVE_CORE_EXITED")
                    time.sleep(10)
            harness.write(
                target / "native.json",
                {
                    "active_seconds_lower_bound": round(
                        prior_seconds + time.monotonic() - began, 3
                    ),
                    "seconds_current_attempt": round(time.monotonic() - began, 3),
                    "resume_timing_note": (
                        "prior attempts counted through last saved progress sample"
                    ),
                    "before": counts_before,
                    "after": counts,
                },
            )
        difference = compare(stock, fast)
        harness.write(target / "diff.json", difference)
        results.append({"question_id": qid, **difference})
        gate = {
            "required": 3,
            "completed": len(results),
            "equal": all(r["equal"] for r in results),
            "complete": len(results) == 3 and all(r["equal"] for r in results),
            "questions": results,
            "comparison": (
                "exact stored vectors, all unit fields (JSON parsed), raw relation fields"
            ),
        }
        harness.write(args.out / "equivalence-report.json", gate)
        print(
            json.dumps({"parity": qid, "equal": difference["equal"], "completed": len(results)}),
            flush=True,
        )
        if not difference["equal"]:
            raise RuntimeError("PREPARATION_EQUIVALENCE_FAILED_FULL500_BLOCKED")


def full(args, home, preparation):
    gate = json.loads((args.out / "equivalence-report.json").read_text("utf-8"))
    if not gate.get("complete"):
        raise RuntimeError("THREE_FULL_NATIVE_EQUIVALENCE_QUESTIONS_REQUIRED")
    from longmemeval_m_fetch import stream_instances
    import librarian_gap_eval as common

    from turnbook import local_embedder

    embedder = local_embedder.default_embedder(home / "question.sqlite")
    done = harness.loadl(args.out / "retrieval.jsonl")
    wanted = set(harness.loadl(harness.BASE / "spans.jsonl"))
    for row in stream_instances(args.data):
        qid = row["question_id"]
        if qid not in wanted or qid in done:
            continue
        stop(args)
        while jobs := common.competing_jobs():
            harness.write(
                args.out / "run-state.json", {"status": "waiting_for_other_job", "jobs": jobs}
            )
            stop(args)
            time.sleep(30)
        packet = args.out / "packets" / (qid + ".json")
        if not packet.exists():
            db = home / "question.sqlite"
            active = args.out / "accelerated-active.json"
            previous = json.loads(active.read_text("utf-8")) if active.exists() else {}
            if previous.get("question_id") != qid:
                for suffix in ("", "-wal", "-shm"):
                    db.with_name(db.name + suffix).unlink(missing_ok=True)
                common.fill(db, row)
                harness.write(active, {"question_id": qid})
            prepared = preparation.prepare(db, qid)
            packed = native_packet(row, args, home, embedder)
            packed["preparation"] = prepared
            harness.write(packet, packed)
        else:
            packed = json.loads(packet.read_text("utf-8"))
        record = harness.evidence(row, packed["passages"])
        common.append(args.out / "retrieval.jsonl", record)
        done[qid] = record
        harness.report(args.out)
        print(
            json.dumps(
                {
                    "packets": len(done),
                    "question_id": qid,
                    "evidence_any": record["answer_evidence_any"],
                }
            ),
            flush=True,
        )
    harness.write(
        args.out / "run-state.json",
        {"status": "retrieval_complete", "packets": len(done), "api_calls": 0},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("parity", "run"))
    parser.add_argument("--out", type=Path, default=harness.OUT)
    parser.add_argument(
        "--data",
        type=Path,
        default=harness.HERE / "external/longmemeval/longmemeval_s_cleaned.json",
    )
    args = parser.parse_args()
    args.out, args.data = args.out.resolve(), args.data.resolve()
    if not args.out.is_relative_to(harness.HERE / "runs"):
        raise RuntimeError("DISPOSABLE_OUTPUT_REQUIRED")
    try:
        with runtime(args) as home:
            preparation = Preparation(args)
            parity(args, home, preparation)
            if args.command == "run":
                full(args, home, preparation)
    except BaseException as exc:
        harness.write(
            args.out / "run-state.json",
            {"status": "stopped", "error": str(exc), "error_class": type(exc).__name__},
        )
        raise


if __name__ == "__main__":
    main()
