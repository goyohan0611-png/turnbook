"""Frozen-baseline LongMemEval diagnostic; research only, no real Turnbook home.

Commands: prepare, replay, multisearch, extract, ledger, combined, report.
Raw sessions, model responses, and reconstructed code stay in ignored local/.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "research/runs/lme-multisearch-ledger-20261111"
BASE = ROOT / "research/runs/graph-v9.14-full500-mpnet8-gemma"
DATA = ROOT / "research/external/longmemeval/longmemeval_s_cleaned.json"
FROZEN = "51430cc"
SEED = 20261111
LOCAL = RUN / "local"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jl(path):
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        if path.exists()
        else []
    )


def questions():
    # Decode one object at a time; do not materialize the 500 full haystacks.
    wanted = set(json.loads((RUN / "subset.json").read_text(encoding="utf-8"))["question_ids"])
    text = DATA.read_text(encoding="utf-8")
    decoder, at = json.JSONDecoder(), 1
    while at < len(text):
        while text[at] in " \r\n\t,":
            at += 1
        if text[at] == "]":
            return
        row, at = decoder.raw_decode(text, at)
        if row["question_id"] in wanted:
            yield row


def setup():
    LOCAL.mkdir(parents=True, exist_ok=True)
    os.environ["TURNBOOK_HOME"] = str(LOCAL / "home")
    os.environ["GRAPH_MIND_HOME"] = str(LOCAL / "home")
    os.environ["TURNBOOK_MODEL"] = "gemma"
    os.environ["GRAPH_MIND_MODEL"] = "onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx"
    for name in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ]:
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.cpu_count = lambda: 4  # frozen harness uses cpu_count() // 2 for ONNX threads
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        handle = kernel.GetCurrentProcess()
        if not kernel.SetPriorityClass(handle, 0x4000):
            raise RuntimeError("Cannot set BelowNormal priority")
        # Also constrain native libraries that do not honor env thread limits.
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system))
        bits = [1 << i for i in range(64) if process.value & (1 << i)][:2]
        if len(bits) != 2 or not kernel.SetProcessAffinityMask(handle, sum(bits)):
            raise RuntimeError("Cannot set two-CPU affinity")


def frozen_modules():
    dest = LOCAL / "frozen"
    if not (dest / "src/graph_mind/mcp_server.py").exists():
        names = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", FROZEN, "src/graph_mind", "research"],
            cwd=ROOT,
            text=True,
        ).splitlines()
        names = [n for n in names if n.endswith(".py") and not n.startswith("research/runs/")]
        raw = subprocess.check_output(["git", "archive", "--format=tar", FROZEN, *names], cwd=ROOT)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(dest, filter="data")
    sys.path.insert(0, str(dest / "research"))
    sys.path.insert(0, str(dest / "src"))
    import graph_mind.context_packet as packet
    import graph_mind.local_embedder as embed
    import graph_mind.mcp_server as server
    import longmemeval_retrieval_executor as pipe
    import official_judge_v073 as judge
    import product_recall_eval as recall

    return pipe, recall, server, packet, embed, judge


def make_embedder():
    _, _, _, _, embed, _ = frozen_modules()
    cache = LOCAL / "embeddings.vec"
    seed = ROOT / (
        "research/runs/librarian-full500-120-round3-20261110/throwaway-home/quest"
        "ion.semantic-embed-embeddinggemma-300m-ONNX.vec"
    )
    if not cache.exists() and seed.exists():
        # Read-only snapshot of a settled cache; never write another run's paths.
        shutil.copytree(seed, cache)
    result = embed.LocalEmbedder(LOCAL / "embeddings.json")
    result.FLUSH_EVERY = 500
    result._load()
    assert result.model_name == "onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx"
    return result


def passages(packet):
    return [
        {
            "session_id": i["provenance"]["source_ref"].rsplit(":", 1)[0],
            "session_date": i["effective_at"],
            "speaker": i["title"].split(" ", 1)[0],
            "text": i["content"],
        }
        for i in packet["items"]
    ]


def build_store(q, embedder):
    pipe, recall, server, _, _, _ = frozen_modules()
    path = LOCAL / "stores" / f"{q['question_id']}.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        recall.fill(path, q)
    roles = {"user", "assistant"} if pipe.asks_assistant_history(q["question"]) else {"user"}
    embedder.embed(
        [
            t["content"][i : i + server.PIECE]
            for session in q["haystack_sessions"]
            for t in session
            if t["role"] in roles
            for i in range(0, len(t["content"]), server.PIECE)
            if t["content"][i : i + server.PIECE].strip()
        ]
    )
    return path


def recall_query(q, query, path, embedder):
    pipe, recall, server, packet, _, _ = frozen_modules()
    found = server.gather(
        path,
        query,
        as_of=recall.iso(q["question_date"]),
        limit=30,
        embedder=embedder,
        about_assistant=pipe.asks_assistant_history(q["question"]),
    )
    packed = packet.build_context_pack(found, max_chars=15000)
    return found, packed


def replay():
    pipe, _, _, _, _, _ = frozen_modules()
    embedder = make_embedder()
    base = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    answers = {r["question_id"]: r for r in jl(BASE / "answers.jsonl")}
    done = {r["question_id"] for r in jl(RUN / "baseline-replay.jsonl")}
    for q in questions():
        qid = q["question_id"]
        if qid in done:
            continue
        started = time.time()
        store = build_store(q, embedder)
        found, packed = recall_query(q, q["question"], store, embedder)
        generated = passages(packed)
        gold = [
            f"{sid}::{i}"
            for sid, session in zip(q["haystack_session_ids"], q["haystack_sessions"])
            for i, t in enumerate(session)
            if t.get("has_answer")
        ]
        # Frozen pipe.digest uses its original request serialization.
        body = pipe.answer_body(q, {}, [], None, None, base[qid]["passages"])
        record = {
            "question_id": qid,
            "first30_turn_ids": [t["turn_id"] for t in found["conversation_turns"]],
            "marked_turn_ids": gold,
            "first30_marked": [
                t["turn_id"] for t in found["conversation_turns"] if t["turn_id"] in gold
            ],
            "packed_marked": [i["id"] for i in packed["items"] if i["id"] in gold],
            "packet_exact": generated == base[qid]["passages"],
            "reader_request_exact": pipe.digest(body) == answers[qid]["request_sha256"],
            "original_packet_hash": digest(base[qid]["passages"]),
            "replayed_packet_hash": digest(generated),
            "seconds": round(time.time() - started, 2),
        }
        write(LOCAL / "replay" / f"{qid}.json", {"recalled": found, "packet": packed})
        with (RUN / "baseline-replay.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        embedder.flush()
        print(
            json.dumps(
                {
                    "qid": qid,
                    "packet_exact": record["packet_exact"],
                    "reader_exact": record["reader_request_exact"],
                    "seconds": record["seconds"],
                }
            ),
            flush=True,
        )


def ledger_subset():
    source = json.loads((RUN / "subset.json").read_text(encoding="utf-8"))
    control = sorted(random.Random(SEED).sample(source["baseline_right_control"], 19))
    obj = {
        "seed": SEED,
        "method": "random.Random(seed).sample(sorted baseline-right controls, 19)",
        "baseline_wrong": source["baseline_wrong"],
        "baseline_right_control": control,
        "question_ids": sorted(source["baseline_wrong"] + control),
    }
    path = RUN / "ledger-subset.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == obj
    else:
        write(path, obj)
    print("ledger subset frozen: 60", flush=True)


def classify():
    from lme_multisearch_ledger_annotations import ANNOTATIONS, BUCKETS

    review = json.loads((LOCAL / "wrong-review.json").read_text(encoding="utf-8"))
    packets = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    wide_path = ROOT / "research/runs/graph-v9.14-full500-mpnet8-gemma-c120k/spans.jsonl"
    wide = {r["question_id"]: r for r in jl(wide_path) if r["question_id"] == "1903aded"}
    records = []
    for r in review:
        qid, ps = r["id"], packets[r["id"]]["passages"]
        b, reason = ANNOTATIONS[qid]
        evidence = []
        for m in r["marked"]:
            spans = []
            for j in m["packet_indices"]:
                text = ps[j]["text"].strip()
                start = m["content"].find(text)
                spans.append(
                    {
                        "packet_index_1_based": j + 1,
                        "start_char": start,
                        "end_char": start + len(text),
                        "turn_chars": len(m["content"]),
                        "session_date": ps[j]["session_date"],
                    }
                )
            evidence.append({"source_turn_id": m["id"], "packet_spans": spans})
        row = {
            "question_id": qid,
            "question_type": "abstention" if qid.endswith("_abs") else r["type"],
            "bucket": BUCKETS[b],
            "decision_ko": reason,
            "baseline_reader_status": r["status"],
            "packet_items": len(ps),
            "packet_hash": digest(ps),
            "marked_turns": evidence,
            "confidence": "medium"
            if (
                qid
                in {
                    "51a45a95",
                    "bf659f65",
                    "7024f17c",
                    "gpt4_f420262d",
                    "gpt4_59149c78",
                    "1903aded",
                }
                or (b == 6 and qid not in {"08f4fc43", "370a8ff4"})
            )
            else "high",
        }
        if qid == "1903aded":
            big = wide[qid]["passages"]
            assert ps[:8] == big[:8]
            target = [
                i + 1
                for i, p in enumerate(big)
                if p["session_id"] == "answer_sharegpt_hA7AkP3_0"
                and p["speaker"] == "assistant"
                and "Transcriptionist" in p["text"]
            ]
            assert target == [15]
            row["first30_membership"] = "INFERRED_FROM_WIDE_CACHE_NOT_DIRECTLY_ATTESTED"
            row["wide_cache_evidence"] = {
                "path": str(wide_path.relative_to(ROOT)).replace("\\", "/"),
                "target_position_1_based": 15,
                "identical_prefix_items": 8,
                "caution_ko": (
                    "확장 후보 풀이 재순위 특성을 바꿀 수 있어 baseline의 최초 30개 순위를 "
                    "증명하지는 않는다."
                ),
            }
        elif b == 0:
            assert len(ps) == 30 and any(not m["packet_indices"] for m in r["marked"])
            row["first30_membership"] = "MISSING_REQUIRED_MARKED_TURN_IN_COMPLETE_30_ITEM_PACKET"
        records.append(row)
    assert len(records) == len(ANNOTATIONS) == 41
    counts = {b: sum(r["bucket"] == b for r in records) for b in BUCKETS}
    write(
        RUN / "wrong-buckets.json",
        {
            "stage": "offline manual diagnostic",
            "paid_calls": 0,
            "baseline_wrong_includes_one_unanswered": True,
            "bucket_counts": counts,
            "method_ko": (
                "원자료 has_answer 표식을 기준 packet의 동일 세션·역할·발췌 부분 문자열과 "
                "대조하고 캐시된 독자 답변·공식 "
                "판정·정답을 사람이 검토했다. 30개 전부 전달된 packet에서 표식 turn이 "
                "없으면 최초 30개 검색 누락으로 분류한다. "
                "turn은 검색됐으나 답이 있는 구간이 빠지면 포장/발췌 누락이다. 그 다음 "
                "시간 갱신·집계·날짜 계산·기타 독자 오류를 "
                "구분하고, 원자료·정답·판정 모순은 likely noise로 표시한다. 실제 원인을 "
                "실험으로 입증한 분류는 아니며 복합 "
                "원인에서는 먼저 확인된 원인 하나를 택했다. 1903aded의 pack 전 후보는 "
                "캐시에 없어 넓은 packet을 보조 증거로 "
                "썼다."
            ),
            "source_sha256": {
                name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
                for name in [
                    "questions.json",
                    "spans.jsonl",
                    "answers.jsonl",
                    "official-judge.jsonl",
                ]
            },
            "questions": records,
        },
    )
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)


def prepare():
    if (RUN / "subset.json").exists():
        print("subset already frozen", flush=True)
    else:
        public = json.loads((BASE / "questions.json").read_text(encoding="utf-8"))
        verdict = {
            r["question_id"]: r["label"] for r in jl(BASE / "official-judge.jsonl") if "label" in r
        }
        wrong = [q["question_id"] for q in public if not verdict.get(q["question_id"], False)]
        assert len(wrong) == 41
        strata = defaultdict(list)
        for q in public:
            if verdict.get(q["question_id"], False):
                strata["abstention" if "_abs" in q["question_id"] else q["question_type"]].append(
                    q["question_id"]
                )
        raw = {k: len(v) * 80 / 459 for k, v in strata.items()}
        allocation = {k: int(v) for k, v in raw.items()}
        for k in sorted(raw, key=lambda k: (-(raw[k] - allocation[k]), k))[
            : 80 - sum(allocation.values())
        ]:
            allocation[k] += 1
        rng, control = random.Random(SEED), []
        for typ in sorted(strata):
            control.extend(rng.sample(sorted(strata[typ]), allocation[typ]))
        ids = sorted(wrong + control)
        assert len(ids) == len(set(ids)) == 121
        write(
            RUN / "subset.json",
            {
                "seed": SEED,
                "method": (
                    "Hamilton proportional allocation among 459 baseline-right, sorted "
                    "strata/ids then random.Random(seed).sample"
                ),
                "baseline_wrong": wrong,
                "baseline_right_control": sorted(control),
                "right_stratum_counts": allocation,
                "question_ids": ids,
            },
        )
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    sessions, counts, review = {}, Counter(), []
    answers = {r["question_id"]: r for r in jl(BASE / "answers.jsonl")}
    packets = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    wrong = set(json.loads((RUN / "subset.json").read_text(encoding="utf-8"))["baseline_wrong"])
    for q in questions():
        qid = q["question_id"]
        marked = []
        for sid, date, turns in zip(
            q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]
        ):
            obj = {
                "session_id": sid,
                "session_date": date,
                "turns": [
                    {"id": f"{sid}::{i}", "role": t["role"], "content": t["content"]}
                    for i, t in enumerate(turns)
                ],
            }
            h = digest(obj)
            sessions[h] = obj
            for i, t in enumerate(turns):
                if t.get("has_answer"):
                    matches = [
                        j
                        for j, p in enumerate(packets[qid]["passages"])
                        if p["session_id"] == sid
                        and p["speaker"] == t["role"]
                        and p["text"].strip() in t["content"]
                    ]
                    marked.append(
                        {
                            "id": f"{sid}::{i}",
                            "content": t["content"],
                            "packet_indices": matches,
                            "packet_text": [packets[qid]["passages"][j]["text"] for j in matches],
                        }
                    )
        if qid in wrong:
            review.append(
                {
                    "id": qid,
                    "type": q["question_type"],
                    "question": q["question"],
                    "gold": q["answer"],
                    "answer": answers.get(qid, {}).get("result"),
                    "status": answers.get(qid, {}).get("status"),
                    "marked": marked,
                }
            )
        counts[q["question_type"]] += 1
    tokens = [len(enc.encode(json.dumps(s, ensure_ascii=False))) for s in sessions.values()]
    # Conservative planned output: 1,024 reasoning tokens + 1 row per user turn,
    # 80 tokens per compact row. Input includes prompt/schema overhead of 500.
    outputs = [1024 + 80 * sum(t["role"] == "user" for t in s["turns"]) for s in sessions.values()]
    estimate = {
        "session_count": len(sessions),
        "session_input_tokens": sum(tokens),
        "planned_extraction_output_tokens": sum(outputs),
        "extraction_estimate_usd": (sum(tokens) + len(tokens) * 500) * 0.25 / 1e6
        + sum(outputs) * 2 / 1e6,
        "reader_multisearch_upper_estimate_usd": 121 * (3 * 14000 * 0.25 + 3 * 1024 * 2) / 1e6,
        "ledger_and_combined_readers_estimate_usd": 121 * (4 * 18000 * 0.25 + 4 * 1024 * 2) / 1e6,
        "three_arm_judges_estimate_usd": 363 * (1500 * 2.5 + 10 * 10) / 1e6,
        "price_assumptions_per_million": {
            "gpt-5-mini": {"input": 0.25, "output": 2},
            "gpt-4o-2024-08-06": {"input": 2.5, "output": 10},
        },
        "by_type": counts,
        "no_paid_calls": True,
    }
    estimate["planned_total_usd"] = sum(
        v for k, v in estimate.items() if k.endswith("estimate_usd")
    )
    write(RUN / "preflight.json", estimate)
    write(LOCAL / "sessions.json", sessions)
    write(LOCAL / "wrong-review.json", review)
    print(json.dumps(estimate, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "prepare",
            "replay",
            "ledger-subset",
            "classify",
            "plan",
            "dry-run",
            "run",
            "extract",
            "batch-submit",
            "batch-collect",
            "report",
        ],
    )
    parser.add_argument(
        "--arm", choices=["multisearch", "ledger", "combined"], default="multisearch"
    )
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="future explicit authorization only; absent means no network",
    )
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--batch-id")
    args = parser.parse_args()
    setup()
    if args.stage in {"prepare", "replay", "ledger-subset", "classify"}:
        {
            "prepare": prepare,
            "replay": replay,
            "ledger-subset": ledger_subset,
            "classify": classify,
        }[args.stage]()
    else:
        from lme_multisearch_ledger_runtime import dispatch

        dispatch(args)
