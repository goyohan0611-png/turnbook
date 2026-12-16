"""Deferred experiment runtime. Network is disabled unless --allow-paid is explicit.

All prompts, responses, extracted facts and extra packets live under ignored local/.
This module must never import the offline error annotations into model prompts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen
import ast
import copy
import hashlib
import json
import math
import os
import subprocess
import uuid

from lme_multisearch_ledger import (
    BASE,
    FROZEN,
    LOCAL,
    ROOT,
    RUN,
    build_store,
    digest,
    jl,
    make_embedder,
    passages,
    questions,
    recall_query,
    write,
)

READER = "gpt-5-mini"
JUDGE = "gpt-4o-2024-08-06"
CAP = 15.0
PRICES = {READER: (0.25, 2.0), JUDGE: (2.5, 10.0)}  # USD / million; explicit legacy assumptions
LEDGER_LABEL = "extraction by gpt-5-mini, not the product path"
SEARCH_RULE = """You may answer from the supplied evidence or call search_memory with a query
you choose to obtain more evidence. Each search returns another bounded packet from the same
memory store. You may request at most two additional searches. Use only supplied evidence;
when it is insufficient, abstain. Return the answer using the existing JSON schema."""
SEARCH_TOOL = {
    "type": "function",
    "name": "search_memory",
    "description": "Search the same conversation memory and return a bounded evidence packet.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}
EXTRACTION_PROMPT = """Extract dated user events and facts from one conversation session.
Return compact atomic rows with date, subject, attribute (action or property), value, and
source_turn_id. Preserve distinct events, quantities, names, changes, preferences and plans.
Use only information the user states; assistant turns may resolve references but are not
independent evidence of user facts. Resolve relative dates against session_date when clear;
otherwise date is null. A state without another effective date may use session_date.
Do not infer completion from plans, invent dates, merge distinct events, or replace uncertainty
with certainty. Every source_turn_id must be an actual user turn in this input. Include facts
regardless of topic. No question, answer, relevance label, or benchmark marker is supplied.
Use concise values and return an empty rows array if there are no user events or facts."""
ROW_FIELDS = ("date", "subject", "attribute", "value", "source_turn_id")
ROW_SCHEMA = {
    "type": "object",
    "properties": {
        k: {"type": ["string", "null"] if k == "date" else "string"} for k in ROW_FIELDS
    },
    "required": list(ROW_FIELDS),
    "additionalProperties": False,
}


def tokens(obj):
    import tiktoken

    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return len(tiktoken.get_encoding("o200k_base").encode(text))


def request_digest(body):
    return hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Protocol:
    """Load only the frozen prompt/schema/functions, without importing a product service."""

    def __init__(self):
        paths = ["research/longmemeval_retrieval_executor.py", "research/official_judge_v073.py"]
        ns = {"json": json}
        constants = {
            "ANSWER_PROMPT",
            "ANSWER_SCHEMA",
            "AGGREGATE_OPERATORS",
            "AGGREGATE_RULE",
            "AGGREGATE_SCHEMA",
            "READER_MODEL",
        }
        for path in paths:
            source = subprocess.check_output(["git", "show", f"{FROZEN}:{path}"], cwd=ROOT).decode(
                "utf-8"
            )
            tree = ast.parse(source)
            keep = [
                n
                for n in tree.body
                if (
                    isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id in constants for t in n.targets)
                )
                or (
                    isinstance(n, ast.FunctionDef)
                    and n.name in {"answer_body", "get_anscheck_prompt"}
                )
            ]
            exec(compile(ast.Module(body=keep, type_ignores=[]), f"{FROZEN}:{path}", "exec"), ns)
        self.ns = ns

    def reader(self, q, packet):
        return self.ns["answer_body"](q, {}, [], None, None, packet)

    def judge(self, q, answer):
        qtype = q["question_id"] if "_abs" in q["question_id"] else q["question_type"]
        prompt = self.ns["get_anscheck_prompt"](
            qtype, q["question"], str(q["answer"]), answer or "UNKNOWN"
        )
        return {
            "model": JUDGE,
            "messages": [{"role": "user", "content": prompt}],
            "n": 1,
            "temperature": 0,
            "max_tokens": 10,
        }


def text_response(raw):
    return "".join(
        p.get("text", "")
        for item in raw.get("output", [])
        if item.get("type") == "message"
        for p in item.get("content", [])
        if p.get("type") == "output_text"
    )


def extraction_body(session):
    users = sum(t["role"] == "user" for t in session["turns"])
    return {
        "model": READER,
        "store": False,
        "reasoning": {"effort": "low"},
        "input": [
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": json.dumps(session, ensure_ascii=False)},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "event_ledger",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"rows": {"type": "array", "items": ROW_SCHEMA}},
                    "required": ["rows"],
                    "additionalProperties": False,
                },
            }
        },
        "max_output_tokens": min(16384, 1024 + 80 * users),
    }


def validate_rows(session, result):
    allowed = {t["id"] for t in session["turns"] if t["role"] == "user"}
    if not isinstance(result, dict) or not isinstance(result.get("rows"), list):
        raise ValueError("INVALID_LEDGER_RESPONSE")
    rows = []
    for r in result["rows"]:
        if set(r) != set(ROW_FIELDS) or r["source_turn_id"] not in allowed:
            raise ValueError("INVALID_LEDGER_SOURCE_OR_FIELDS")
        if any(not isinstance(r[k], str) or not r[k].strip() for k in ROW_FIELDS if k != "date"):
            raise ValueError("INVALID_LEDGER_VALUE")
        if r["date"] is not None:
            date.fromisoformat(r["date"])
        rows.append({**r, "session_date": session["session_date"]})
    return rows


def save_ledger_rows(h, session, raw):
    if raw.get("status") not in {None, "completed"}:
        raise ValueError(
            "INCOMPLETE_EXTRACTION_CACHED: inspect output budget; never silently omit a session"
        )
    rows = validate_rows(session, json.loads(text_response(raw)))
    write(
        LOCAL / "ledger-rows" / f"{h}.json",
        {
            "session_hash": h,
            "extraction_request_sha256": digest(extraction_body(session)),
            "extraction": LEDGER_LABEL,
            "rows": rows,
        },
    )
    return rows


def ledger_table(rows):
    # JSON-per-cell avoids corrupting table boundaries with pipes or embedded newlines.
    header = LEDGER_LABEL + "\n" + "\t".join((*ROW_FIELDS, "session_date"))
    return (
        header
        + "\n"
        + "\n".join(
            "\t".join(
                json.dumps(r.get(k), ensure_ascii=False) for k in (*ROW_FIELDS, "session_date")
            )
            for r in rows
        )
    )


def retrieve_rows(query, rows, embedder, limit=40):
    if not rows:
        return []
    import numpy as np

    texts = [json.dumps({k: r[k] for k in ROW_FIELDS}, ensure_ascii=False) for r in rows]
    vectors = np.asarray(embedder.embed(texts), dtype=np.float32)
    q = np.asarray(embedder.embed_query(query), dtype=np.float32)
    denom = np.maximum(np.linalg.norm(vectors, axis=1) * np.linalg.norm(q), 1e-12)
    scores = vectors @ q / denom
    ranked = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), digest(rows[i])))[:limit]
    return [rows[i] for i in ranked]


class BudgetExceeded(RuntimeError):
    pass


class CachedAPI:
    """Exact request cache. Pending/uncertain requests reserve their full cost.

    No automatic transport retries: an ambiguous timeout might already be billable.
    Tests inject a transport and never read a key or access the network.
    """

    def __init__(self, directory=LOCAL / "calls", allow_paid=False, cap=CAP, transport=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.allow_paid, self.cap, self.transport = allow_paid, cap, transport
        self.journal = self.directory / "cost.jsonl"

    def spent(self):
        latest = {r["event_id"]: r for r in jl(self.journal)}
        return sum(r["reserved_or_actual_usd"] for r in latest.values())

    def record(self, row):
        with self.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    @staticmethod
    def price(body, input_tokens, output_tokens, discount=1):
        rate = PRICES[body["model"]]
        return discount * (input_tokens * rate[0] + output_tokens * rate[1]) / 1e6

    def ceiling(self, body, discount=1):
        return self.price(
            body,
            math.ceil(tokens(body) * 1.1) + 64,
            body.get("max_output_tokens", body.get("max_tokens", 10)),
            discount,
        )

    def reserve(self, amount, identity):
        if not self.allow_paid:
            raise RuntimeError(
                "PAID_CALLS_DISABLED: supply --allow-paid only after new authorization"
            )
        if self.spent() + amount > self.cap:
            raise BudgetExceeded(
                f"USD {self.spent():.4f} + reserved {amount:.4f} > cap {self.cap:.2f}"
            )
        row = {
            "event_id": str(uuid.uuid4()),
            "identity": identity,
            "state": "pending",
            "reserved_or_actual_usd": amount,
            "mock": self.transport is not None,
        }
        self.record(row)
        return row

    def finish(self, reservation, amount):
        self.record({**reservation, "state": "settled", "reserved_or_actual_usd": amount})

    def http(self, method, path, body=None, content_type="application/json"):
        if not self.allow_paid:
            raise RuntimeError("NETWORK_DISABLED")
        if self.transport is not None:
            return self.transport(method, path, body, content_type)
        if "OPENAI_API_KEY" not in os.environ:
            # Secret is read only into the process environment; never persisted or printed.
            os.environ["OPENAI_API_KEY"] = (
                Path(r"C:\Users\User\.secrets\openai-key.txt").read_text(encoding="utf-8").strip()
            )
        payload = (
            body
            if isinstance(body, bytes)
            else json.dumps(body).encode()
            if body is not None
            else None
        )
        req = Request(
            "https://api.openai.com" + path,
            data=payload,
            method=method,
            headers={
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": content_type,
            },
        )
        with urlopen(req, timeout=180) as response:
            raw = response.read()
        return raw if path.endswith("/content") else json.loads(raw)

    def cache_path(self, path, body):
        return self.directory / f"{digest({'endpoint': path, 'body': body})}.json"

    def call(self, body, path="/v1/responses"):
        cache = self.cache_path(path, body)
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))["response"]
        identity = {"endpoint": path, "request_hash": digest(body)}
        latest = {r["event_id"]: r for r in jl(self.journal)}
        if any(r["state"] == "pending" and r.get("identity") == identity for r in latest.values()):
            raise RuntimeError("AMBIGUOUS_PRIOR_CALL: audit the pending request before any retry")
        reservation = self.reserve(self.ceiling(body), identity)
        raw = self.http("POST", path, body)
        # Cache the raw response before parsing. Even incomplete output is never repurchased.
        write(cache, {"request": body, "response": raw, "reservation": reservation})
        usage = raw.get("usage", {})
        actual = self.price(
            body,
            usage.get("input_tokens", usage.get("prompt_tokens", 0)),
            usage.get("output_tokens", usage.get("completion_tokens", 0)),
        )
        # Missing usage is an uncertain bill: keep the full reservation.
        self.finish(reservation, actual if usage else reservation["reserved_or_actual_usd"])
        return raw


def run_question(protocol, q, first, respond, search=None, rows=None, multisearch=False):
    body = protocol.reader(q, first)
    original = body["input"][1]["content"]
    added = 0
    if rows is not None:
        supplied = json.loads(original)
        supplied["event_ledger_table"] = ledger_table(rows)
        body["input"][1]["content"] = json.dumps(supplied, ensure_ascii=False)
        added = tokens(body["input"][1]["content"]) - tokens(original)
        body["input"][0]["content"] += (
            "\nAn event_ledger_table, when supplied, is extracted evidence with "
            "source turn ids. Use it with the passages; it may contain extraction "
            "errors."
        )
    if multisearch:
        if search is None:
            raise ValueError("SEARCH_CALLBACK_REQUIRED")
        body["input"][0]["content"] += "\n" + SEARCH_RULE
        body.update(
            tools=[SEARCH_TOOL], parallel_tool_calls=False, include=["reasoning.encrypted_content"]
        )
    packet_tokens, searches, hashes = tokens(first), 1, []
    usage = {"input_tokens": 0, "output_tokens": 0}
    models, response_ids = [], []
    status, result = "parse_failure", None
    for round_ in range(3 if multisearch else 1):
        if round_ == 2:
            body["tool_choice"] = "none"
        raw = respond(copy.deepcopy(body))
        models.append(raw.get("model"))
        response_ids.append(raw.get("id"))
        for k in usage:
            usage[k] += raw.get("usage", {}).get(k, 0)
        calls = [i for i in raw.get("output", []) if i.get("type") == "function_call"]
        if not calls:
            try:
                result = json.loads(text_response(raw))
                if (
                    set(result) != {"answer", "abstained"}
                    or not isinstance(result["answer"], str)
                    or not isinstance(result["abstained"], bool)
                ):
                    raise ValueError("INVALID_ANSWER_SCHEMA")
                status = "ok"
            except (ValueError, TypeError):
                result = None
            break
        if not multisearch or round_ == 2 or len(calls) != 1:
            raise ValueError("SEARCH_LIMIT_OR_PROTOCOL_VIOLATION")
        call = calls[0]
        args = json.loads(call["arguments"])
        if (
            call.get("name") != "search_memory"
            or set(args) != {"query"}
            or not isinstance(args["query"], str)
            or not args["query"].strip()
        ):
            raise ValueError("INVALID_SEARCH_REQUEST")
        extra = search(args["query"])
        hashes.append(digest({"query": args["query"], "packet": extra}))
        searches += 1
        packet_tokens += tokens(extra)
        body["input"] += raw["output"]
        body["input"].append(
            {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": json.dumps({"evidence_passages": extra}, ensure_ascii=False),
            }
        )
    return {
        "question_id": q["question_id"],
        "status": status,
        "answer": result["answer"] if result else None,
        "abstained": result["abstained"] if result else None,
        "number_of_searches": searches,
        "total_packet_tokens": packet_tokens,
        "added_ledger_tokens": added,
        "total_evidence_tokens": packet_tokens + added,
        "reader_usage": usage,
        "reader_models": models,
        "reader_response_ids": response_ids,
        "extra_search_hashes": hashes,
        "first_packet_hash": digest(first),
    }


def selected_ids(ledger=False):
    return json.loads(
        (RUN / ("ledger-subset.json" if ledger else "subset.json")).read_text(encoding="utf-8")
    )["question_ids"]


def public_questions():
    return {
        r["question_id"]: r
        for r in json.loads((BASE / "questions.json").read_text(encoding="utf-8"))
    }


def source_sessions():
    wanted = set(selected_ids(True))
    sessions, mapping = {}, {}
    for q in questions():
        if q["question_id"] not in wanted:
            continue
        hashes = []
        for sid, dt, turns in zip(
            q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]
        ):
            obj = {
                "session_id": sid,
                "session_date": dt,
                "turns": [
                    {"id": f"{sid}::{i}", "role": t["role"], "content": t["content"]}
                    for i, t in enumerate(turns)
                ],
            }
            h = digest(obj)
            sessions[h] = obj
            hashes.append(h)
        mapping[q["question_id"]] = hashes
    write(LOCAL / "ledger-sessions.json", sessions)
    write(LOCAL / "ledger-question-sessions.json", mapping)
    return sessions, mapping


def cost_plan():
    sessions, _ = source_sessions()
    api = CachedAPI()
    pending = [
        extraction_body(s)
        for s in sessions.values()
        if not api.cache_path("/v1/responses", extraction_body(s)).exists()
    ]
    extraction_standard = sum(api.ceiling(body) for body in pending)
    n, ledger_n = len(selected_ids()), len(selected_ids(True))
    remaining_counts = {
        arm: len(
            set(selected_ids(arm != "multisearch"))
            - {r["question_id"] for r in jl(RUN / f"{arm}.jsonl") if not r.get("mock", True)}
        )
        for arm in ["multisearch", "ledger", "combined"]
    }
    multi = remaining_counts["multisearch"] * (3 * 14000 * 0.25 + 3 * 1024 * 2) / 1e6
    ledger_readers = (
        remaining_counts["ledger"] * (18000 * 0.25 + 1024 * 2)
        + remaining_counts["combined"] * (3 * 18000 * 0.25 + 3 * 1024 * 2)
    ) / 1e6
    judges = sum(remaining_counts.values()) * (1500 * 2.5 + 10 * 10) / 1e6
    remaining = multi + ledger_readers + judges
    obj = {
        "measurement_status": "DEFERRED_NO_PAID_CALLS"
        if not jl(api.journal)
        else "ESTIMATE_NOT_RESULT",
        "multisearch_questions": n,
        "ledger_questions": ledger_n,
        "unique_ledger_sessions": len(sessions),
        "pending_extraction_sessions": len(pending),
        "remaining_arm_questions": remaining_counts,
        "already_accounted_usd": api.spent(),
        "legacy_price_assumptions_per_million": PRICES,
        "price_note_ko": (
            "GPT-5-mini 입력/출력 0.25/2달러, GPT-4o snapshot 2.5/10달러 및 Batch 50% 가정. 현재 "
            "청구 가격·모델 가용성은 유료 실행 전에 재확인 필요."
        ),
        "input_estimator": "o200k_base over serialized request * 1.1 + 64",
        "extraction_output_budget": (
            "min(16384, 1024 + 80 * number_of_user_turns), includes reasoning"
        ),
        "step_0_usd": 0,
        "multisearch_reader_ceiling_estimate_usd": multi,
        "ledger_and_combined_reader_ceiling_estimate_usd": ledger_readers,
        "all_judges_estimate_usd": judges,
        "extraction_standard_ceiling_estimate_usd": extraction_standard,
        "extraction_batch_ceiling_estimate_usd": extraction_standard / 2,
        "total_standard_estimate_usd": api.spent() + remaining + extraction_standard,
        "total_batch_estimate_usd": api.spent() + remaining + extraction_standard / 2,
        "cap_usd": CAP,
        "standard_fits": api.spent() + remaining + extraction_standard <= CAP,
        "batch_fits": api.spent() + remaining + extraction_standard / 2 <= CAP,
        "policy_ko": (
            "현재 유료 호출 금지. 추후 승인 후에도 ledger 단계 직전에 기지출을 포함해 "
            "재산정하고 15달러 초과면 대조군부터 줄여 "
            "ledger-subset amendment를 별도 기록하고 중단·보고한다. 자동으로 표본을 바꾸지 않는다."
        ),
        "user_turns_per_session": {
            "mean": sum(sum(t["role"] == "user" for t in s["turns"]) for s in sessions.values())
            / max(1, len(sessions)),
            "max": max(sum(t["role"] == "user" for t in s["turns"]) for s in sessions.values()),
        },
    }
    write(RUN / "cost-estimate.json", obj)
    return obj


def verify_protocol(protocol):
    qs = public_questions()
    packets = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    answers = {r["question_id"]: r for r in jl(BASE / "answers.jsonl")}
    mismatches = [
        qid
        for qid in selected_ids()
        if request_digest(protocol.reader(qs[qid], packets[qid]["passages"]))
        != answers[qid]["request_sha256"]
    ]
    if mismatches:
        raise RuntimeError("FROZEN_BASELINE_READER_MISMATCH: " + ",".join(mismatches))
    return {
        "verified_reader_requests": len(selected_ids()),
        "mismatches": 0,
        "reader": READER,
        "judge": JUDGE,
        "reader_max_output_tokens": 1024,
        "reader_reasoning": "low",
        "judge_temperature": 0,
        "judge_max_tokens": 10,
        "frozen_code_commit": FROZEN,
    }


def mocked_response(body):
    tool_outputs = sum(i.get("type") == "function_call_output" for i in body["input"])
    if "tools" in body and tool_outputs < 2 and body.get("tool_choice") != "none":
        return {
            "output": [
                {
                    "type": "function_call",
                    "name": "search_memory",
                    "arguments": json.dumps({"query": f"mock search {tool_outputs + 1}"}),
                    "call_id": f"mock-{tool_outputs}",
                }
            ],
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    return {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": '{"answer":"MOCK ONLY","abstained":false}'}
                ],
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


def dry_run():
    protocol = Protocol()
    verified = verify_protocol(protocol)
    qs = public_questions()
    packets = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    counts = Counter()
    for arm, ids in [
        ("multisearch", selected_ids()),
        ("ledger", selected_ids(True)),
        ("combined", selected_ids(True)),
    ]:
        for qid in ids:
            first = packets[qid]["passages"]
            result = run_question(
                protocol,
                qs[qid],
                first,
                mocked_response,
                search=lambda query: first,
                rows=[] if arm != "multisearch" else None,
                multisearch=arm != "ledger",
            )
            assert result["status"] == "ok" and result["number_of_searches"] == (
                1 if arm == "ledger" else 3
            )
            # Build and mock the exact judge payload; never grade or store real verdicts.
            body = protocol.judge(qs[qid], result["answer"])
            assert body["model"] == JUDGE and body["temperature"] == 0 and body["max_tokens"] == 10
            raw_judge = {"choices": [{"message": {"content": "Yes"}}]}
            assert "yes" in raw_judge["choices"][0]["message"]["content"].lower()
            counts[arm] += 1
    obj = {
        **verified,
        "mode": "MOCK_ONLY_NOT_MEASUREMENT",
        "questions_exercised_per_arm": counts,
        "network_calls": 0,
        "paid_calls": 0,
        "usd": 0,
        "model_or_embedding_loaded": False,
        "mock_retrieval": "returns frozen first packet; does not exercise ONNX or product recall",
    }
    write(RUN / "dry-run.json", obj)
    return obj


def extraction(allow_paid, batch=False):
    if not allow_paid:
        raise RuntimeError("PAID_CALLS_DISABLED")
    # Re-estimate immediately before extraction, including all planned reader/judge work.
    plan = cost_plan()
    api = CachedAPI(allow_paid=True)
    estimate = plan["total_batch_estimate_usd" if batch else "total_standard_estimate_usd"]
    if estimate > CAP:
        raise BudgetExceeded(
            (
                "Ledger estimate exceeds cap; cut controls, record amendment and report "
                "before continuing"
            )
        )
    sessions = json.loads((LOCAL / "ledger-sessions.json").read_text(encoding="utf-8"))
    # Materialize already cached calls before preparing a new batch. Prompt changes
    # invalidate derived rows because the exact request hash is retained with them.
    for h, session in sessions.items():
        cache = api.cache_path("/v1/responses", extraction_body(session))
        if cache.exists():
            save_ledger_rows(h, session, json.loads(cache.read_text(encoding="utf-8"))["response"])
    if batch:
        path = LOCAL / "extraction-batch.jsonl"
        requests = []
        for h, session in sessions.items():
            body = extraction_body(session)
            if not api.cache_path("/v1/responses", body).exists():
                requests.append(
                    {"custom_id": h, "method": "POST", "url": "/v1/responses", "body": body}
                )
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests), encoding="utf-8"
        )
        return {
            "pending_sessions": len(requests),
            "batch_request_path": str(path),
            "submitted": False,
        }
    for h, session in sessions.items():
        path = LOCAL / "ledger-rows" / f"{h}.json"
        raw = api.call(extraction_body(session))
        save_ledger_rows(h, session, raw)
    return {"sessions": len(sessions), "state": "complete"}


def batch_submit(allow_paid):
    if not allow_paid:
        raise RuntimeError("PAID_CALLS_DISABLED")
    state_path = LOCAL / "batch-state.json"
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    prepared = extraction(True, batch=True)
    requests = jl(Path(prepared["batch_request_path"]))
    if not requests:
        return {"state": "all calls cached"}
    # A recorded batch can only be collected, not submitted again on resume.
    api = CachedAPI(allow_paid=True)
    reservation = api.reserve(
        sum(api.ceiling(r["body"], 0.5) for r in requests),
        {
            "kind": "ledger_batch",
            "request_file_hash": hashlib.sha256(
                Path(prepared["batch_request_path"]).read_bytes()
            ).hexdigest(),
        },
    )
    boundary = "lme-" + uuid.uuid4().hex
    raw = Path(prepared["batch_request_path"]).read_bytes()
    multipart = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\n'
            f'batch\r\n--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="extraction.jsonl"\r\nContent-Type: application/jsonl\r\n\r\n'
        ).encode()
        + raw
        + f"\r\n--{boundary}--\r\n".encode()
    )
    uploaded = api.http("POST", "/v1/files", multipart, "multipart/form-data; boundary=" + boundary)
    # Persist the upload and reservation before the potentially billable submit request.
    state = {"input_file_id": uploaded["id"], "reservation": reservation, "state": "submit_pending"}
    write(state_path, state)
    response = api.http(
        "POST",
        "/v1/batches",
        {"input_file_id": uploaded["id"], "endpoint": "/v1/responses", "completion_window": "24h"},
    )
    state.update(batch_id=response["id"], state="submitted")
    write(state_path, state)
    return state


def batch_collect(allow_paid, batch_id=None):
    if not allow_paid:
        raise RuntimeError("NETWORK_DISABLED")
    api = CachedAPI(allow_paid=True)
    state_path = LOCAL / "batch-state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["state"] == "collected":
        return state
    batch_id = batch_id or state.get("batch_id")
    if not batch_id:
        raise RuntimeError(
            "AMBIGUOUS_SUBMIT: inspect batches for the saved input_file_id; do not resubmit"
        )
    status = api.http("GET", "/v1/batches/" + batch_id)
    if status["status"] not in {"completed", "failed", "cancelled", "expired"}:
        return {
            "batch_id": batch_id,
            "status": status["status"],
            "next": "collect later; no polling loop",
        }
    sessions = json.loads((LOCAL / "ledger-sessions.json").read_text(encoding="utf-8"))
    pending = {r["custom_id"]: r["body"] for r in jl(LOCAL / "extraction-batch.jsonl")}
    actual, completed, accounted, failures = 0.0, set(), set(), []
    if status.get("output_file_id"):
        rawfile = api.http("GET", "/v1/files/" + status["output_file_id"] + "/content")
        (LOCAL / "extraction-batch-output.jsonl").write_bytes(rawfile)
        for row in [json.loads(line) for line in rawfile.decode().split("\n") if line.strip()]:
            h = row["custom_id"]
            response = row.get("response") or {}
            if response.get("status_code") != 200:
                failures.append(h)
                continue
            raw, body = response["body"], pending[h]
            write(
                api.cache_path("/v1/responses", body),
                {"request": body, "response": raw, "batch_id": batch_id},
            )
            usage = raw.get("usage", {})
            actual += (
                api.price(body, usage.get("input_tokens", 0), usage.get("output_tokens", 0), 0.5)
                if usage
                else api.ceiling(body, 0.5)
            )
            accounted.add(h)
            try:
                save_ledger_rows(h, sessions[h], raw)
                completed.add(h)
            except (ValueError, TypeError, KeyError):
                failures.append(h)
    # Failed/missing outputs can have uncertain cost: keep their upper reservation.
    missing = set(pending) - completed - set(failures)
    actual += sum(api.ceiling(pending[h], 0.5) for h in set(pending) - accounted)
    api.finish(state["reservation"], actual)
    state.update(
        state="collected",
        status=status["status"],
        completed_sessions=len(completed),
        failed_or_missing_sessions=sorted(set(failures) | missing),
    )
    write(state_path, state)
    return state


def execute_arm(arm, allow_paid):
    if not allow_paid:
        raise RuntimeError("PAID_CALLS_DISABLED")
    protocol = Protocol()
    verify_protocol(protocol)
    api = CachedAPI(allow_paid=True)
    is_ledger, is_multi = arm != "multisearch", arm != "ledger"
    plan = cost_plan()
    if api.spent() + plan["multisearch_reader_ceiling_estimate_usd"] > CAP:
        raise BudgetExceeded("Re-estimate before this reader step")
    packets = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    qs = public_questions()
    ids = selected_ids(is_ledger)
    mapping = (
        json.loads((LOCAL / "ledger-question-sessions.json").read_text(encoding="utf-8"))
        if is_ledger
        else {}
    )
    if is_ledger:
        missing = {
            h
            for qid in ids
            for h in mapping[qid]
            if not (LOCAL / "ledger-rows" / f"{h}.json").exists()
        }
        if missing:
            raise RuntimeError(
                f"INCOMPLETE_LEDGER: {len(missing)} sessions missing; no partial arm allowed"
            )
        sessions = json.loads((LOCAL / "ledger-sessions.json").read_text(encoding="utf-8"))
        for h in {h for qid in ids for h in mapping[qid]}:
            saved = json.loads((LOCAL / "ledger-rows" / f"{h}.json").read_text(encoding="utf-8"))
            if saved.get("extraction_request_sha256") != digest(extraction_body(sessions[h])):
                raise ValueError("STALE_DERIVED_LEDGER_ROWS: rebuild from exact call cache")
    done = {r["question_id"] for r in jl(RUN / f"{arm}.jsonl")}
    embedder = None
    full = None
    for qid in ids:
        if qid in done:
            continue
        q, store = qs[qid], None

        def search(query):
            nonlocal embedder, full, store
            if embedder is None:
                embedder = make_embedder()
            if full is None:
                full = {r["question_id"]: r for r in questions()}
            if store is None:
                store = build_store(full[qid], embedder)
            _, pack = recall_query(full[qid], query, store, embedder)
            result = passages(pack)
            write(
                LOCAL / "extra-packets" / f"{qid}-{digest(query)}.json",
                {"query": query, "packet": pack},
            )
            return result

        rows = None
        if is_ledger:
            all_rows = [
                r
                for h in mapping[qid]
                for r in json.loads(
                    (LOCAL / "ledger-rows" / f"{h}.json").read_text(encoding="utf-8")
                )["rows"]
            ]
            if embedder is None:
                embedder = make_embedder()
            rows = retrieve_rows(q["question"], all_rows, embedder)
            write(
                LOCAL / "ledger-packets" / f"{qid}.json", {"extraction": LEDGER_LABEL, "rows": rows}
            )
        result = run_question(
            protocol, q, packets[qid]["passages"], api.call, search, rows, is_multi
        )
        if result["status"] == "ok":
            judge = api.call(protocol.judge(q, result["answer"]), "/v1/chat/completions")
            verdict = judge["choices"][0]["message"]["content"]
            result.update(
                judge_verdict="yes" in verdict.lower(),
                judge_raw=verdict,
                judge_model=judge.get("model", JUDGE),
                judge_response_id=judge.get("id"),
            )
        else:
            result.update(
                judge_verdict=False,
                judge_model=JUDGE,
                judge_note="unanswered counts wrong; no judge API call",
            )
        result.update(
            arm=arm, type="abstention" if qid.endswith("_abs") else q["question_type"], mock=False
        )
        with (RUN / f"{arm}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        if embedder:
            embedder.flush()
    return {"arm": arm, "completed": len(ids), "cost_upper_accounted_usd": api.spent()}


def mcnemar(gain, loss):
    n = gain + loss
    return (
        min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n) if n else 1.0
    )


def report():
    qs = public_questions()
    labels = {
        r["question_id"]: r["label"] for r in jl(BASE / "official-judge.jsonl") if "label" in r
    }
    packets = {r["question_id"]: r for r in jl(BASE / "spans.jsonl")}
    buckets = {
        r["question_id"]: r["bucket"]
        for r in json.loads((RUN / "wrong-buckets.json").read_text(encoding="utf-8"))["questions"]
    }

    def stats(rows):
        gain = sum(r["judge_verdict"] and not labels.get(r["question_id"], False) for r in rows)
        loss = sum(not r["judge_verdict"] and labels.get(r["question_id"], False) for r in rows)
        return {
            "n": len(rows),
            "wrong_to_right": gain,
            "right_to_wrong": loss,
            "mcnemar_exact_two_sided_p": mcnemar(gain, loss),
            "mean_packet_tokens": sum(r["total_packet_tokens"] for r in rows) / len(rows),
            "mean_added_ledger_tokens": sum(r.get("added_ledger_tokens", 0) for r in rows)
            / len(rows),
            "mean_searches": sum(r["number_of_searches"] for r in rows) / len(rows),
        }

    result = {
        "not_accuracy": True,
        "baseline_reference": "459/500 external baseline; subset is selected diagnostically",
        "extraction_label": LEDGER_LABEL,
        "arms": {},
    }
    for arm in ["multisearch", "ledger", "combined"]:
        rows = jl(RUN / f"{arm}.jsonl")
        ids = set(selected_ids(arm != "multisearch"))
        if not rows:
            result["arms"][arm] = {"state": "NOT_RUN", "planned_n": len(ids)}
            continue
        if (
            {r["question_id"] for r in rows} != ids
            or len(rows) != len(ids)
            or any(r.get("mock", True) for r in rows)
        ):
            raise RuntimeError("PARTIAL_OR_MOCK_RESULTS: no comparison report")
        grouped_type, grouped_bucket = defaultdict(list), defaultdict(list)
        for r in rows:
            qid = r["question_id"]
            grouped_type["abstention" if qid.endswith("_abs") else qs[qid]["question_type"]].append(
                r
            )
            grouped_bucket[buckets.get(qid, "baseline-right control")].append(r)
        baseline_rows = [
            {
                "question_id": qid,
                "judge_verdict": labels.get(qid, False),
                "number_of_searches": 1,
                "total_packet_tokens": tokens(packets[qid]["passages"]),
            }
            for qid in ids
        ]
        result["arms"][arm] = {
            "state": "complete",
            "overall": stats(rows),
            "matched_cached_baseline": stats(baseline_rows),
            "by_type": {k: stats(v) for k, v in grouped_type.items()},
            "by_bucket": {k: stats(v) for k, v in grouped_bucket.items()},
        }
    write(RUN / "arm-report.json", result)
    return result


def dispatch(args):
    if args.stage == "plan":
        out = cost_plan()
    elif args.stage == "dry-run":
        out = dry_run()
    elif args.stage == "run":
        out = execute_arm(args.arm, args.allow_paid)
    elif args.stage == "extract":
        out = extraction(args.allow_paid, args.batch)
    elif args.stage == "batch-submit":
        out = batch_submit(args.allow_paid)
    elif args.stage == "batch-collect":
        out = batch_collect(args.allow_paid, args.batch_id)
    elif args.stage == "report":
        out = report()
    else:
        raise ValueError(args.stage)
    # Never print full cached responses, source sessions, extracted rows, or secrets.
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
