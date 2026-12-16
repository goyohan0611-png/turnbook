"""Historical full500 reader / judge, optional gpt-6-luna second judge, auditable usage.

No credential discovery: --key-file must name the file explicitly provided by the user.
The file and key are never copied, printed, placed in arguments to children or persisted.
The historical primary judge must work; an unavailable optional second judge is recorded.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib import error, request
import argparse
import hashlib
import json
import os
import time
import uuid

import librarian_full500 as harness

READER, JUDGE = "gpt-5-mini", "gpt-4o-2024-08-06"
SECONDARY = "gpt-6-luna"


class OptionalJudgeUnavailable(RuntimeError):
    pass


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def setup(args):
    home = args.out / "throwaway-home"
    os.environ.update(
        TURNBOOK_HOME=str(home),
        TURNBOOK_CONFIG=str(home / "config.json"),
        TURNBOOK_MODEL="gemma",
        HF_HOME=str(args.out / "hf-cache"),
        TURNBOOK_READER_MODEL=READER,
        TURNBOOK_JUDGE_MODEL=JUDGE,
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
    )
    os.environ.pop("TURNBOOK_FOLDER", None)
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    import longmemeval_retrieval_executor as pipe
    import official_judge_v073 as official

    manifest = {
        "reader": READER,
        "judge": JUDGE,
        "secondary_judge": SECONDARY,
        "answer_prompt_sha256": hashlib.sha256(pipe.ANSWER_PROMPT.encode()).hexdigest(),
        "reader_source_sha256": harness.sha(Path(pipe.__file__)),
        "judge_source_sha256": harness.sha(Path(official.__file__)),
        "harness_sha256": harness.sha(Path(__file__)),
        "max_output_tokens": 1024,
        "reader_reasoning": "low",
        "judge_request": judge_body("<official per-type prompt>"),
        "secondary_judge_request": judge_body("<official per-type prompt>", SECONDARY),
        "label": "yes in response.lower()",
        "question_dates": "original dataset values",
        "reader_passages": "actual core excerpts, original dates, neutral source IDs",
        "unanswered": "count wrong in full 500 denominator as in shipped published score",
    }
    path = args.out / "answer-protocol.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != manifest:
        raise RuntimeError("ANSWER_PROTOCOL_CHANGED_USE_FRESH_OUTPUT_DIRECTORY")
    harness.write(path, manifest)
    return pipe, official


def read_explicit_key(path):
    if path is None:
        raise RuntimeError("EXPLICIT_USER_PROVIDED_KEY_FILE_REQUIRED_NO_REQUEST_SENT")
    value = path.read_text(encoding="utf-8-sig").strip()
    if not value:
        raise RuntimeError("EXPLICIT_KEY_FILE_HAS_NO_API_KEY_NO_REQUEST_SENT")
    os.environ["OPENAI_API_KEY"] = value
    return os.environ["OPENAI_API_KEY"]


def judge_body(prompt, model=JUDGE):
    # Exact historical primary request. GPT-6 uses the official harness's
    # existing reasoning/completion-token compatibility branch.
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": 1,
        "temperature": 0,
        "max_tokens": 10,
    }
    if model.startswith("gpt-6"):
        body.pop("temperature")
        body.pop("max_tokens")
        body.update(max_completion_tokens=1024, reasoning_effort="low")
    return body


def judge_call(prompt, key, args, qid, stage, model=JUDGE):
    body = judge_body(prompt, model)
    identity = {
        "call_id": uuid.uuid4().hex,
        "role": "judge" if model == JUDGE else "secondary_judge",
        "stage": stage,
        "question_id": qid,
        "model": model,
        "started": datetime.now(timezone.utc).isoformat(),
    }
    append(args.out / "calls.jsonl", {**identity, "status": "started"})
    began = time.monotonic()
    req = request.Request(
        "https://api.openai.com/v1/chat/completions",
        method="POST",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=60) as response:
            payload = json.load(response)
        text = payload["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise RuntimeError("JUDGE_RESPONSE_HAS_NO_TEXT")
        append(
            args.out / "calls.jsonl",
            {
                **identity,
                "status": "ok",
                "usage": payload.get("usage", {}),
                "response_id": payload.get("id"),
                "actual_model": payload.get("model"),
                "seconds": round(time.monotonic() - began, 3),
            },
        )
        return text
    except error.HTTPError as exc:
        exact = exc.read().decode("utf-8", "replace").replace(key, "[REDACTED]")
        append(
            args.out / "calls.jsonl",
            {
                **identity,
                "status": "http_error",
                "http_status": exc.code,
                "exact_error": exact,
                "seconds": round(time.monotonic() - began, 3),
                "usage": None,
            },
        )
        failure = {
            "status": "judge_unavailable",
            "model": model,
            "http_status": exc.code,
            "exact_error": exact,
            "reader_started": False if stage == "preflight" else None,
        }
        if model == SECONDARY and exc.code in (400, 403, 404):
            harness.write(args.out / "secondary-judge-unavailable.json", failure)
            raise OptionalJudgeUnavailable("HTTP " + str(exc.code) + " " + exact) from None
        if model == SECONDARY:
            # Rate/transport failures keep the second judge pending for resume; they
            # are not evidence that the requested model does not exist or is forbidden.
            raise RuntimeError("SECONDARY_JUDGE_HTTP_ERROR: " + exact) from None
        harness.write(args.out / "judge-unavailable.json", failure)
        # An unavailable historical primary judge blocks the requested comparison.
        (args.out / "STOP").touch()
        raise RuntimeError("JUDGE_UNAVAILABLE: HTTP " + str(exc.code) + " " + exact) from None
    except Exception as exc:
        append(
            args.out / "calls.jsonl",
            {
                **identity,
                "status": "failed",
                "error_class": type(exc).__name__,
                "seconds": round(time.monotonic() - began, 3),
                "usage": None,
            },
        )
        raise


def usage(out):
    calls = rows(out / "calls.jsonl")
    latest = {r["call_id"]: r for r in calls}
    result = {}
    for role in ("reader", "judge", "secondary_judge"):
        selected = [r for r in latest.values() if r["role"] == role]
        totals = defaultdict(int)
        for row in selected:
            u = row.get("usage") or {}
            totals["input_tokens"] += u.get("input_tokens", u.get("prompt_tokens", 0))
            totals["output_tokens"] += u.get("output_tokens", u.get("completion_tokens", 0))
            totals["cached_input_tokens"] += u.get(
                "input_tokens_details", u.get("prompt_tokens_details", {})
            ).get("cached_tokens", 0)
        result[role] = {
            "http_attempts": len(selected),
            "successful_http": sum(r["status"] == "ok" for r in selected),
            "preflight_attempts": sum(r["stage"] == "preflight" for r in selected),
            "usage_unreported_attempts": sum(r.get("usage") is None for r in selected),
            **totals,
        }
    return result


def report(args):
    questions = json.loads((harness.BASE / "questions.json").read_text("utf-8"))
    answers = harness.loadl(args.out / "answers.jsonl")
    judgments = harness.loadl(args.out / "official-judge.jsonl")
    secondary = harness.loadl(args.out / "secondary-judge.jsonl")
    shipped = harness.loadl(harness.BASE / "official-judge.jsonl")
    groups = defaultdict(list)
    for q in questions:
        groups[harness.kind(q)].append(q)
        groups["ALL"].append(q)

    def table(verdicts):
        counts = {}
        for kind, qs in sorted(groups.items()):
            ids = [q["question_id"] for q in qs]
            answered = sum(answers.get(qid, {}).get("status") == "ok" for qid in ids)
            judged = sum("label" in verdicts.get(qid, {}) for qid in ids)
            terminal = sum(answers.get(qid, {}).get("status") == "parse_failure" for qid in ids)
            correct = sum(bool(verdicts.get(qid, {}).get("label")) for qid in ids)
            complete = judged + terminal == len(ids)
            shipped_correct = sum(bool(shipped.get(qid, {}).get("label")) for qid in ids)
            counts[kind] = {
                "n": len(ids),
                "answered": answered,
                "judged": judged,
                "unparsable_counted_wrong": terminal,
                "correct": correct,
                "accuracy": correct / len(ids) if complete else None,
                "shipped_correct": shipped_correct,
                "shipped_accuracy": shipped_correct / len(ids),
            }
        return counts

    counts, secondary_counts = table(judgments), table(secondary)
    available = None
    preflight_path = args.out / "secondary-judge-preflight.json"
    if preflight_path.exists():
        available = json.loads(preflight_path.read_text("utf-8")).get("success", False)
    if (args.out / "secondary-judge-unavailable.json").exists():
        available = False
    primary_complete = counts["ALL"]["accuracy"] is not None
    secondary_complete = secondary_counts["ALL"]["accuracy"] is not None
    result = {
        "complete": primary_complete and (available is False or secondary_complete),
        "primary_complete": primary_complete,
        "reader": READER,
        "judge": JUDGE,
        "by_type": counts,
        "secondary_judge": SECONDARY,
        "secondary_available": available,
        "secondary_complete": secondary_complete,
        "secondary_by_type": secondary_counts,
        "calls_and_tokens": usage(args.out),
        "shipped_run": harness.BASE.name,
        "shipped_is_blind": False,
        "librarian_trained_or_selected_with_longmemeval": False,
        "primary_protocol_matches_shipped": True,
        "secondary_uses_same_answers": True,
    }
    harness.write(args.out / "answer-report.json", result)
    return result


def preflight(args, key, official):
    prompt = official.get_anscheck_prompt("single-session-user", "What is the number?", "7", "7")
    secondary_available = False
    for model, name in (
        (JUDGE, "judge-preflight.json"),
        (SECONDARY, "secondary-judge-preflight.json"),
    ):
        path = args.out / name
        if model == SECONDARY and (args.out / "secondary-judge-unavailable.json").exists():
            continue
        if path.exists():
            previous = json.loads(path.read_text("utf-8"))
            if previous.get("model") == model and previous.get("success"):
                secondary_available |= model == SECONDARY
                continue
        try:
            text = judge_call(prompt, key, args, "preflight", "preflight", model)
        except OptionalJudgeUnavailable:
            harness.write(
                path,
                {
                    "model": model,
                    "success": False,
                    "exact_error_record": "secondary-judge-unavailable.json",
                },
            )
            continue
        if "yes" not in text.lower():
            raise RuntimeError("JUDGE_PREFLIGHT_DID_NOT_RETURN_YES: " + text)
        harness.write(
            path,
            {
                "model": model,
                "success": True,
                "raw": text,
                "protocol": "official per-type prompt and yes substring label",
            },
        )
        secondary_available |= model == SECONDARY
    return secondary_available


def answer(args, key, pipe, official):
    secondary_available = preflight(args, key, official)
    questions = json.loads((harness.BASE / "questions.json").read_text("utf-8"))
    gate = json.loads((args.out / "equivalence-report.json").read_text("utf-8"))
    if not gate.get("complete"):
        raise RuntimeError("FULL_NATIVE_PREPARATION_EQUIVALENCE_REQUIRED")
    if any(not (args.out / "packets" / (q["question_id"] + ".json")).exists() for q in questions):
        raise RuntimeError("ALL_500_CANDIDATE_PACKETS_REQUIRED_BEFORE_ANSWERING")
    completed = harness.loadl(args.out / "answers.jsonl")
    judged = harness.loadl(args.out / "official-judge.jsonl")
    secondary_judged = harness.loadl(args.out / "secondary-judge.jsonl")
    original = pipe.call_api
    for q in questions:
        qid = q["question_id"]
        if (args.out / "STOP").exists():
            raise RuntimeError("OPERATOR_STOP_CHECKPOINT_PRESERVED")
        if completed.get(qid, {}).get("status") != "ok":
            packed = json.loads((args.out / "packets" / (qid + ".json")).read_text("utf-8"))
            body = pipe.answer_body(q, {}, [], None, None, packed["reader_passages"])

            def traced(api_key, payload):
                identity = {
                    "call_id": uuid.uuid4().hex,
                    "role": "reader",
                    "stage": "measurement",
                    "question_id": qid,
                    "model": READER,
                    "started": datetime.now(timezone.utc).isoformat(),
                    "request_sha256": pipe.digest(payload),
                }
                append(args.out / "calls.jsonl", {**identity, "status": "started"})
                try:
                    raw, seconds = original(api_key, payload)
                except Exception as exc:
                    append(
                        args.out / "calls.jsonl",
                        {
                            **identity,
                            "status": "failed",
                            "usage": None,
                            "error_class": type(exc).__name__,
                            "http_status": getattr(exc, "code", None),
                        },
                    )
                    raise
                append(
                    args.out / "calls.jsonl",
                    {
                        **identity,
                        "status": "ok",
                        "usage": raw.get("usage", {}),
                        "actual_model": raw.get("model"),
                        "response_id": raw.get("id"),
                        "seconds": seconds,
                    },
                )
                return raw, seconds

            with patch.object(pipe, "call_api", traced):
                row = pipe.safe_call(
                    key,
                    body,
                    {"question_id": qid, "passages_supplied": len(packed["reader_passages"])},
                    lambda raw: json.loads(pipe.response_text(raw)),
                )
            append(args.out / "answers.jsonl", row)
            completed[qid] = row
            if row["status"] == "transport_error":
                report(args)
                raise RuntimeError(
                    "READER_TRANSPORT_ERROR_AFTER_HISTORICAL_RETRIES: " + json.dumps(row)
                )
        if completed[qid]["status"] == "ok" and "label" not in judged.get(qid, {}):
            hypothesis = str(completed[qid].get("result", {}).get("answer", "")) or "UNKNOWN"
            prompt = official.get_anscheck_prompt(
                qid if "_abs" in qid else q["question_type"],
                q["question"],
                str(q["answer"]),
                hypothesis,
            )
            text = judge_call(prompt, key, args, qid, "measurement")
            row = {
                "question_id": qid,
                "type": harness.kind(q),
                "label": "yes" in text.lower(),
                "judge_raw": text.strip(),
                "judge_model": JUDGE,
            }
            append(args.out / "official-judge.jsonl", row)
            judged[qid] = row
        if (
            secondary_available
            and completed[qid]["status"] == "ok"
            and "label" not in secondary_judged.get(qid, {})
        ):
            hypothesis = str(completed[qid].get("result", {}).get("answer", "")) or "UNKNOWN"
            prompt = official.get_anscheck_prompt(
                qid if "_abs" in qid else q["question_type"],
                q["question"],
                str(q["answer"]),
                hypothesis,
            )
            try:
                text = judge_call(prompt, key, args, qid, "measurement", SECONDARY)
            except OptionalJudgeUnavailable:
                secondary_available = False
            else:
                row = {
                    "question_id": qid,
                    "type": harness.kind(q),
                    "label": "yes" in text.lower(),
                    "judge_raw": text.strip(),
                    "judge_model": SECONDARY,
                }
                append(args.out / "secondary-judge.jsonl", row)
                secondary_judged[qid] = row
        result = report(args)
        print(
            json.dumps({"question_id": qid, "judged": result["by_type"]["ALL"]["judged"]}),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "answer", "report"))
    parser.add_argument("--out", type=Path, default=harness.OUT)
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(harness.HERE / "runs"):
        raise RuntimeError("DISPOSABLE_OUTPUT_REQUIRED")
    if args.command == "report":
        print(json.dumps(report(args), ensure_ascii=False, indent=2))
        return
    # Check before setup or key access: a held run must never make API calls.
    if (args.out / "HOLD").exists() or (args.out / "STOP").exists():
        raise RuntimeError("OPERATOR_HOLD_API_DISABLED_CHECKPOINT_PRESERVED")
    pipe, official = setup(args)
    key = read_explicit_key(args.key_file)
    try:
        if args.command == "preflight":
            preflight(args, key, official)
        else:
            answer(args, key, pipe, official)
    finally:
        report(args)
        os.environ.pop("OPENAI_API_KEY", None)


if __name__ == "__main__":
    main()
