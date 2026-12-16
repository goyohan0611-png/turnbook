"""Bounded per-history schema retries, preserving responses and valid checkpoints.

No prompt, label validator, split, generator model or training selection rule changes.
CLI success and dataset validity are separate: invalid successful replies still cost calls.
"""
import hashlib
import json
from pathlib import Path
import time

import librarian_gap_eval as common
import librarian_round3_data as synthesis


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def bad_indices(reply):
    bad = synthesis.parse_object(reply)["bad"]
    if not isinstance(bad, list) or any(type(i) is not int or not 0 <= i < 24 for i in bad):
        raise ValueError("INVALID_AUDIT")
    return sorted(set(bad))


def attempts_for(out, role, spec, model):
    return sum(row.get("status") == "started" and row.get("role") == role
               and row.get("question_id") == str(spec["run"])
               and row.get("arm") == spec["split"] and row.get("model") == model
               for row in common.read_jsonl(out / "calls.jsonl"))


def validated_reply(prompt, role, spec, args, validate, root, limit):
    out = synthesis.OUT
    used = attempts_for(out, role, spec, args.model)
    for attempt in range(used + 1, limit + 1):
        reply = synthesis.call_codex(prompt, args.model, out, role,
                                     str(spec["run"]), spec["split"], timeout=1200)
        folder = out / "responses" / role / str(spec["run"])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"attempt-{attempt}.txt"
        # Never replace even an invalid old response. The operational limit counts all
        # historical starts, including old attempts whose payloads were not retained.
        with path.open("x", encoding="utf-8") as handle:
            handle.write(reply)
        record = {"at": time.time(), "role": role, "run": spec["run"], "split": spec["split"],
                  "model": args.model, "attempt": attempt, "limit": limit,
                  "prompt_sha256": sha_text(prompt), "reply_sha256": common.sha(path),
                  "response": str(path), "protocol_sha256": common.sha(root / "protocol.json"),
                  "recovery_policy_sha256": common.sha(root / "recovery-policy.json")}
        try:
            result = validate(reply)
        except (ValueError, IndexError, KeyError, TypeError) as error:
            record.update(valid=False, error_class=type(error).__name__,
                          validation_error=str(error) if isinstance(error, ValueError)
                          and not isinstance(error, json.JSONDecodeError) else type(error).__name__)
            common.append(out / "response-validation.jsonl", record)
            print(json.dumps({"rejected_history": spec["run"], "role": role,
                              "attempt": attempt, "reason": record["validation_error"]}), flush=True)
            continue
        record["valid"] = True
        common.append(out / "response-validation.jsonl", record)
        return result
    raise RuntimeError(f"PER_HISTORY_RESPONSE_ATTEMPT_LIMIT:{role}:run={spec['run']}:limit={limit}")


def phase(args, name, root):
    policy = json.loads((root / "recovery-policy.json").read_text(encoding="utf-8"))
    limit = policy["maximum_actual_starts_per_role_history"]
    if type(limit) is not int or not 1 <= limit <= 5:
        raise RuntimeError("INVALID_PER_HISTORY_RECOVERY_POLICY")
    specs = synthesis.gated(args)
    for spec in specs:
        path = synthesis.OUT / ("raw" if name == "generate" else "audit") / f"{spec['run']}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if name == "generate":
                synthesis.validate(existing)
                # `sessions` in the assignment is the requested count, whereas in the
                # saved history it is the actual list. Preserve the original 10–14 validator.
                if any(existing.get(k) != v for k, v in spec.items() if k != "sessions"):
                    raise RuntimeError("EXISTING_VALID_HISTORY_ASSIGNMENT_MISMATCH")
            else:
                bad_indices(json.dumps(existing))
            continue
        if name == "generate":
            prompt = synthesis.PROMPT.format(**spec)
            def validate(reply):
                data = synthesis.parse_object(reply)
                synthesis.validate(data)
                return {**spec, "sessions": data["sessions"], "questions": data["questions"]}
            result = validated_reply(prompt, "synthesis", spec, args, validate, root, limit)
        else:
            data = json.loads((synthesis.OUT / "raw" / path.name).read_text(encoding="utf-8"))
            synthesis.validate(data)
            prompt = ("Audit this original synthetic memory-search dataset. Read all sessions and "
                      "all question references. An answer must actually support the question; a hard "
                      "negative must not answer it. For changed-value questions, check the latest "
                      "correction; for dated questions check the requested date. Return only "
                      '{"bad":[zero-based question indices with any label error]}. Do not call tools.\n'
                      + json.dumps(data, ensure_ascii=False))
            result = {"bad": validated_reply(prompt, "label_audit", spec, args, bad_indices, root, limit)}
        common.write_json(path, result)
        print(json.dumps({"generated" if name == "generate" else "audited": spec["run"],
                          "split": spec["split"], "bounded_per_history_recovery": True}), flush=True)
