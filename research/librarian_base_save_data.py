"""Codex CLI-generated, evaluation-only shelving pairs; never round-three training.

Six independent invented histories: two fresh protocol domains x KO/EN/mixed.
Whole domain/history split: seed bank dev, apiary test. Exactly 300 four-label pairs.
The CLI has a fresh temporary cwd, read-only sandbox, no tools or user config.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
import argparse
import json
import re
import sys

from librarian_base_compare import OUT, digest, limits, now, read, write

HERE = Path(__file__).resolve().parent
DEST = OUT / "save-eval-only"
LABELS = ("newer_value", "same_task", "throwaway", "unrelated")
PROMPT = """Create an ORIGINAL fictional evaluation history for a local personal-memory
librarian. Domain: {domain}. Language: {language}. Seed identity: {identity}.
Do not read files, call tools, use real user information or copy any benchmark.
This is EVALUATION ONLY; it will never be used for training.

Invent 5 dated chat sessions over several months with 10 turns each (exactly 50 turns),
chronological. Interleave several entities/projects/tasks within the domain. Include
realistic practical work, filenames and issue IDs, dates, changed plans and corrected values,
acknowledgements, and hard confusions: same entity but different attribute, same project
but different task, near duplicate text on another date, and a correction vs a follow-up.
Use varied natural phrasing; do not repeat one obvious label word in every example.
All facts, people, identifiers and task details must be invented.

Then label exactly 50 DISTINCT ordered pairs (new_ref, existing_ref), with the existing
turn strictly EARLIER than the new turn. Counts: 13 newer_value, 13 same_task,
12 throwaway, 12 unrelated. new_ref/existing_ref are [session,turn] with zero-based indices.
- newer_value: same entity AND same attribute/fact, explicit newer correction/replacement
  of the older value; not merely similar text or a new fact about the same entity.
- same_task: continued SAME specific piece of work, confirmed issue/task/file context;
  not a value replacement and not merely any two tasks in the same project.
- throwaway: new turn is only an acknowledgement/social reply (ok/thanks/ㅋㅋ), with
  NO durable new fact, instruction, decision, work, date, promise or changed value.
- unrelated: none of the above, including HARD negatives that share words/project/entity
  but differ in attribute/task, and new durable information that replaces nothing.
Labels must be mutually exclusive, justified by each pair's actual text and dates.
Provide a short reason for each label. Do not use hidden assumptions.

Return a single JSON object only, no markdown:
{{"sessions":[{{"date":"YYYY-MM-DD","turns":[{{"role":"user|assistant","text":"..."}}]}}],
"pairs":[{{"new_ref":[1,2],"existing_ref":[0,1],"label":"same_task","reason":"..."}}]}}
"""


def specs():
    protocol = read(HERE / "librarian_round3_protocol.json")["data"]
    return [
        {
            "id": f"save-eval-{split}-{lang}",
            "split": split,
            "language": lang,
            "domain": domain,
            "evaluation_only": True,
            "training_use_forbidden": True,
        }
        for split, domain in (
            ("dev", protocol["new_validation_domains_never_used_in_rounds_1_2"][0]),
            ("test", protocol["new_test_domains_never_used_in_rounds_1_2"][0]),
        )
        for lang in ("ko", "en", "mixed")
    ]


def validate(data):
    sessions = data["sessions"]
    if len(sessions) != 5 or any(len(s["turns"]) != 10 for s in sessions):
        raise ValueError("EXPECTED_5x10_TURNS")
    dates = [date.fromisoformat(s["date"]) for s in sessions]
    if dates != sorted(dates) or len(set(dates)) != 5:
        raise ValueError("DATES_NOT_DISTINCT_CHRONOLOGICAL")
    if len(data["pairs"]) != 50:
        raise ValueError("EXPECTED_50_PAIRS")
    if Counter(p["label"] for p in data["pairs"]) != {
        "newer_value": 13,
        "same_task": 13,
        "throwaway": 12,
        "unrelated": 12,
    }:
        raise ValueError("WRONG_LABEL_COUNTS")
    seen = set()
    for pair in data["pairs"]:
        a, b = tuple(pair["new_ref"]), tuple(pair["existing_ref"])
        if a <= b:
            raise ValueError("EXISTING_NOT_EARLIER")
        if (a, b) in seen:
            raise ValueError("DUPLICATE_PAIR")
        seen.add((a, b))
        for s, t in (a, b):
            if not 0 <= s < 5 or not 0 <= t < 10:
                raise ValueError("REFERENCE_OUT_OF_RANGE")
            turn = sessions[s]["turns"][t]
            if turn["role"] not in ("user", "assistant") or not turn["text"].strip():
                raise ValueError("TURN_FORMAT")
        if not pair["reason"].strip():
            raise ValueError("MISSING_RELATION_REASON")


def generate(args):
    # This helper imports no benchmark content. Its CLI bridge only sends this
    # freshly invented prompt and logs sanitized exit/usage metadata.
    from librarian_gap_eval import call_codex

    for spec in specs():
        path = DEST / "raw" / (spec["id"] + ".json")
        if path.exists():
            validate(read(path))
            continue
        prompt = PROMPT.format(
            domain=spec["domain"],
            language={
                "ko": "Korean",
                "en": "English",
                "mixed": "Korean mixed with English technical terms",
            }[spec["language"]],
            identity=spec["id"],
        )
        prompt_file = DEST / "prompts" / (spec["id"] + ".txt")
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(prompt, encoding="utf-8")
        for attempt in range(2):
            text = call_codex(
                prompt, args.model, DEST, "save_eval_generate", spec["id"], "synthetic_only"
            )
            response_path = DEST / "responses" / f"{spec['id']}-{attempt}.txt"
            response_path.parent.mkdir(parents=True, exist_ok=True)
            response_path.write_text(text, encoding="utf-8")
            try:
                result = json.loads(re.search(r"\{.*\}", text, re.S)[0])
                validate(result)
            except Exception as error:
                write(DEST / "validation" / f"{spec['id']}-{attempt}.json", {"error": repr(error)})
                if attempt == 1:
                    raise
                prompt += "\nYour previous response failed structural validation: " + str(error)
                continue
            write(
                path,
                result
                | spec
                | {
                    "generated_by": args.model,
                    "prompt_sha256": digest(prompt_file),
                    "created_at": now(),
                },
            )
            print(json.dumps({"generated": spec["id"], "pairs": 50}), flush=True)
            break
    write(
        DEST / "manifest.json",
        {
            "evaluation_only": True,
            "training_use_forbidden": True,
            "authority": "Coordinator msg_5138f57f49d2, 2026-11-09",
            "source": "Original synthetic histories generated through isolated Codex CLI",
            "benchmark_content_loaded": False,
            "histories": specs(),
            "split": (
                "Whole domain and history: seed-bank dev, apiary test; all three languages in each"
            ),
            "expected_pairs": 300,
            "files": [
                {
                    "path": str((DEST / "raw" / (s["id"] + ".json")).relative_to(OUT)),
                    "sha256": digest(DEST / "raw" / (s["id"] + ".json")),
                }
                for s in specs()
            ],
        },
    )


def audit(args):
    from librarian_gap_eval import call_codex

    for spec in specs():
        path = DEST / "raw" / (spec["id"] + ".json")
        target = DEST / "audit" / path.name
        if target.exists():
            continue
        history = read(path)
        validate(history)
        prompt = (
            "Audit the labelled pairs in this ORIGINAL SYNTHETIC evaluation history. "
            "Do not use tools or outside information. Use only the actual texts/dates. "
            "Labels: newer_value = same entity AND attribute explicitly replaced by the newer "
            "value; same_task = continuation of the same specific work, not a value replacement; "
            "throwaway = new turn only acknowledges, no durable new content; unrelated = none "
            "of these, including same project with different task/attribute. For incorrect but "
            "unambiguous labels return corrections; for pairs that cannot be labelled confidently "
            "from the texts return ambiguous indices. Indices refer to zero-based pairs list. "
            'Return ONLY JSON {"corrections":[{"index":0,"label":"same_task","reason":"..."}],'
            '"ambiguous":[{"index":3,"reason":"..."}]}\n'
            + json.dumps({k: history[k] for k in ("sessions", "pairs")}, ensure_ascii=False)
        )
        reply = call_codex(
            prompt, args.model, DEST, "save_eval_audit", spec["id"], "synthetic_only"
        )
        parsed = json.loads(re.search(r"\{.*\}", reply, re.S)[0])
        for item in parsed["corrections"]:
            if not 0 <= item["index"] < 50 or item["label"] not in LABELS:
                raise ValueError("INVALID_AUDIT_CORRECTION")
        if any(not 0 <= item["index"] < 50 for item in parsed["ambiguous"]):
            raise ValueError("INVALID_AUDIT_EXCLUSION")
        write(
            target, parsed | {"raw_sha256": digest(path), "audited_at": now(), "model": args.model}
        )
        print(
            json.dumps(
                {
                    "audited": spec["id"],
                    "corrections": len(parsed["corrections"]),
                    "excluded": len(parsed["ambiguous"]),
                }
            ),
            flush=True,
        )


def evaluation_rows():
    rows, pair_rows, history_sources = [], [], []
    for spec in specs():
        path = DEST / "raw" / (spec["id"] + ".json")
        history = read(path)
        validate(history)
        audit_path = DEST / "audit" / path.name
        checked = read(audit_path)
        if checked["raw_sha256"] != digest(path):
            raise ValueError("AUDIT_SOURCE_CHANGED")
        corrections = {v["index"]: v["label"] for v in checked["corrections"]}
        excluded = {v["index"] for v in checked["ambiguous"]}
        history_sources.append(
            {
                "id": spec["id"],
                "split": spec["split"],
                "domain": spec["domain"],
                "language": spec["language"],
                "raw_sha256": digest(path),
                "audit_sha256": digest(audit_path),
                "excluded": sorted(excluded),
                "corrected": sorted(corrections),
                "evaluation_only": True,
                "training_use_forbidden": True,
            }
        )
        for index, pair in enumerate(history["pairs"]):
            if index in excluded:
                continue
            gold = corrections.get(index, pair["label"])
            new_s, new_t = pair["new_ref"]
            old_s, old_t = pair["existing_ref"]
            new = history["sessions"][new_s]["turns"][new_t]["text"]
            old = history["sessions"][old_s]["turns"][old_t]["text"]
            new_date, old_date = (
                history["sessions"][new_s]["date"],
                history["sessions"][old_s]["date"],
            )
            pair_id = f"{spec['id']}-{index}"
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "history": spec["id"],
                    "split": spec["split"],
                    "language": spec["language"],
                    "gold_relation": gold,
                    "new_text": new,
                    "existing_text": old,
                    "new_date": new_date,
                    "existing_date": old_date,
                    "label_reason": next(
                        (v["reason"] for v in checked["corrections"] if v["index"] == index),
                        pair["reason"],
                    ),
                }
            )
            for task in ("newer_value", "same_task", "throwaway"):
                ko = spec["language"] != "en"
                if task == "newer_value":
                    query = (
                        "새 기록이 기존 기록의 같은 사실을 새 값으로 정정하나요? 새 기록: "
                        if ko
                        else (
                            "Does the new record replace the value of the same fact in "
                            "the existing record? New record: "
                        )
                    )
                    query += f"[{new_date}] {new}"
                    text = f"[{old_date}] {old}"
                elif task == "same_task":
                    query = (
                        "새 작업이 기존 기록과 같은 구체적인 작업의 후속인가요? 새 작업: "
                        if ko
                        else (
                            "Does the new work continue the same specific task as the "
                            "existing record? New work: "
                        )
                    )
                    query += f"[{new_date}] {new}"
                    text = f"[{old_date}] {old}"
                else:
                    query = (
                        "이 답변은 새 사실·결정·일정·작업 없는 단순한 맞장구인가요?"
                        if ko
                        else (
                            "Is this reply only an acknowledgement with no new fact, "
                            "decision, schedule or work worth saving?"
                        )
                    )
                    text = new
                rows.append(
                    {
                        "id": pair_id + "-" + task,
                        "pair_id": pair_id,
                        "history": spec["id"],
                        "split": spec["split"],
                        "language": spec["language"],
                        "domain": spec["domain"],
                        "task": task,
                        "query": query,
                        "text": text[:800],
                        "label": int(gold == task),
                        "gold_relation": gold,
                    }
                )
    return rows, pair_rows, history_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("generate", "audit"), default="generate")
    parser.add_argument("--model", default="gpt-6.1-sol")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    limits()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()
