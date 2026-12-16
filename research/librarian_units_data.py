"""Round 3 exchange data: isolated sequential Codex generation and independent audit.

No benchmark import, user memory, app directory, or neural model is used here.
The frozen domain assignment is independent of generated content and scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

from librarian_data import DOMAINS, HELD_OUT, LANGUAGES
from librarian_gap_eval import append, read_jsonl, sha, write_json
from librarian_units import build_units, build_prepared_units, prepare, prepared_pair

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "runs/librarian-units-round3-20261109"
PRIOR = HERE / "runs/librarian-round3-training-20261106/data"
LABELS = ("newer_value", "same_task", "throwaway", "unrelated")
MODEL = "gpt-6.1-sol"
NEW_DOMAINS = ["underwater archaeology: dive logs, conservation and mapping software",
               "satellite ground station: antenna calibration and telemetry scripts",
               "medieval manuscript digitization: provenance and OCR scripts",
               "mountain snow observatory: instrument calibration and monitoring code",
               "community radio archive: tape restoration and audio-processing jobs",
               "aquarium coral nursery: water chemistry and dosing-controller code"]
SPLITS = {d: ("dev" if i in (4, 6) else "test" if i in (5, 13) else "train")
          for i, d in enumerate(DOMAINS) if d not in HELD_OUT}
SPLITS.update({d: "unseen" for d in NEW_DOMAINS})
RULES = """The unit of storage is ONE user message plus its immediately following assistant reply.
Save relations concern the WHOLE exchange, not just an acknowledgement inside it:
newer_value: same entity AND attribute explicitly replaces an older value;
same_task: continues the SAME concrete task/file/issue, without replacing a value;
throwaway: the ENTIRE new exchange has no durable fact, instruction, work, decision or schedule;
unrelated: none of those, including same project but another attribute or task.
These four relations are exclusive. Existing unit must precede new unit.
No real user data, copied benchmark, credentials or tools. All names and details fictional.
"""
PROMPT = """Invent an original synthetic memory history in {language}, domain {domain}, identity {id}.
""" + RULES + """
Write 6 chronological dated sessions over months, exactly 12 turns each, alternating user,
assistant, starting user. Include daily routines, realistic work, coding files/commits/decisions,
corrections of values, same topic on other dates, near duplicates with different facts, short replies.
Use explicit session app and project_folder metadata (invented relative folder), and assistant
Did: lines for work ACTUALLY done. Do not make every exchange long; keep each turn 1-2 sentences.
Questions and save pairs refer to units via [session,user_turn_index], even indices only.
Write 16 later memory questions, at least two each direct/vague/dated/changed/work/crosslang.
Each question has 1 answer unit and 3 hard negative units: wrong topic instance, obsolete value,
other date or near duplicate. All negatives must actually fail to answer the question.
Write 24 distinct save pairs, exactly SIX for EACH relation, with a short factual reason.
Return ONLY JSON:
{{"sessions":[{{"date":"2026-01-01","app":"codex","project_folder":"fictional-repo",
"turns":[{{"role":"user","text":"..."}},{{"role":"assistant","text":"..."}}]}}],
"questions":[{{"q":"...","kind":"changed","answers":[[2,4]],
"hard_negatives":[[0,2],[1,6],[3,8]]}}],
"pairs":[{{"new_ref":[2,4],"existing_ref":[0,2],"label":"newer_value","reason":"..."}}]}}
"""


def lower_priority():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "2"


def call(prompt, role, identity):
    """Count EVERY launched attempt, including failure/timeout; never log provider errors."""
    attempts = sum(r["status"] == "started" for r in read_jsonl(OUT / "calls.jsonl"))
    if attempts >= 400:
        raise RuntimeError("TASK_CODEX_CALL_BUDGET_400_REACHED")
    executable = shutil.which("codex.exe") or shutil.which("codex")
    if not executable:
        raise RuntimeError("CODEX_CLI_MISSING")
    key = {"call": attempts + 1, "role": role, "id": identity, "model": MODEL,
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "time": time.time()}
    append(OUT / "calls.jsonl", key | {"status": "started"})
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="librarian-units-") as folder:
        result = Path(folder) / "reply.txt"
        argv = [executable, "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
                "-s", "read-only", "-C", folder, "-m", MODEL,
                "-c", 'model_reasoning_effort="low"', "--json", "-o", str(result), "-"]
        try:
            done = subprocess.run(argv, input=prompt.encode(), capture_output=True, timeout=1200,
                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                               getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) |
                               getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        except subprocess.TimeoutExpired:
            append(OUT / "calls.jsonl", key | {"status": "timeout", "seconds": 1200})
            raise RuntimeError("CODEX_TIMEOUT") from None
        usage = {}
        for line in done.stdout.decode("utf-8", "replace").splitlines():
            try:
                event = json.loads(line)
                if event.get("type") == "turn.completed":
                    usage = event.get("usage", {})
            except ValueError:
                pass
        ok = done.returncode == 0 and result.exists()
        append(OUT / "calls.jsonl", key | {"status": "ok" if ok else "failed",
             "exit_code": done.returncode, "usage": usage, "seconds": time.monotonic() - started})
        if not ok:
            raise RuntimeError(f"CODEX_EXIT_{done.returncode}")
        text = result.read_text(encoding="utf-8")
        response = OUT / "responses" / f"{attempts + 1:03d}-{role}-{identity}.txt"
        response.parent.mkdir(parents=True, exist_ok=True)
        response.write_text(text, encoding="utf-8")
        start, end = text.find("{"), text.rfind("}")
        return json.loads(text[start:end + 1])


def plan():
    target = OUT / "protocol.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    specs = []
    for path in sorted((PRIOR / "raw").glob("*.json"), key=lambda p: int(p.stem)):
        data = json.loads(path.read_text(encoding="utf-8"))
        specs.append({"id": "prior-" + path.stem, "domain": data["domain"],
                      "language": data["language"], "split": "train", "source": str(path.relative_to(ROOT)),
                      "source_sha256": sha(path), "reuse": True})
    assert len(specs) == 11, "Expected the stopped 11-conversation run"
    # Complete the stopped run to 102 histories. Whole-domain dev/test are new to round 3.
    schedule = [(d, lang) for d in SPLITS for lang in LANGUAGES]
    for n in range(102 - len(specs)):
        domain, language = schedule[n % len(schedule)]
        specs.append({"id": f"fresh-{n:03d}", "domain": domain, "language": language,
                      "split": SPLITS[domain], "reuse": False})
    # Reuse 24 earlier valid synthetic histories from round 1/2 training domains only.
    counts = Counter()
    held_counts = Counter()
    for path in sorted((HERE / "runs/librarian-data/raw").glob("*.json"), key=lambda p: int(p.stem)):
        data = json.loads(path.read_text(encoding="utf-8"))
        domain = data["domain"]
        key = (domain, data["language"])
        held = domain in HELD_OUT
        if held and held_counts[key] < 1:
            held_counts[key] += 1
        elif not held and SPLITS.get(domain) == "train" and counts["all"] < 24 and counts[key] < 1:
            counts[key] += 1
            counts["all"] += 1
        else:
            continue
        specs.append({"id": "legacy-" + path.stem, "domain": domain, "language": data["language"],
                      "split": "old_heldout" if held else "train", "source": str(path.relative_to(ROOT)),
                      "source_sha256": sha(path), "reuse": True})
    protocol = {"version": "2026-11-09-exchange-v1", "histories": specs, "split_domains": SPLITS,
        "excluded_from_training_and_selection": sorted(HELD_OUT) + ["seed bank", "apiary", "LongMemEval", "LoCoMo"],
        "base": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "max_tokens": 128, "recall_top": 10,
        "training": {"epochs": 2, "batch": 4, "threads": 2, "lr": 2e-5, "weight_decay": 0.01,
                     "seed": 91109, "head": "5 logits: recall relevance, four save relations",
                     "selection": "mean(dev recall@1, dev four-way save accuracy); ties earlier epoch"},
        "call_limit": 400, "fresh_plus_prior_count": 102, "no_benchmark_content_loaded": True}
    write_json(target, protocol)
    return protocol


def normalize(data, spec):
    units, refs = build_units(data, spec["id"])
    by_id = {u["id"]: i for i, u in enumerate(units)}
    questions = []
    for q in data["questions"]:
        answers = sorted({refs[tuple(r)] for r in q["answers"]})
        hard = sorted({refs[tuple(r)] for r in q.get("hard_negatives", [])})
        # Merging turns changes negative semantics; overlap is excluded, never relabelled.
        if set(answers) & set(hard) or not answers or len(hard) < 2:
            continue
        questions.append({"q": q["q"], "kind": q.get("kind", "direct"),
                          "answers": answers, "hard_negatives": hard})
    pairs = []
    for p in data.get("pairs", []):
        new, old = refs[tuple(p["new_ref"])], refs[tuple(p["existing_ref"])]
        if by_id[new] <= by_id[old] or p["label"] not in LABELS:
            raise ValueError("INVALID_UNIT_SAVE_RELATION")
        pairs.append({"new": new, "existing": old, "label": p["label"], "reason": p["reason"]})
    return {**spec, "units": units, "questions": questions, "pairs": pairs}


def extend_legacy_recall_data():
    """Reuse every eligible valid old recall history without inventing save labels.

Fresh dev/test histories stay independent of round2's old training histories.
Existing turn audits are retained as provenance; the independent unit-input
audit still checks ALL ten candidates and the complete chronological history.
"""
    protocol = plan()
    if protocol.get("legacy_recall_reuse", {}).get("complete"):
        return protocol
    original_protocol_sha = sha(OUT / "protocol.json")
    used = {s.get("source") for s in protocol["histories"] if s.get("source")}
    digests = set()
    for spec in protocol["histories"]:
        bundle_path = OUT / "bundles" / (spec["id"] + ".json")
        if bundle_path.exists():
            units = json.loads(bundle_path.read_text(encoding="utf-8"))["units"]
        elif spec.get("source"):
            units, _ = build_units(json.loads((ROOT / spec["source"]).read_text(encoding="utf-8")), spec["id"])
        else:
            continue
        digests.add(hashlib.sha256(json.dumps([(u["user"], u["assistant"]) for u in units],
                                              ensure_ascii=False).encode()).hexdigest())
    added, skipped, reserved = [], [], 0
    for path in sorted((HERE / "runs/librarian-data/raw").glob("*.json"), key=lambda p: int(p.stem)):
        source = str(path.relative_to(ROOT))
        if source in used:
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        domain = raw["domain"]
        if domain not in HELD_OUT and SPLITS.get(domain) != "train":
            reserved += 1
            continue
        identity = "legacy-" + path.stem
        old_audit = HERE / "runs/librarian-data/audit" / path.name
        try:
            audit_data = json.loads(old_audit.read_text(encoding="utf-8"))
            bad = audit_data["bad"]
            assert isinstance(bad, list) and all(type(i) is int and 0 <= i < len(raw["questions"]) for i in bad)
            dates = [date.fromisoformat(s["date"]) for s in raw["sessions"]]
            assert dates == sorted(dates)
            units, refs = build_units(raw, identity)
            assert len(units) >= 10 and all(u["assistant"].strip() for u in units)
            body_hash = hashlib.sha256(json.dumps([(u["user"], u["assistant"]) for u in units],
                                                  ensure_ascii=False).encode()).hexdigest()
            if body_hash in digests:
                skipped.append({"id": identity, "reason": "duplicate exchange history"})
                continue
            questions = [q for i, q in enumerate(raw["questions"]) if i not in bad and
                         all(tuple(r) in refs for r in q["answers"] + q.get("hard_negatives", []))]
            spec = {"id": identity, "domain": domain, "language": raw["language"],
                    "split": "old_heldout" if domain in HELD_OUT else "train",
                    "source": source, "source_sha256": sha(path), "reuse": True,
                    "recall_only_legacy": True, "legacy_audit_sha256": sha(old_audit),
                    "legacy_bad_questions_filtered": len(bad)}
            bundle = normalize(raw | {"questions": questions, "pairs": []}, spec)
            assert bundle["questions"]
        except (ValueError, AssertionError, KeyError, TypeError, OSError) as error:
            skipped.append({"id": identity, "reason": "not eligible for exact exchange reuse",
                            "error_class": type(error).__name__})
            continue
        target = OUT / "bundles" / (identity + ".json")
        write_json(target, bundle)
        retained_audit = OUT / "legacy-source-audit" / (identity + ".json")
        write_json(retained_audit, audit_data)
        write_json(OUT / "audit" / target.name, {"bad_questions": [], "bad_pairs": [], "corrections": [],
            "bundle_sha256": sha(target), "audit_origin": "Reused original per-turn audit, filtered before unit conversion",
            "legacy_audit_sha256": sha(old_audit), "legacy_audit_retained_sha256": sha(retained_audit),
            "separate_current_call": False, "independent_unit_input_audit_required": True})
        protocol["histories"].append(spec)
        added.append(identity)
        digests.add(body_hash)
    protocol["legacy_recall_reuse"] = {"complete": True, "added": added, "skipped": skipped,
        "reserved_old_dev_test_histories_not_reused": reserved,
        "previous_protocol_sha256": original_protocol_sha,
        "method": "All eligible old training-domain and HELD_OUT recall histories; original audits plus new independent unit-input audit",
        "fresh_dev_test_unchanged": True, "new_save_labels": False}
    write_json(OUT / "protocol.json", protocol)
    print(json.dumps({"additional_legacy_recall_histories": len(added), "skipped": len(skipped),
                      "histories_total": len(protocol["histories"])}), flush=True)
    return protocol


def validate_fresh(data):
    sessions = data["sessions"]
    dates = [date.fromisoformat(s["date"]) for s in sessions]
    assert len(sessions) == 6 and dates == sorted(dates) and len(set(dates)) == 6
    for session in sessions:
        assert len(session["turns"]) == 12
        assert session["app"] and session["project_folder"]
        for i, turn in enumerate(session["turns"]):
            assert turn["role"] == ("user" if i % 2 == 0 else "assistant") and turn["text"].strip()
    assert len(data["questions"]) == 16
    assert Counter(p["label"] for p in data["pairs"]) == {label: 6 for label in LABELS}


def generate():
    extend_legacy_recall_data()
    for spec in plan()["histories"]:
        target = OUT / "bundles" / (spec["id"] + ".json")
        if target.exists():
            continue
        for attempt in range(3):
            try:
                if spec["reuse"]:
                    source = ROOT / spec["source"]
                    if not source.exists():
                        source = OUT / "raw" / (spec["id"] + ".json")
                    assert sha(source) == spec["source_sha256"]
                    bundle = normalize(json.loads(source.read_text(encoding="utf-8")), spec)
                    prompt = ("Read this ORIGINAL synthetic history. " + RULES +
                         "\nAdd 24 distinct labelled save pairs, at least 4 for each relation, using the exact unit ids. "
                         'Return only {"pairs":[{"new":"unit id","existing":"earlier id",'
                         '"label":"same_task","reason":"..."}]}.\n' +
                         json.dumps(bundle["units"], ensure_ascii=False))
                    bundle["pairs"] = call(prompt, "save_labels", spec["id"])
                    bundle["pairs"] = bundle["pairs"]["pairs"]
                else:
                    raw = call(PROMPT.format(**spec), "generate", spec["id"])
                    validate_fresh(raw)
                    write_json(OUT / "raw" / (spec["id"] + ".json"), raw)
                    bundle = normalize(raw, spec)
                ids = {u["id"]: i for i, u in enumerate(bundle["units"])}
                seen = set()
                for p in bundle["pairs"]:
                    assert p["label"] in LABELS and ids[p["new"]] > ids[p["existing"]]
                    assert (p["new"], p["existing"]) not in seen
                    seen.add((p["new"], p["existing"]))
                assert len(bundle["pairs"]) >= 20 and len(bundle["questions"]) >= 1
                write_json(target, bundle)
                print(json.dumps({"generated": spec["id"], "split": spec["split"]}), flush=True)
                break
            except (ValueError, AssertionError, KeyError, IndexError, RuntimeError) as error:
                append(OUT / "retries.jsonl", {"id": spec["id"], "attempt": attempt + 1,
                                             "error_class": type(error).__name__})
                if attempt == 2:
                    raise


def audit():
    tok = tokenizer()
    for spec in plan()["histories"]:
        source = OUT / "bundles" / (spec["id"] + ".json")
        target = OUT / "audit" / source.name
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if existing.get("bundle_sha256") == sha(source):
                continue
            archive = OUT / "audit-history" / target.name
            archive.parent.mkdir(parents=True, exist_ok=True)
            target.replace(archive)
        bundle = json.loads(source.read_text(encoding="utf-8"))
        full_units, recall_rows, save_rows = make_rows(bundle, {"bad_questions": [], "bad_pairs": [],
                                                      "corrections": []}, tok)
        presented = {k: bundle[k] for k in ("units", "questions", "pairs")}
        presented["units"] = full_units
        presented["actual_recall_inputs"] = [{"question_index": int(r["qid"].rsplit("q", 1)[1]),
            "candidates": r["candidates"]}
            for r in recall_rows]
        presented["actual_save_inputs"] = save_rows
        prompt = ("Independently audit every recall and save label in this ORIGINAL synthetic exchange dataset. "
             + RULES + "\nRead whole units, question dates and latest corrections. Assistant proposals alone "
             "do not prove user action. Recall answers must support questions, hard negatives must NOT answer. "
             "Exclude uncertain questions/pairs. Correct unambiguous save labels. Check throwaway across BOTH speakers. "
             "Judge GOLD correctness against full dated units/history. The actual_*_inputs are previews only: "
             "truncation alone is NOT a label error and must NOT exclude an otherwise valid question/pair. "
             "Prepared-input visibility is audited separately and evaluation retains information-loss cases. "
             'Return ONLY {"bad_questions":[0],"bad_pairs":[1],"corrections":'
             '[{"index":2,"label":"same_task","reason":"..."}]}. Indices zero based.\n' +
             json.dumps(presented, ensure_ascii=False))
        for attempt in range(3):
            try:
                checked = call(prompt, "independent_audit", spec["id"])
                for name, field in (("bad_questions", "questions"), ("bad_pairs", "pairs")):
                    assert isinstance(checked[name], list)
                    assert all(type(i) is int and 0 <= i < len(bundle[field]) for i in checked[name])
                assert all(0 <= c["index"] < len(bundle["pairs"]) and c["label"] in LABELS
                           for c in checked["corrections"])
                write_json(target, checked | {"bundle_sha256": sha(source), "model": MODEL,
                                             "separate_call": True})
                print(json.dumps({"audited": spec["id"], "bad_q": len(checked["bad_questions"]),
                                  "bad_save": len(checked["bad_pairs"])}), flush=True)
                break
            except (ValueError, AssertionError, KeyError, RuntimeError):
                if attempt == 2:
                    raise


def tokenizer():
    from librarian_compact_tokenizer import CompactTokenizer
    return CompactTokenizer(HERE / "runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model")


def preparation_identity():
    """Cache identity covers actual input construction, not unrelated report code."""
    import inspect
    return {"visibility_contract": "full_gold_keep_evaluation_v2",
            "builder_sha256": sha(HERE / "librarian_units.py"),
            "tokenizer_code_sha256": sha(HERE / "librarian_compact_tokenizer.py"),
            "sentencepiece_sha256": sha(HERE / "runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model"),
            "make_rows_sha256": hashlib.sha256(inspect.getsource(make_rows).encode()).hexdigest(),
            "tokenizer_factory_sha256": hashlib.sha256(inspect.getsource(tokenizer).encode()).hexdigest(),
            "relation_rules_sha256": hashlib.sha256(RULES.encode()).hexdigest()}


def curate_labels(primary, visibility, split):
    """Label errors are removed everywhere; input loss is filtered only in training."""
    result = dict(primary)
    for field in ("bad_questions", "bad_pairs"):
        result[field] = sorted(set(primary[field]) | set(visibility[field]))
    for field in ("insufficient_questions", "insufficient_pairs"):
        result[field] = list(visibility[field])
    result["input_audit_complete"] = True
    if split == "train":
        result["bad_questions"] = sorted(set(result["bad_questions"]) | set(result["insufficient_questions"]))
        result["bad_pairs"] = sorted(set(result["bad_pairs"]) | set(result["insufficient_pairs"]))
    return result


def make_rows(bundle, checked, tok):
    raw_path = OUT / "raw" / (bundle["id"] + ".json")
    if not raw_path.exists() and bundle.get("source"):
        raw_path = ROOT / bundle["source"]
    if raw_path.exists():
        rebuilt, _ = build_prepared_units(json.loads(raw_path.read_text(encoding="utf-8")), bundle["id"], tok)
        assert [u["id"] for u in rebuilt] == [u["id"] for u in bundle["units"]]
        units = {u["id"]: u for u in rebuilt}
    else:
        units = {u["id"]: dict(u) for u in bundle["units"]}
    for unit in units.values():
        unit["split"] = bundle["split"]
        if "prepared_text" not in unit:
            unit["prepared_text"] = prepare(unit, tok)
        if "prepared_save_text" not in unit:
            unit["prepared_save_text"] = prepare(unit, tok, budget=62)
    meta = {k: bundle[k] for k in ("id", "split", "domain", "language")}
    recall, saves = [], []
    for i, q in enumerate(bundle["questions"]):
        if i in checked["bad_questions"]:
            continue
        positives, hard = set(q["answers"]), set(q["hard_negatives"])
        remainder = sorted(set(units) - positives - hard)
        rng = random.Random(f"91109:{bundle['id']}:{i}")
        rng.shuffle(remainder)
        candidates = sorted(positives) + sorted(hard) + remainder
        if len(positives | hard) > 10:
            continue
        candidates = candidates[:10]
        rng.shuffle(candidates)
        rows = []
        for uid in candidates:
            a, b = prepared_pair(q["q"], units[uid]["prepared_text"], tok)
            rows.append({"unit_id": uid, "first": a, "second": b, "label": int(uid in positives),
                         "hard_negative": uid in hard})
        recall.append(meta | {"qid": f"{bundle['id']}:q{i}", "kind": q["kind"], "query": q["q"],
                              "candidates": rows, "top": 10,
                              "input_sufficient": (i not in checked.get("insufficient_questions", []))
                                  if checked.get("input_audit_complete") else None})
    corrections = {c["index"]: c["label"] for c in checked["corrections"]}
    for i, p in enumerate(bundle["pairs"]):
        if i in checked["bad_pairs"]:
            continue
        a, b = prepared_pair(units[p["new"]]["prepared_save_text"], units[p["existing"]]["prepared_save_text"], tok)
        saves.append(meta | {"pair_id": f"{bundle['id']}:p{i}", "new": p["new"], "existing": p["existing"],
                             "first": a, "second": b, "label": corrections.get(i, p["label"]),
                             "input_sufficient": (i not in checked.get("insufficient_pairs", []))
                                 if checked.get("input_audit_complete") else None})
    return list(units.values()), recall, saves


def pairs():
    protocol = plan()
    prior_calls = PRIOR / "calls.jsonl"
    if prior_calls.exists():
        shutil.copyfile(prior_calls, OUT / "reused-prior-calls.jsonl")
    tok = tokenizer()
    input_identity = preparation_identity()
    all_units, recall, saves, sources = [], [], [], []
    content_hashes = set()
    for spec in protocol["histories"]:
        source = OUT / "bundles" / (spec["id"] + ".json")
        audited = OUT / "audit" / source.name
        bundle = json.loads(source.read_text(encoding="utf-8"))
        if spec["reuse"]:
            retained = OUT / "raw" / (spec["id"] + ".json")
            if not retained.exists():
                retained.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / spec["source"], retained)
            assert sha(retained) == spec["source_sha256"]
        checked = json.loads(audited.read_text(encoding="utf-8"))
        assert sha(source) == checked["bundle_sha256"]
        supplemental_path = OUT / "input-audit" / source.name
        assert supplemental_path.exists(), "PREPARED_INPUT_AUDIT_REQUIRED"
        quarantined = False
        if supplemental_path.exists():
            supplemental = json.loads(supplemental_path.read_text(encoding="utf-8"))
            assert supplemental["bundle_sha256"] == sha(source)
            assert supplemental["preparation_identity"] == input_identity
            assert supplemental["primary_audit_sha256"] == sha(audited)
            checked = curate_labels(checked, supplemental, spec["split"])
            quarantined = supplemental.get("quarantined_forbidden_domain", False)
        provenance = spec | {"bundle_sha256": sha(source), "audit_sha256": sha(audited),
                            "retained_raw_sha256": sha(OUT / "raw" / (spec["id"] + ".json")),
                            "input_audit_sha256": sha(supplemental_path) if supplemental_path.exists() else None,
                            "quarantined_forbidden_domain": quarantined,
                            "source_questions_before_unit_merge": len(json.loads((OUT / "raw" /
                                (spec["id"] + ".json")).read_text(encoding="utf-8"))["questions"]),
                            "questions_after_unit_merge": len(bundle["questions"]),
                            "save_pairs_before_audits": len(bundle["pairs"]),
                            "input_insufficient_questions": len(checked.get("insufficient_questions", [])),
                            "input_insufficient_save_pairs": len(checked.get("insufficient_pairs", [])),
                            "units_retained": 0, "recall_groups_retained": 0, "save_pairs_retained": 0}
        if quarantined:
            assert spec["split"] in ("train", "dev")
            sources.append(provenance)
            continue
        content = hashlib.sha256(json.dumps([(u["user"], u["assistant"]) for u in bundle["units"]],
                                            ensure_ascii=False).encode()).hexdigest()
        assert content not in content_hashes, "DUPLICATE_HISTORY"
        content_hashes.add(content)
        units, qs, ps = make_rows(bundle, checked, tok)
        provenance.update(units_retained=len(units), recall_groups_retained=len(qs), save_pairs_retained=len(ps))
        all_units.extend(units)
        recall.extend(qs)
        saves.extend(ps)
        sources.append(provenance)
    for a in ("train", "dev", "test", "unseen", "old_heldout"):
        for b in ("train", "dev", "test", "unseen", "old_heldout"):
            if a != b:
                assert not {r["domain"] for r in recall if r["split"] == a} & {
                            r["domain"] for r in recall if r["split"] == b}
    probe_path = OUT / "probe-save.jsonl"
    probe_manifest = OUT / "probe-manifest.json"
    if probe_path.exists():
        saves.extend(read_jsonl(probe_path))
        all_units.extend(read_jsonl(OUT / "probe-units.jsonl"))
    unit_ids = {u["id"] for u in all_units}
    assert len(unit_ids) == len(all_units)
    assert all(c["unit_id"] in unit_ids for g in recall for c in g["candidates"])
    assert all(p["new"] in unit_ids and p["existing"] in unit_ids for p in saves)
    assert all(u["previous_id"] is None or u["previous_id"] in unit_ids for u in all_units)
    assert all(u["next_id"] is None or u["next_id"] in unit_ids for u in all_units)
    for group in recall:
        assert len(group["candidates"]) == 10
        assert any(c["label"] for c in group["candidates"])
        assert len({c["unit_id"] for c in group["candidates"]}) == 10
        assert all(len(tok.encode(c["first"], c["second"]).ids) <= 128 for c in group["candidates"])
    assert all(len(tok.encode(p["first"], p["second"]).ids) <= 128 for p in saves)
    for split in ("train", "dev", "test", "unseen", "old_heldout"):
        assert any(g["split"] == split for g in recall), f"EMPTY_RECALL_SPLIT:{split}"
        assert any(p["split"] == split for p in saves), f"EMPTY_SAVE_SPLIT:{split}"
    assert {p["label"] for p in saves if p["split"] == "train"} == set(LABELS)
    for name, rows in (("units", all_units), ("recall", recall), ("save", saves)):
        path = OUT / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_json(OUT / "manifest.json", {"complete": True, "protocol_sha256": sha(OUT / "protocol.json"),
         "sources": sources, "files": {n: sha(OUT / f"{n}.jsonl") for n in ("units", "recall", "save")},
         "recall_counts": dict(Counter(r["split"] for r in recall)),
         "recall_counts_by_domain": dict(Counter(r["split"] + "/" + r["domain"] for r in recall)),
         "recall_counts_by_language": dict(Counter(r["split"] + "/" + r["language"] for r in recall)),
         "save_counts": dict(Counter(r["split"] + "/" + r["label"] for r in saves)),
         "no_benchmark_content_loaded": True, "tokenizer": "original SentencePiece, no neural weights",
         "builder_sha256": sha(HERE / "librarian_units.py"),
         "preparation_identity": input_identity,
         "units_rebuilt_from_retained_raw_before_preparation": True,
         "quarantined_forbidden_domain_histories": [s["id"] for s in sources if s["quarantined_forbidden_domain"]],
         "domain_guard": "Independent Codex semantic exclusion over full train/dev exchanges, not metadata alone",
         "prepared_input_audit": "All ten recall candidates including easy negatives; every retained save pair",
         "evaluation_visibility_policy": "Full-label-valid evaluation cases stay in the denominator even when prepared inputs lose discriminating context; train excludes them",
         "input_audit_batch_size": 4,
         "tokenizer_sha256": sha(HERE / "runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model"),
         "probe_manifest_sha256": sha(probe_manifest) if probe_manifest.exists() else None})
    print(json.dumps({"units": len(all_units), "recall": len(recall), "save": len(saves)}), flush=True)


def audit_inputs():
    """A separate audit of evidence surviving the actual 128-token pair construction."""
    complete_reused()
    tok = tokenizer()
    identity = preparation_identity()
    specs = plan()["histories"]
    for start in range(0, len(specs), 4):
        batch = specs[start:start + 4]
        if all((OUT / "input-audit" / (s["id"] + ".json")).exists() and
               json.loads((OUT / "input-audit" / (s["id"] + ".json")).read_text(encoding="utf-8"))
                   .get("bundle_sha256") == sha(OUT / "bundles" / (s["id"] + ".json")) and
               json.loads((OUT / "input-audit" / (s["id"] + ".json")).read_text(encoding="utf-8"))
                   .get("preparation_identity") == identity and
               json.loads((OUT / "input-audit" / (s["id"] + ".json")).read_text(encoding="utf-8"))
                   .get("primary_audit_sha256") == sha(OUT / "audit" / (s["id"] + ".json")) for s in batch):
            continue
        examples, source_hashes, domain_content = [], {}, []
        for spec in batch:
            source = OUT / "bundles" / (spec["id"] + ".json")
            bundle = json.loads(source.read_text(encoding="utf-8"))
            checked = json.loads((OUT / "audit" / source.name).read_text(encoding="utf-8"))
            source_hashes[spec["id"]] = sha(source)
            prepared_units, qs, ps = make_rows(bundle, checked, tok)
            domain_content.append({"history": spec["id"], "split": spec["split"], "domain": spec["domain"],
                "exchanges": [{"id": u["id"], "full_text": u["text"]} for u in prepared_units]})
            for q in qs:
                examples.append({"id": q["qid"], "task": "recall", "query": q["query"],
                     "candidates": q["candidates"]})
            examples.extend({"id": p["pair_id"], "task": "save", "new": p["first"],
                             "existing": p["second"], "new_unit_id": p["new"],
                             "existing_unit_id": p["existing"], "label": p["label"]} for p in ps)
        prompt = ("Independently audit synthetic labels against FULL units, then audit model-input visibility. " + RULES +
             "\nEach history belongs to an independent fictional person. For every example, restrict full "
             "context to domain_content.history matching the id prefix before ':'. Never transfer facts "
             "or latest values between different history ids, even if names or projects look similar. "
             "\nUse the full scoped chronological domain_content exchanges to judge GOLD LABELS. For recall, each positive must support a required answer fact (multi-unit answers may "
             "need several positives); NONE of the ten negative candidates may support required answer facts. "
             "Check EASY negatives too: mark the whole question bad if an unlabelled candidate actually "
             "supports its answer. Support must respect the requested entity, attribute, date and latest "
             "value; a merely shared topic/file, wrong date, obsolete value or near duplicate is legitimately "
             "negative. Use query for the full target question and candidate unit_id to find full units. "
             "For save, use new_unit_id/existing_unit_id to judge the gold relationship from full units/history. "
             "Put an example in bad_ids ONLY when its FULL-unit gold labels are wrong or ambiguous even in the full history. "
             "Separately, candidate first/second and save new/existing are the ACTUAL truncated model inputs. "
             "Put a full-label-valid example in insufficient_input_ids if these inputs lose context needed to "
             "distinguish relevance/relation, including essential question terms. Do NOT call this a label error. "
             "For recall, the answer string itself need not be visible if topic/entity/date context still identifies "
             "the relevant unit. Evaluations retain information-loss cases; training may filter them. "
             "Also read full domain_content for TRAIN and DEV histories only. Flag a whole history if a substantial "
             "thread is any FORBIDDEN domain: mobile-game development(engine/bugs/releases); wedding/party event "
             "planning; botanical seed bank; apiary/beekeeping; underwater archaeology; satellite ground station; "
             "medieval manuscript digitization; snow observatory; radio tape-restoration archive; coral nursery. "
             "Incidental word mentions or general coding, gardening, game playing and business launch milestones "
             "are not those domains. Do NOT flag test/unseen/old_heldout: those are reporting-only. "
             'Return ONLY {"bad_ids":[],"insufficient_input_ids":[],"forbidden_history_ids":[]}. '
             'Do not infer missing facts.\n' + json.dumps({"examples": examples, "domain_content": domain_content}, ensure_ascii=False))
        for attempt in range(3):
            try:
                result = call(prompt, "prepared_input_audit", str(start))
                ids = {e["id"] for e in examples}
                assert isinstance(result["bad_ids"], list) and set(result["bad_ids"]) <= ids
                assert isinstance(result["insufficient_input_ids"], list) and set(result["insufficient_input_ids"]) <= ids
                assert isinstance(result["forbidden_history_ids"], list)
                assert set(result["forbidden_history_ids"]) <= {s["id"] for s in batch if s["split"] in ("train", "dev")}
                break
            except (ValueError, AssertionError, KeyError, RuntimeError):
                if attempt == 2:
                    raise
        for spec in batch:
            prefix = spec["id"] + ":"
            own = [v[len(prefix):] for v in result["bad_ids"] if v.startswith(prefix)]
            insufficient = [v[len(prefix):] for v in result["insufficient_input_ids"] if v.startswith(prefix)]
            write_json(OUT / "input-audit" / (spec["id"] + ".json"), {
                "bad_questions": [int(v[1:]) for v in own if v.startswith("q")],
                "bad_pairs": [int(v[1:]) for v in own if v.startswith("p")],
                "insufficient_questions": [int(v[1:]) for v in insufficient if v.startswith("q")],
                "insufficient_pairs": [int(v[1:]) for v in insufficient if v.startswith("p")],
                "quarantined_forbidden_domain": spec["id"] in result["forbidden_history_ids"],
                "bundle_sha256": source_hashes[spec["id"]], "separate_call": True, "model": MODEL,
                "preparation_identity": identity,
                "primary_audit_sha256": sha(OUT / "audit" / (spec["id"] + ".json")),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "batch_start": start})
        print(json.dumps({"input_audited": start, "excluded": len(result["bad_ids"])}), flush=True)


def complete_reused():
    """Keep valid recall-only legacy records even when few survive unit merging."""
    changed = False
    for spec in plan()["histories"]:
        if spec.get("recall_only_legacy"):
            continue
        source = OUT / "bundles" / (spec["id"] + ".json")
        bundle = json.loads(source.read_text(encoding="utf-8"))
        if len(bundle["pairs"]) >= 20:
            continue
        assert spec["reuse"], "INCOMPLETE_FRESH_SAVE_LABELS"
        prompt = ("Read this ORIGINAL synthetic history. " + RULES +
            "\nAdd 24 distinct labelled save pairs, at least 4 for each relation, using exact unit ids. "
            'Return ONLY {"pairs":[{"new":"unit id","existing":"earlier id",'
            '"label":"same_task","reason":"..."}]}.\n' + json.dumps(bundle["units"], ensure_ascii=False))
        result = call(prompt, "complete_legacy_save_labels", spec["id"])
        positions = {u["id"]: i for i, u in enumerate(bundle["units"])}
        assert len(result["pairs"]) >= 20
        seen = set()
        for pair in result["pairs"]:
            assert pair["label"] in LABELS and positions[pair["new"]] > positions[pair["existing"]]
            assert (pair["new"], pair["existing"]) not in seen
            seen.add((pair["new"], pair["existing"]))
        bundle["pairs"] = result["pairs"]
        bundle.pop("pending_save_labels", None)
        write_json(source, bundle)
        changed = True
    if changed:
        audit()


def probe():
    """Adapt the existing eval-only probe to exchanges; never use it for selection."""
    folder = HERE / "runs/librarian-base-compare/save-eval-only"
    retained_folder = OUT / "eval-probe-source"
    if not (folder / "raw").exists():
        folder = retained_folder
    tok, records, sources, probe_units = tokenizer(), [], [], []
    for source in sorted((folder / "raw").glob("*.json")):
        for section in ("raw", "audit"):
            retained = retained_folder / section / source.name
            if not retained.exists():
                retained.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / section / source.name, retained)
        raw = json.loads(source.read_text(encoding="utf-8"))
        spec = {"id": "probe-" + source.stem, "split": "probe", "domain": raw["domain"],
                "language": raw["language"], "evaluation_only": True}
        units, refs = build_units(raw, spec["id"])
        positions = {u["id"]: i for i, u in enumerate(units)}
        prior_audit = json.loads((folder / "audit" / source.name).read_text(encoding="utf-8"))
        excluded = {v["index"] for v in prior_audit["ambiguous"]}
        corrections = {v["index"]: v["label"] for v in prior_audit["corrections"]}
        pairs_list, collapsed, unpaired, duplicated = [], 0, 0, 0
        seen_pairs = set()
        for i, pair in enumerate(raw["pairs"]):
            if tuple(pair["new_ref"]) not in refs or tuple(pair["existing_ref"]) not in refs:
                unpaired += 1
                continue
            new, old = refs[tuple(pair["new_ref"])], refs[tuple(pair["existing_ref"])]
            if positions[new] <= positions[old]:
                collapsed += 1
                continue
            if (new, old) in seen_pairs:
                duplicated += 1
                continue
            seen_pairs.add((new, old))
            pairs_list.append({"new": new, "existing": old,
                               "label": corrections.get(i, pair["label"]), "reason": pair["reason"],
                               "original_index": i})
        bundle = spec | {"units": units, "questions": [], "pairs": pairs_list}
        bundle_path = OUT / "probe-bundles" / source.name
        write_json(bundle_path, bundle)
        _, _, actual = make_rows(bundle, {"bad_questions": [], "bad_pairs": [], "corrections": []}, tok)
        target = OUT / "probe-audit" / source.name
        if target.exists():
            checked = json.loads(target.read_text(encoding="utf-8"))
            assert checked["bundle_sha256"] == sha(bundle_path)
            assert checked["visibility_contract"] == "full_gold_keep_evaluation_v2"
        else:
            prompt = ("Re-audit this EVALUATION-ONLY synthetic probe after changing individual turns into "
                "whole user+assistant exchanges. " + RULES +
                "\nUse full_units and chronology to establish the WHOLE exchange GOLD relationship. "
                "Correct unambiguous full-unit labels; bad_pairs means ambiguous/wrong even with full history. "
                "Separately list insufficient_pairs where the ACTUAL clipped first(new)/second(existing) inputs "
                "lose context needed to distinguish the relationship. Do NOT exclude a valid gold example "
                "just because of clipping: those information-loss cases remain in the evaluation denominator. "
                'Return ONLY {"bad_questions":[],"bad_pairs":[],"insufficient_pairs":[],"corrections":'
                '[{"index":1,"label":"same_task","reason":"..."}]}. Indices are actual_save_inputs order.\n' +
                json.dumps({"full_units": units, "actual_save_inputs": actual}, ensure_ascii=False))
            checked = call(prompt, "evaluation_only_probe_audit", source.stem)
            assert checked["bad_questions"] == []
            assert all(0 <= i < len(actual) for i in checked["bad_pairs"])
            assert all(0 <= i < len(actual) for i in checked["insufficient_pairs"])
            assert all(0 <= c["index"] < len(actual) and c["label"] in LABELS for c in checked["corrections"])
            checked.update(bundle_sha256=sha(bundle_path), visibility_contract="full_gold_keep_evaluation_v2",
                           input_audit_complete=True, insufficient_questions=[])
            write_json(target, checked)
        prepared_units, _, ps = make_rows(bundle, checked, tok)
        for unit in prepared_units:
            unit["evaluation_only"] = True
            unit["training_and_selection_forbidden"] = True
        probe_units.extend(prepared_units)
        records.extend(ps)
        sources.append({"raw": str(source.relative_to(ROOT)), "raw_sha256": sha(source),
                        "original_audit_sha256": sha(folder / "audit" / source.name),
                        "unit_audit_sha256": sha(target), "collapsed_into_same_unit": collapsed,
                        "duplicate_unit_pairs_removed": duplicated, "unpaired_references_removed": unpaired,
                        "old_turn_ambiguous_pairs_reconsidered": len(excluded),
                        "original_pairs": len(raw["pairs"]), "retained_unit_pairs": len(ps),
                        "input_insufficient_retained_pairs": sum(p["input_sufficient"] is False for p in ps),
                        "domain": spec["domain"], "language": spec["language"]})
    assert len(sources) == 6
    (OUT / "probe-save.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in records), encoding="utf-8")
    (OUT / "probe-units.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in probe_units), encoding="utf-8")
    write_json(OUT / "probe-manifest.json", {"evaluation_only": True, "training_and_selection_forbidden": True,
                  "sources": sources, "pairs": len(records), "units": len(probe_units),
                  "unit_file_sha256": sha(OUT / "probe-units.jsonl"), "new_unit_format_reaudited": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "generate", "audit", "audit_inputs", "probe", "pairs", "all"))
    args = parser.parse_args()
    lower_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        plan()
        generate()
        audit()
        audit_inputs()
        probe()
        pairs()
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
