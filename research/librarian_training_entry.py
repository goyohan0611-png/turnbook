"""Explicit user-authorized synthetic reranker training; never resumes external evaluation.

The original A manifest, incomplete checkpoint, protocol and gate remain untouched.
This entry reuses the prepared small-model algorithms under a separate provenance root.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import librarian_gap_eval as common
import librarian_round3_data as synthesis
import librarian_round3_train as fitting
import librarian_round3_export as exporting
from librarian_validation_identity import digest, validation_identity

ROOT = HERE / "runs/librarian-round3-training-20261106"
ENTRY = ROOT / "training-authorization.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def authorized(entry=ENTRY):
    entry = Path(entry).resolve()
    authorization = read(entry)
    if (authorization.get("status") != "authorized"
            or authorization.get("scope") != "new_synthetic_small_reranker_training_only"
            or authorization.get("external_e2e_allowed") is not False
            or authorization.get("original_A_gate_satisfied") is not False):
        raise RuntimeError("EXPLICIT_SYNTHETIC_ONLY_TRAINING_AUTHORIZATION_REQUIRED")
    root = entry.parent
    if not root.is_relative_to(HERE / "runs"):
        raise RuntimeError("TRAINING_ROOT_MUST_BE_UNDER_RESEARCH_RUNS")
    protocol = root / "protocol.json"
    if common.sha(protocol) != authorization["protocol_sha256"]:
        raise RuntimeError("AUTHORIZED_PROTOCOL_CHANGED")
    if common.sha(root / "evaluation-stop.json") != authorization["evaluation_stop_sha256"]:
        raise RuntimeError("EVALUATION_STOP_PROVENANCE_CHANGED")
    for name, value in authorization["base_model_files_sha256"].items():
        if common.sha(common.ROOT / name) != value:
            raise RuntimeError("AUTHORIZED_SMALL_BASE_MODEL_CHANGED")
    for field in ("model_output", "onnx_output"):
        output = (common.ROOT / authorization[field]).resolve()
        if not output.is_relative_to(HERE / "runs/librarian-model"):
            raise RuntimeError("MODEL_OUTPUT_OUTSIDE_RESEARCH_MODEL_RUNS")
    return authorization, root


def configure(entry=ENTRY):
    authorization, root = authorized(entry)
    synthesis.PROTOCOL = fitting.PROTOCOL = root / "protocol.json"
    synthesis.OUT = fitting.DATA = root / "data"
    fitting.OUT = common.ROOT / authorization["model_output"]
    exporting.SOURCE = fitting.OUT
    exporting.OUT = common.ROOT / authorization["onnx_output"]
    exporting.DATA = synthesis.OUT / "groups.jsonl"
    home = root / "throwaway-home"
    home.mkdir(exist_ok=True)
    os.environ.update(TURNBOOK_HOME=str(home), TURNBOOK_CONFIG=str(home / "config.json"),
                      TURNBOOK_DB=str(home / "brain.sqlite"))
    os.environ.pop("TURNBOOK_FOLDER", None)

    def explicit_entry(args):
        current, current_root = authorized(entry)
        if current_root != root or current != authorization:
            raise RuntimeError("TRAINING_AUTHORIZATION_CHANGED")
        synthesis.OUT.mkdir(parents=True, exist_ok=True)
        provenance = {"training_authorization_sha256": common.sha(entry),
                      "protocol_sha256": common.sha(synthesis.PROTOCOL),
                      "entry_type": "explicit_user_authorization_replacing_A_gate",
                      "original_A_complete": False, "original_A_gate_satisfied": False,
                      "generator": args.model, "source": "original synthetic only",
                      "benchmark_content_loaded": False}
        path = synthesis.OUT / "provenance.json"
        if path.exists() and read(path) != provenance:
            raise RuntimeError("EXISTING_TRAINING_DATA_PROVENANCE_MISMATCH")
        common.write_json(path, provenance)
        specs = synthesis.assignments(read(synthesis.PROTOCOL))
        path = synthesis.OUT / "assignments.json"
        if path.exists() and read(path) != specs:
            raise RuntimeError("EXISTING_SYNTHETIC_ASSIGNMENTS_MISMATCH")
        common.write_json(path, specs)
        return specs

    def validate_training_source(protocol):
        explicit_entry(argparse.Namespace(model=authorization["generator_model"]))
        report = read(synthesis.OUT / "report.json")
        if (report["protocol_sha256"] != common.sha(synthesis.PROTOCOL)
                or report["groups_sha256"] != common.sha(exporting.DATA)):
            raise RuntimeError("AUDITED_SYNTHETIC_DATA_CHANGED")
        integrity = root / "data/integrity.json"
        if not integrity.exists() or report.get("integrity_manifest_sha256") != common.sha(integrity):
            raise RuntimeError("SYNTHETIC_SOURCE_INTEGRITY_MANIFEST_REQUIRED")
        for name, value in read(integrity)["files_sha256"].items():
            if common.sha(root / "data" / name) != value:
                raise RuntimeError("SYNTHETIC_RAW_OR_AUDIT_CHANGED")
        groups = common.read_jsonl(exporting.DATA)
        specs = {s["run"]: s for s in synthesis.assignments(protocol)}
        qids = [g["qid"] for g in groups]
        if len(qids) != len(set(qids)):
            raise RuntimeError("DUPLICATE_SYNTHETIC_GROUP_IDS")
        for group in groups:
            spec = specs[group["run"]]
            if any(group[k] != spec[k] for k in ("split", "domain", "language")):
                raise RuntimeError("SYNTHETIC_SPLIT_ASSIGNMENT_CHANGED")
        validation_identity(groups)
        split = {name: [g for g in groups if g["split"] == name]
                 for name in ("train", "dev", "test", "unseen", "old_heldout")}
        if any(not rows for rows in split.values()):
            raise RuntimeError("MISSING_REQUIRED_SYNTHETIC_SPLIT")
        trained = {g["domain"] for g in split["train"]}
        for name in ("dev", "unseen", "old_heldout"):
            if trained & {g["domain"] for g in split[name]}:
                raise RuntimeError("TRAIN_HELDOUT_DOMAIN_OVERLAP")
        if {g["domain"] for g in split["dev"]} & {g["domain"] for g in split["unseen"]}:
            raise RuntimeError("VALIDATION_TEST_DOMAIN_OVERLAP")
        return split

    synthesis.gated = explicit_entry
    fitting.validate_source = validate_training_source
    underlying = synthesis.call_codex

    def bounded_call(*args, **kwargs):
        attempts = authorization["preflight_calls"]
        for folder in authorization["call_accounting_roots"]:
            for path in (common.ROOT / folder).rglob("calls.jsonl"):
                attempts += sum(row.get("status") == "started" for row in common.read_jsonl(path))
        if attempts >= authorization["codex_call_limit_including_prior_attempts"]:
            raise RuntimeError("AUTHORIZED_CODEX_CALL_BUDGET_EXHAUSTED")
        return underlying(*args, **kwargs)

    synthesis.call_codex = bounded_call
    return authorization, root


def contracts(root):
    """Preserve actual retrieval labels; do not invent unannotated organization labels."""
    fitting.validate_source(read(root / "protocol.json"))
    retriever, organization = [], []
    for spec in read(root / "data/assignments.json"):
        path = root / "data/raw" / f"{spec['run']}.json"
        history = read(path)
        bad = set(read(root / "data/audit" / path.name)["bad"])
        turn_ids = {}
        for si, session in enumerate(history["sessions"]):
            for ti, turn in enumerate(session["turns"]):
                tid = f"r3-{spec['run']}-s{si}-t{ti}"
                turn_ids[si, ti] = tid
                organization.append({"turn_id": tid, "split": spec["split"],
                    "history": spec["run"], "domain": spec["domain"], "language": spec["language"],
                    "session": si, "turn": ti, "date": session["date"], **turn,
                    "source_sha256": common.sha(path), "organization_annotations": None})
        for qi, question in enumerate(history["questions"]):
            if qi in bad:
                continue
            retriever.append({"qid": f"r3-{spec['run']}-{qi}", "split": spec["split"],
                "history": spec["run"], "domain": spec["domain"], "language": spec["language"],
                "query": question["q"], "kind": question["kind"],
                "positive_turn_ids": [turn_ids[tuple(ref)] for ref in question["answers"]],
                "hard_negative_turn_ids": [turn_ids[tuple(ref)] for ref in question["hard_negatives"]],
                "label_audit_sha256": common.sha(root / "data/audit" / path.name)})
    folder = root / "followup-contracts"
    folder.mkdir(exist_ok=True)
    for filename, rows in (("retriever-labels.jsonl", retriever), ("organization-sources.jsonl", organization)):
        path = folder / filename
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise RuntimeError("EXISTING_FOLLOWUP_CONTRACT_CHANGED")
        path.write_text(content, encoding="utf-8")
    common.write_json(folder / "report.json", {
        "retriever_questions": len(retriever), "source_turns": len(organization),
        "files_sha256": {p.name: common.sha(p) for p in folder.glob("*.jsonl")},
        "retriever_trained": False, "input_organization_trained": False,
        "missing_organization_labels": ["span boundaries", "entity/project links",
            "duplicate/correction relations", "valid-time intervals", "uncertainty"],
        "note": "Existing audited question/turn positives and negatives are reusable retrieval labels; organization sources require separately audited annotations"})


def model_ram(root):
    """Standalone int8 process RAM, including this Python runtime; not full service RAM."""
    import psutil
    from librarian_round3_export import runtime, scores
    process = psutil.Process()
    def memory():
        m = process.memory_full_info()
        return {"rss": m.rss, "private": getattr(m, "private", None),
                "peak_wset": getattr(m, "peak_wset", None)}
    before = memory()
    session, tokenizer = runtime(exporting.OUT / "model.int8.onnx", exporting.OUT / "tokenizer.json")
    loaded = memory()
    groups = [g for g in common.read_jsonl(exporting.DATA) if g["split"] == "dev"]
    latencies = {}
    for top in (10, 30):
        group = next(g for g in groups if g["top"] == top)
        durations = []
        for _ in range(3):
            began = time.monotonic()
            scores(session, tokenizer, [(group["query"], c["text"]) for c in group["candidates"]])
            durations.append(time.monotonic() - began)
        latencies[str(top)] = durations
    report = {"scope": "standalone int8 ONNX session + tokenizer + Python process",
        "model_sha256": common.sha(exporting.OUT / "model.int8.onnx"),
        "baseline": before, "loaded": loaded, "after_inference": memory(),
        "seconds_by_top": latencies, "threads": 2,
        "full_product_background_service_measured": False,
        "deployment_total_ram_budget_passed": False}
    common.write_json(root / "ram-model.json", report)


def phase_notice(root, event, subject):
    import psutil
    import librarian_round3_continue as messenger
    messenger.ROOT = root
    raw = len(list((root / "data/raw").glob("*.json")))
    audit = len(list((root / "data/audit").glob("*.json")))
    rejected = sum(row.get("valid") is False for row in common.read_jsonl(
        root / "data/response-validation.jsonl"))
    legacy = read(root / "legacy-invalid-responses.json") if (root / "legacy-invalid-responses.json").exists() else []
    retries = len(common.read_jsonl(root / "data-retries.jsonl"))
    authorization = read(root / "training-authorization.json")
    calls = Counter()
    for folder in authorization["call_accounting_roots"]:
        for path in (common.ROOT / folder).rglob("calls.jsonl"):
            calls.update(row["status"] for row in common.read_jsonl(path))
    process = psutil.Process()
    messenger.notify_coordinator(event, "status", subject,
        f"신규 유효 대화 {raw}/102, 감사 {audit}/102, 형식 거부 {rejected + len(legacy)}회, "
        f"기존 phase 재시도 {retries}회입니다. PID{process.pid}/create_time{process.create_time()}, "
        f"실제 Codex 시도 {calls['started'] + authorization['preflight_calls']}회(사전 점검 포함), "
        f"실패 {calls['failed']}회/timeout {calls['timeout']}회입니다. "
        f"BelowNormal; 상세 현재 단계/로그는 {root / 'pipeline-state.json'}입니다. "
        "원래 라벨·분할·검증 기준과 protocol/승인 hash는 유지하며 외부 E2E는 실행하지 않습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "audit", "pairs", "contracts", "train", "export", "select", "ram-model", "ram-service"))
    parser.add_argument("--entry", type=Path, default=ENTRY)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--resume-epoch", type=int, default=0)
    args = parser.parse_args()
    authorization, root = configure(args.entry)
    if args.batch not in (1, 2, 4):
        raise RuntimeError("TRAINING_AND_INFERENCE_BATCH_MAXIMUM_FOUR")
    exporting.INFERENCE_BATCH = args.batch
    with common.limits():
        if args.phase in ("generate", "audit", "pairs"):
            if args.phase == "audit" and len(list((root / "data/raw").glob("*.json"))) == 102:
                phase_notice(root, "synthetic_generation_complete", "신규 합성 102개 생성 완료: 라벨 검수 시작")
            if args.phase == "pairs" and (root / "data/integrity.json").exists():
                fitting.validate_source(read(root / "protocol.json"))
            else:
                data_args = argparse.Namespace(model=authorization["generator_model"])
                if args.phase in ("generate", "audit"):
                    from librarian_synthetic_recovery import phase
                    phase(data_args, args.phase, root)
                    if args.phase == "generate":
                        phase_notice(root, "synthetic_generation_complete", "신규 합성 102개 생성 완료")
                    else:
                        phase_notice(root, "synthetic_audit_complete", "신규 합성 102개 라벨 검수 완료")
                else:
                    synthesis.pairs(data_args)
                if args.phase == "pairs":
                    files = [*(root / "data/raw").glob("*.json"), *(root / "data/audit").glob("*.json")]
                    common.write_json(root / "data/integrity.json", {"files_sha256": {
                        str(p.relative_to(root / "data")): common.sha(p) for p in sorted(files)}})
                    report = read(root / "data/report.json")
                    report["integrity_manifest_sha256"] = common.sha(root / "data/integrity.json")
                    common.write_json(root / "data/report.json", report)
        elif args.phase == "contracts":
            contracts(root)
        elif args.phase == "train":
            phase_notice(root, "training_phase_started", "소형 reranker 학습 단계 시작: 새 dev 기준선 평가 포함")
            fitting.train(args)
            path = fitting.OUT / "train.json"
            log = read(path)
            log.update(training_authorization_sha256=common.sha(args.entry),
                       scope="reranker only; retriever and input organization not trained")
            common.write_json(path, log)
        elif args.phase == "export":
            exporting.run()
        elif args.phase == "select":
            from librarian_step_c import selection
            selection(root=root, export_path=exporting.OUT / "export.json")
        elif args.phase == "ram-model":
            model_ram(root)
        else:
            from librarian_training_ram import service_ram
            service_ram(root, exporting.OUT, authorization)


if __name__ == "__main__":
    main()
