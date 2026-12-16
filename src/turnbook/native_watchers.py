"""Native watcher plans; the reference writers commit before advancing their state."""

from pathlib import Path
import json
import locale
import os
import time


def document_scan(capture, native):
    from turnbook import documents
    from turnbook.conversation_memory import masking_on

    if time.monotonic() - documents._WALKED.get(capture.state_path, -1e9) < documents.WALK_SECONDS:
        return {
            "status": "NO_NEW_TURNS",
            "recorded_turns": 0,
            "redactions": 0,
            "record_results": [],
        }
    known_at = capture.now()
    try:
        plan = native.ask(
            op="documents",
            db=str(capture.store.path),
            roots=list(map(str, capture.roots)),
            state_path=str(capture.state_path),
            workspace_scopes=capture.workspace_scopes,
            now=known_at,
            utc_offset=getattr(time.localtime(), "tm_gmtoff", -time.timezone),
            encoding=locale.getpreferredencoding(False),
            mask=masking_on(),
        )["plan"]
    except Exception:
        return None
    documents._WALKED[capture.state_path] = time.monotonic()
    recorded, redactions = [], 0
    for turn in plan["turns"]:
        outcome = capture.store.record(turn)
        if outcome.get("disposition") == "RECORDED":
            recorded.append(outcome)
            redactions += turn["redaction_count"]
            if capture.publish:
                try:
                    capture.publish(turn)
                except Exception:
                    pass
    result = {
        "status": "TURNS_RECORDED" if recorded else "NO_NEW_TURNS",
        "recorded_turns": len(recorded),
        "files": plan["files"],
        "redactions": redactions,
        "record_results": recorded,
    }
    if plan["changed"]:
        with capture.store.db:
            capture.store.db.executemany(
                "INSERT OR IGNORE INTO document_replaced(turn_id,replaced_at) VALUES(?,?)",
                [(i, capture.store._time(known_at)) for i in plan["replaced"]],
            )
            capture.store.db.executemany(
                "DELETE FROM document_replaced WHERE turn_id=?",
                [(i,) for entry in plan["state"].values() for i in entry["ids"]],
            )
        capture.state_path.parent.mkdir(parents=True, exist_ok=True)
        capture.state_path.write_text(json.dumps(plan["state"]), encoding="utf-8")
        result["replaced_sections"] = len(plan["replaced"])
    return result


def coding_scan(capture, native, *, baseline=False, reason="", related_tests=None):
    from turnbook.coding_memory import _string_list, _text
    from turnbook.conversation_memory import masking_on

    if not baseline:
        reason = _text(reason, "CODE_CHANGE_REASON_REQUIRED")
        related_tests = _string_list(related_tests, "RELATED_TESTS_LIST_REQUIRED")
    known_at = capture.now()
    try:
        plan = native.ask(
            op="coding",
            db=str(capture.store.path),
            workspace=str(capture.workspace),
            state_dir=str(capture.state_dir),
            project_id=capture.project_id,
            session_id=capture.session_id,
            suffixes=sorted(capture.suffixes),
            excluded_parts=sorted(capture.excluded_parts),
            now=known_at,
            mask=masking_on(),
            baseline=baseline,
            reason=reason,
            related_tests=related_tests or [],
        )["plan"]
    except Exception:
        return None
    # Effects start here. Never retry through Python after a writer/manifest failure.
    for write in plan["writes"]:
        target = Path(write["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".blob":
            if target.exists():
                continue
            staged = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            staged.write_bytes(write["text"].encode("utf-8"))
            os.replace(staged, target)
        else:
            target.write_text(write["text"], encoding="utf-8")
    results, changes = [], []
    for change in plan["changes"]:
        known = capture.store.db.execute(
            "SELECT revision FROM coding_changes WHERE change_id=?", (change["change_id"],)
        ).fetchone()
        if known:
            results.append(
                {
                    "change_id": change["change_id"],
                    "revision": known["revision"],
                    "disposition": "ALREADY_RECORDED",
                }
            )
            continue
        outcome = capture.store.record(change)
        results.append(outcome)
        changes.append(
            {
                "change_id": change["change_id"],
                "change_kind": change["change_kind"],
                "file_path": change["file_path"],
                "symbols": list(dict.fromkeys(s["name"] for s in change["symbols"])),
                "diff_ref": change["diff_ref"],
            }
        )
    if plan["changed"]:
        # Preserve the reference's injectable atomic manifest boundary.
        clock = capture.now
        if baseline:
            capture.now = lambda: known_at
        try:
            capture._write_manifest(plan["manifest"]["files"])
        finally:
            capture.now = clock
        capture._drop_old_blobs(plan["manifest"]["files"])
    if baseline:
        return {
            "status": "BASELINE_CREATED",
            "file_count": len(plan["manifest"]["files"]),
            "manifest": str(capture.manifest_path),
        }
    return {
        "status": "CHANGES_RECORDED" if changes else "NO_CHANGES",
        "change_count": len(changes),
        "changes": changes,
        "record_results": results,
    }
