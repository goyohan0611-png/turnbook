"""Native capture loop supervision and the legacy one-pass transcript adapter.

The existing `core: true` setting selects the core-owned long-running scheduler.
One-pass callers can still prepare files in the core and apply the same Python
record/forget/publish callbacks before committing their cursors. An old/dead core
or a refused plan falls back before that adapter applies any capture effects.
"""

from pathlib import Path
import time


def live_core():
    from turnbook import core

    if not core.enabled():
        return None
    from turnbook.local_embedder import LocalEmbedder

    live = LocalEmbedder.CORE
    return live if live is not None and live.alive() else None


def run_forever(service, *, max_iterations=None):
    """None: Python owns capture; bool: the native scheduler finished (restart requested).

    The launcher retains its legacy service lock. After accepting capture_start,
    a failed core is stopped before the caller can ever resume Python capture.
    """
    from functools import partial
    import locale
    import math
    import os

    from turnbook import core

    if not core.enabled():
        return None
    from turnbook.local_embedder import LocalEmbedder

    native = getattr(service, "_core", None)
    if native is None or not native.alive():
        native = core.start(service.db_path, capture_config=service.config)
        if native is None:
            return None
        service._core = native
    LocalEmbedder.CORE = native
    try:
        if native.ask(op="capture_support", db=str(service.db_path)).get("capture_loop") != 1:
            return None
    except Exception:
        return None  # an older core has no native scheduling; no capture effects yet

    try:
        from turnbook.brain_service import BrainService
        from turnbook.capture_companion import handle

        if getattr(service, "brain", None) is None:
            service.brain = BrainService(service.db_path).start()
        service.brain.capture_companion = partial(handle, service)
        config = {**service.config, "document_encoding": locale.getpreferredencoding(False)}
        if max_iterations is None:
            from turnbook.local_embedder import GEMMA, migrating

            if migrating():
                config["migration"] = {"model": GEMMA}
        native.ask(
            op="capture_start",
            db=str(service.db_path),
            config=config,
            state_dir=str(service.state_dir),
            launcher_pid=os.getpid(),
            max_iterations=None if max_iterations is None else max(0, math.ceil(max_iterations)),
        )
    except Exception as error:
        if "CAPTURE_ALREADY_RUNNING" in str(error):
            return False
        # A lost start reply is ambiguous. Stop this child and await its exit;
        # durable cursors then make a reference-loop retry safe.
        native.stop()
        if LocalEmbedder.CORE is native:
            LocalEmbedder.CORE = None
        service._core = None
        return None

    try:
        while native.alive():
            progress = native.ask(op="capture_status", db=str(service.db_path))["capture"]
            if progress["finished"]:
                if progress.get("error"):
                    raise RuntimeError(progress["error"])
                restart = bool(progress.get("restart"))
                if restart:
                    native.stop()
                    LocalEmbedder.CORE = service._core = None
                return restart
            time.sleep(0.1 if max_iterations is not None else 1.0)
        raise RuntimeError("native capture core exited")
    except BaseException:
        native.stop()
        LocalEmbedder.CORE = service._core = None
        raise


def scan(capture, native):
    from turnbook.conversation_memory import (
        ClaudeCodeConversationCapture,
        HookConversationCapture,
        masking_on,
    )

    # Only Gemini's hook-record reader has fixtures in this stage. Other hook
    # clients keep Python, independently of their native transcript reader.
    if isinstance(capture, HookConversationCapture) and capture.CLIENT != "gemini-cli":
        return None
    reader = "claude-code" if isinstance(capture, ClaudeCodeConversationCapture) else capture.CLIENT
    said_ats = dict(getattr(capture, "_said_ats", {}))
    offsets = capture._load_state()
    purged = capture._summaries_purged
    forget_before = {sid: dict(state) for sid, state in capture._forget_sessions.items()}
    quiet = {sid: bool(state.get("quiet")) for sid, state in forget_before.items()}
    known_at, mask = capture.now(), masking_on()
    plans = []
    try:
        for path in capture._files():
            key = str(path)
            response = native.ask(
                op="capture",
                db=str(capture.store.path),
                client=capture.CLIENT,
                reader=reader,
                path=key,
                offset=int(offsets.get(key, 0)),
                now=known_at,
                mask=mask,
                quiet=quiet,
                epoch_now=time.time(),
                settle=capture.ACTIONS_SETTLE,
                said_at=said_ats.get(key),
            )
            plan = response["plan"]
            if plan.get("missing"):
                continue
            plans.append((key, plan))
            if "session" in plan:
                quiet[plan["session"]] = plan["quiet"]
                if reader == "cursor" and plan["said_seen"]:
                    said_ats[key] = plan["said_at"]
    except Exception:
        return None  # still no effects; the Python reader can take over

    # Migration cleanup uses the existing erase path, including sharing/tombstones.
    # It also removes transcripts stored by an older version's filtering rules.
    if not purged:
        capture._purge_summaries()
        capture._summaries_purged = True
    new_offsets = dict(offsets)
    recorded, scanned_rows, redactions, unknown = [], 0, 0, {}
    for key, plan in plans:
        scanned_rows += plan["scanned_rows"]
        redactions += plan["redactions"]
        for name, count in plan["unknown_blocks"].items():
            unknown[name] = unknown.get(name, 0) + count
        for event in plan["events"]:
            if event["kind"] == "forget":
                capture._forget_exchange(plan["session"], event["at"], capture._forget_sessions)
            elif event["kind"] == "resume":
                capture._forget_sessions[plan["session"]]["quiet"] = False
            else:
                turn = event["turn"]
                cwd = turn["cwd"]
                folder = str(Path(cwd).resolve()) if isinstance(cwd, str) and cwd else None
                turn["scope"] = capture.workspace_scopes.get(folder, "global")
                outcome = capture.store.record(turn)
                if capture.publish and outcome.get("disposition") == "RECORDED":
                    try:
                        capture.publish(turn)
                    except Exception:
                        pass  # same offline sharing behavior as the reference
                recorded.append(outcome)
        new_offsets[key] = plan["offset"]
        if reader == "cursor" and "session" in plan:
            capture._said_ats = said_ats
            capture._source, capture._said_at = key, plan["said_at"]
    if new_offsets != offsets or capture._forget_sessions != forget_before or not purged:
        capture._write_state(new_offsets)
    result = {
        "status": "TURNS_RECORDED" if recorded else "NO_NEW_TURNS",
        "recorded_turns": len(recorded),
        "scanned_rows": scanned_rows,
        "redactions": redactions,
        "record_results": recorded,
    }
    if unknown:
        result["unknown_blocks"] = unknown
    return result
