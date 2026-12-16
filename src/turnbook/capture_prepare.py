"""Compatibility plans collected in memory; Rust still owns writes and scheduling."""

from pathlib import Path


def reader(request):
    from turnbook import conversation_memory as memory

    classes = {
        "codex": memory.CodexConversationCapture,
        "claude-code": memory.ClaudeCodeConversationCapture,
        "copilot-cli": memory.CopilotConversationCapture,
        "cursor": memory.CursorConversationCapture,
    }
    path = Path(request["path"])
    store = object.__new__(memory.ConversationMemoryStore)
    store.path, store.clock = Path(request["db"]), "SOURCE_LOCAL"
    capture = classes[request["reader"]](
        path.parent,
        store,
        state_path=path.parent / ".turnbook-plan-not-written.json",
        now=lambda: request["now"],
    )
    capture.CLIENT = request["client"]
    capture._files = lambda: [path]
    return capture, store, path


def prepare(request):
    if not Path(request["path"]).is_file():
        return {"missing": True}
    capture, store, path = reader(request)
    capture._forget_sessions = {
        sid: {"quiet": bool(quiet)} for sid, quiet in request.get("quiet", {}).items()
    }
    capture._summaries_purged = True
    capture._said_ats = {str(path): request.get("said_at")}
    session, cwd, _ = capture._session_meta(path)
    offsets = {str(path): request.get("offset", 0)}
    capture._load_state = lambda: dict(offsets)
    capture._write_state = offsets.update
    events = []

    def record(turn):
        events.append({"kind": "turn", "turn": turn})
        return {"turn_id": turn["turn_id"], "revision": 0, "disposition": "RECORDED"}

    def forget(sid, at, sessions):
        events.append({"kind": "forget", "at": at})
        sessions[sid] = {"signal_at": store._time(at), "quiet": True}

    original = capture._prepare

    def raw(role, text):
        prepared = original(role, text)
        if (
            role == "user"
            and prepared is not None
            and capture._forget_sessions.get(session, {}).get("quiet")
        ):
            events.append({"kind": "resume"})
        return prepared

    store.record = record
    capture._forget_exchange = forget
    capture._prepare = raw
    result = capture._scan_python()
    return {
        "offset": offsets[str(path)],
        "scanned_rows": result["scanned_rows"],
        "events": events,
        "redactions": result["redactions"],
        "unknown_blocks": result.get("unknown_blocks", {}),
        "session": session,
        "cwd": cwd,
        "quiet": capture._forget_sessions.get(session, {}).get("quiet", False),
        "said_at": getattr(capture, "_said_at", None),
        "said_seen": True,
    }


def cleanup(request):
    capture, _, _ = reader(request)
    result = {}

    def collect(hashes, ids):
        result.update(hashes=sorted(set(hashes)), ids=sorted(set(ids)))
        return len(ids)

    capture._erase_by_hash = collect
    capture._purge_summaries()
    return result
