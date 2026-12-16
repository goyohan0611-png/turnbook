"""DRAFT folder byte planning only; no project/model imports at module import time.

CLIENT is injected by an already-running native capture supervisor. Never starts a core.
The reference remains callable without consulting CLIENT, even with core:true.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json
import secrets

MAX_LINE = 4 << 20
CLIENT = None
_LIVE = ContextVar("sharing_folder_client", default=None)


@contextmanager
def using(client):
    """Bind a live supervisor core only for this pull call/thread; no model import/start."""
    token = _LIVE.set(client)
    try:
        yield
    finally:
        _LIVE.reset(token)


def startup_read_root(capture_config, settings):
    """Resolve only literal trusted settings; never calls folder()/Postgres/code discovery.

    Matches AutomaticCaptureService._shared: explicit capture memory_folder wins, then env,
    then ordinary settings. Scope is immutable for the child lifetime; changes use reference.
    """
    import os

    raw = (
        capture_config.get("memory_folder")
        or os.environ.get("TURNBOOK_FOLDER")
        or settings.get("memory_folder")
    )
    if (
        not isinstance(raw, str)
        or not raw
        or raw == "local"
        or raw.startswith(("postgres://", "postgresql://", "gm1.", "gmt1."))
    ):
        return None
    try:
        root = Path(raw).expanduser().resolve()
        return str(root) if (root / "log").is_dir() else None
    except (OSError, ValueError):
        return None


def dispatched_new_lines(db, shared, sharing):
    """Product wrapper: Postgres/default-off/no live client preserve the original function."""
    client = _LIVE.get() or CLIENT
    if sharing.is_database(shared) or sharing._config().get("core") is not True or client is None:
        return sharing._new_lines_python(db, shared)
    return new_folder_lines(db, shared, sharing, native=client)


def wire_size(value):
    """Matches Client._send including the assigned id and terminating LF."""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8")) + 1


def reference_plan(files, *, batch_bytes, mark_bytes):
    """Independent pure Python I/O reference; never dispatches to native or touches a DB.

    files is the ordered manifest captured by Python: source/path/offset/mark.
    This intentionally retains the original unconditional extra readline condition.
    """
    chunks, budget, more = [], batch_bytes, False

    def mark(handle, end):
        handle.seek(max(0, end - mark_bytes))
        return hashlib.sha256(handle.read(min(end, mark_bytes))).hexdigest()

    for entry in files:
        if budget <= 0:
            more = True
            break
        source, log = entry["source"], Path(entry["path"])
        start, previous = entry["offset"], entry["mark"]
        size = log.stat().st_size
        with log.open("rb") as handle:
            if size < start or (start and previous and mark(handle, start) != previous):
                start = 0
            if size == start:
                continue
            handle.seek(start)
            data = handle.read(budget)
            if start + len(data) < size:
                data += handle.readline()
            complete = data[: data.rfind(b"\n") + 1]
            end = start + len(complete)
            more = more or start + len(data) < size
            budget -= len(complete)
            if complete:
                chunks.append(
                    {
                        "source": source,
                        "raw_hex": complete.hex(),
                        "end": end,
                        "mark": mark(handle, end),
                    }
                )
    return {"chunks": chunks, "more": more}


def _checked_plan(answer, files):
    """Reject the entire reply before opening/decrypting/importing any of its records."""
    if answer.get("ok") is not True or wire_size(answer) > MAX_LINE:
        return None
    plan = answer.get("plan")
    if not isinstance(plan, dict) or type(plan.get("more")) is not bool:
        return None
    if not isinstance(plan.get("chunks"), list):
        return None
    positions = {item["source"]: i for i, item in enumerate(files)}
    previous = -1
    for chunk in plan["chunks"]:
        if not isinstance(chunk, dict) or set(chunk) != {"source", "raw_hex", "end", "mark"}:
            return None
        source = chunk["source"]
        if not isinstance(source, str) or source not in positions or positions[source] <= previous:
            return None
        previous = positions[source]
        encoded, end, mark = chunk["raw_hex"], chunk["end"], chunk["mark"]
        if (
            not isinstance(encoded, str)
            or not encoded
            or len(encoded) % 2
            or any(c not in "0123456789abcdef" for c in encoded)
            or type(end) is not int
            or end < len(encoded) // 2
            or not isinstance(mark, str)
            or len(mark) != 64
            or any(c not in "0123456789abcdef" for c in mark)
        ):
            return None
        if not bytes.fromhex(encoded).endswith(b"\n"):
            return None
    return plan


def native_plan(client, db_path, shared, files, *, batch_bytes, mark_bytes):
    try:
        return _native_plan(
            client, db_path, shared, files, batch_bytes=batch_bytes, mark_bytes=mark_bytes
        )
    except Exception:
        return None


def _native_plan(client, db_path, shared, files, *, batch_bytes, mark_bytes):
    """None means whole reference fallback; this function has no persistence side effects."""
    if client is None:
        return None
    common = {"db": str(Path(db_path).resolve()), "root": str(Path(shared).resolve())}
    seen = set()
    for item in files:
        source = item["source"]
        # Do not silently reinterpret a foreign manifest path as this root/source.
        expected = Path(shared) / "log" / source
        if (
            source in seen
            or Path(item["path"]).absolute() != expected.absolute()
            or Path(source).name != source
        ):
            return None
        seen.add(source)
    request = {
        **common,
        "op": "sharing_folder_plan",
        "id": secrets.token_hex(8),
        "files": [{k: item[k] for k in ("source", "offset", "mark")} for item in files],
        "batch_bytes": batch_bytes,
        "mark_bytes": mark_bytes,
    }
    try:
        # Do not send even a capability probe for an oversized manifest.
        if wire_size(request) > MAX_LINE or not client.alive():
            return None
        support = {**common, "op": "sharing_folder_support", "id": secrets.token_hex(8)}
        if wire_size(support) > MAX_LINE:
            return None
        capability = client.ask(**support)
        if (
            capability.get("ok") is not True
            or wire_size(capability) > MAX_LINE
            or capability.get("id") != support["id"]
            or capability.get("sharing_folder_plan") != 1
            or capability.get("raw_encoding") != "hex"
        ):
            return None
        answer = client.ask(**request)
        if answer.get("id") != request["id"]:
            return None
        return _checked_plan(answer, files)
    except Exception:
        # An uncertain read has no durable effects; replay ALL reference reads, never a prefix.
        return None


def new_folder_lines(db, shared, sharing, *, native=None, force_reference=False):
    """Folder branch replacement; Python retains the original prelude and commit caller.

    sharing is the already-imported module supplied by sharing._new_lines. Keeping it injected
    makes this module importable for byte-only checks with no product import side effects.
    """
    original = getattr(sharing, "_new_lines_python", None)
    if force_reference and original is not None:
        return original(db, shared)
    opener = sharing._opener(shared)
    if sharing._marker(shared).exists() and sharing._line_key(shared) is None:
        return [], [], False
    if sharing._config().get("folder_reread") == sharing._folder_id(shared):
        db.execute("DELETE FROM brain_log_cursor WHERE source NOT LIKE 'postgres%'")
        db.commit()
        sharing._save({"folder_reread": None})
    files = []
    try:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        for log in sorted((Path(shared) / "log").glob("*.jsonl")):
            row = db.execute(
                "SELECT offset, mark FROM brain_log_cursor WHERE source=?", (log.name,)
            ).fetchone()
            start, mark = row if row else (0, None)
            files.append({"source": log.name, "path": str(log), "offset": start, "mark": mark})
    except Exception:
        if original is not None:
            return original(db, shared)
        raise
    options = {"batch_bytes": sharing.BATCH_BYTES, "mark_bytes": sharing.MARK_BYTES}
    plan = None
    if not force_reference and sharing._config().get("core") is True:
        # PRAGMA database_list is a read; use the main connection's actual file, not global config.
        database = next(
            (row[2] for row in db.execute("PRAGMA database_list") if row[1] == "main"), ""
        )
        if database:
            plan = native_plan(
                native if native is not None else CLIENT, database, shared, files, **options
            )
    if plan is None:
        if original is not None:
            # Replay the preserved full folder function, including fresh manifest/error ordering.
            # The Python reread prelude already committed by design; its flag is now cleared.
            return original(db, shared)
        plan = reference_plan(files, **options)
    if original is not None and db.execute("PRAGMA data_version").fetchone()[0] != version:
        # Another connection committed while the manifest/native read was in flight.
        # Discard every candidate and re-enter the original interleaved query/read algorithm.
        return original(db, shared)
    lines, cursors = [], []
    for chunk in plan["chunks"]:
        complete = bytes.fromhex(chunk["raw_hex"])
        cursors.append((chunk["source"], chunk["end"], chunk["mark"]))
        lines += [
            line
            for line in (
                opener(line.strip())
                for line in complete.decode("utf-8", "replace").splitlines()
                if line.strip()
            )
            if line is not None
        ]
    return lines, cursors, plan["more"]
