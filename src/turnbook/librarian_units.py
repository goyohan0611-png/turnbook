"""Deterministic, rebuildable librarian exchange units; no generative model.

Metadata comes only from explicit session/turn fields and literal Did: lines. An
assistant message without a preceding user is not silently attached to another
exchange. Context links span sessions within one history, never other histories.
Prepared text is question independent; pair truncation includes four XLM-R tokens.
Use build_prepared_units(history, history_id, tokenizer) for the complete reference output.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
import sqlite3
import struct
import time

VERSION = "exchange-v1"
FILE = re.compile(
    r"(?<!\w)(?:[A-Za-z]:[/\\]|/)?(?:[\w.@-]+[/\\])*[\w.@-]+\.(?:rs|py|tsx?|jsx?|json|toml|md|sql|ya?ml|css|html|sh|cpp|h)(?!\w)"
)
CHANGED = re.compile(
    r"\b(?:edit(?:ed)?|modif(?:y|ied)|add(?:ed)?|creat(?:e|ed)|chang(?:e|ed)|"
    r"delet(?:e|ed)|renam(?:e|ed)|updat(?:e|ed)|fix(?:ed)?|patch(?:ed)?)\b|"
    r"수정|추가|생성|변경|삭제",
    re.I,
)


def build_units(history, history_id):
    units, references = [], {}
    for s, session in enumerate(history["sessions"]):
        turns = session["turns"]
        t = 0
        while t < len(turns):
            user = turns[t]
            if user["role"] != "user":
                t += 1
                continue
            refs = [[s, t]]
            assistant = {}
            if t + 1 < len(turns) and turns[t + 1]["role"] == "assistant":
                assistant = turns[t + 1]
                refs.append([s, t + 1])
            uid = f"{history_id}:s{s}:u{t}"
            did = [
                line.strip()
                for line in assistant.get("text", "").splitlines()
                if line.strip().startswith("Did:")
            ]
            files = sorted(
                set(
                    session.get("files_changed", [])
                    + user.get("files_changed", [])
                    + assistant.get("files_changed", [])
                    + [
                        m.group(0)
                        for line in did
                        if CHANGED.search(line)
                        for m in FILE.finditer(line)
                    ]
                )
            )
            header = {
                "date": session["date"],
                "app": user.get("app", session.get("app", history.get("app", "unknown"))),
                "project_folder": user.get(
                    "project_folder",
                    session.get("project_folder", history.get("project_folder", "unknown")),
                ),
                "files_changed": files,
                "did": did,
            }
            lines = [
                f"Date: {header['date']}",
                f"App: {header['app']}",
                f"Project: {header['project_folder']}",
            ]
            if files:
                lines.append("Files: " + ", ".join(files))
            lines.extend(did)
            unit = {
                "id": uid,
                "history": history_id,
                "refs": refs,
                "header": header,
                "header_text": "\n".join(lines),
                "user": user["text"],
                "assistant": assistant.get("text", ""),
                "previous_id": None,
                "next_id": None,
                "version": VERSION,
            }
            unit["text"] = (
                unit["header_text"]
                + "\nUser: "
                + unit["user"]
                + "\nAssistant: "
                + unit["assistant"]
            )
            unit["source_sha256"] = hashlib.sha256(
                json.dumps(unit, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            units.append(unit)
            for ref in refs:
                references[tuple(ref)] = uid
            t += len(refs)
    for i, unit in enumerate(units):
        unit["previous_id"] = units[i - 1]["id"] if i else None
        unit["next_id"] = units[i + 1]["id"] if i + 1 < len(units) else None
    return units, references


def clip(text, tokenizer, budget):
    """Character-prefix clipping measured by the actual tokenizer, with no decode drift."""
    if len(tokenizer.pieces(text)) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer.pieces(text[:mid])) <= budget:
            lo = mid
        else:
            hi = mid - 1
    result = text[:lo]
    while len(tokenizer.pieces(result)) > budget:
        result = result[:-1]
    return result


def prepare(unit, tokenizer, budget=96):
    # Give both speakers space: a long user request cannot erase the assistant's work.
    header = clip(unit["header_text"], tokenizer, max(10, min(20, budget // 5)))
    available = max(0, budget - len(tokenizer.pieces(header + "\nUser: \nAssistant: ")))
    user_budget = min(len(tokenizer.pieces(unit["user"])), available // 2)
    assistant_budget = min(len(tokenizer.pieces(unit["assistant"])), available - user_budget)
    user_budget = min(len(tokenizer.pieces(unit["user"])), available - assistant_budget)
    while True:
        text = header + "\nUser: " + clip(unit["user"], tokenizer, user_budget)
        text += "\nAssistant: " + clip(unit["assistant"], tokenizer, assistant_budget)
        if len(tokenizer.pieces(text)) <= budget:
            return text
        if user_budget > assistant_budget:
            user_budget -= 1
        elif assistant_budget:
            assistant_budget -= 1
        else:
            return clip(text, tokenizer, budget)


def prepared_pair(first, second, tokenizer, maximum=128):
    """Stable text pair with actual pair tokens <=128, including special tokens."""
    first, second = str(first), str(second)
    budget = maximum - 4
    a, b = len(tokenizer.pieces(first)), len(tokenizer.pieces(second))
    while a + b > budget:
        if a > b:
            a -= 1
        else:
            b -= 1
    return clip(first, tokenizer, a), clip(second, tokenizer, b)


def build_prepared_units(history, history_id, tokenizer):
    """Build metadata, exchange links, and both ready-to-score text variants in one call."""
    units, references = build_units(history, history_id)
    for unit in units:
        unit["prepared_text"] = prepare(unit, tokenizer, budget=96)
        unit["prepared_save_text"] = prepare(unit, tokenizer, budget=62)
    return units, references


def schema(db):
    """Additive only: older readers/writers keep the original columns and FTS."""
    db.executescript(Path(__file__).with_suffix(".sql").read_text(encoding="utf-8"))
    db.executescript(Path(__file__).with_name("librarian_shelving.sql").read_text(encoding="utf-8"))


def seed(db, limit=32):
    """Resumable old-store discovery; never called by a hook or schema migration."""
    row = db.execute("SELECT value FROM store_flags WHERE name='librarian_seed'").fetchone()
    after = int(row[0]) if row else 0
    rows = db.execute(
        "SELECT revision,client,client_session_id,source_path FROM "
        "conversation_turns WHERE revision>? ORDER BY revision LIMIT ?",
        (after, limit),
    ).fetchall()
    with db:
        for revision, client, session, source in rows:
            db.execute(
                "INSERT OR IGNORE INTO librarian_unit_jobs VALUES(?,?,?,1)",
                (client, session, source),
            )
            after = revision
        db.execute("INSERT OR REPLACE INTO store_flags VALUES('librarian_seed',?)", (str(after),))
    return len(rows)


def history_for(db, client, session, source):
    from turnbook.packing import unpack

    rows = db.execute(
        "SELECT turn_id,role,content_redacted,content_z,happened_at,cwd "
        "FROM conversation_turns WHERE client=? AND client_session_id=? AND "
        "source_path=? ORDER BY source_ordinal,revision",
        (client, session, source),
    ).fetchall()
    turns = [
        {
            "role": r[1],
            "text": unpack(r[2], r[3]),
            "app": client,
            "project_folder": r[5] or "unknown",
        }
        for r in rows
    ]
    history = {"sessions": [{"date": rows[0][4][:10] if rows else "", "turns": turns}]}
    identity = client + ":" + session + ":" + hashlib.sha256(source.encode()).hexdigest()[:16]
    return history, identity, [r[0] for r in rows]


def backfill(db, tokenizer, tokenizer_sha256, embed, model, *, paced=True):
    """One queued source, optimistic commit; a concurrent save leaves its job pending."""
    began = time.monotonic()
    seed(db)
    job = db.execute(
        "SELECT client,session_id,source_path,generation FROM librarian_unit_jobs "
        "ORDER BY client,session_id,source_path LIMIT 1"
    ).fetchone()
    if not job:
        return 0
    client, session, source, generation = job
    history, identity, ids = history_for(db, client, session, source)
    units, _ = build_prepared_units(history, identity, tokenizer)
    ready = []
    for unit in units:
        user = ids[unit["refs"][0][1]]
        assistant = ids[unit["refs"][1][1]] if len(unit["refs"]) > 1 else None
        cached = db.execute(
            "SELECT vector FROM librarian_units WHERE id=? AND source_sha256=? "
            "AND tokenizer_sha256=? AND vector_model=?",
            (unit["id"], unit["source_sha256"], tokenizer_sha256, model),
        ).fetchone()
        if cached:
            blob = cached[0]
        else:
            vector = embed([unit["prepared_text"]])[0]
            if len(vector) == 0 or not all(__import__("math").isfinite(v) for v in vector):
                raise ValueError("UNIT_VECTOR_INVALID")
            # Match the piece cache's float16 precision, widened to persistent float32 bytes.
            vector = struct.unpack(
                "<" + "e" * len(vector), struct.pack("<" + "e" * len(vector), *vector)
            )
            blob = struct.pack("<" + "f" * len(vector), *vector)
        values = (
            unit["id"],
            client,
            session,
            source,
            user,
            assistant,
            unit["previous_id"],
            unit["next_id"],
            unit["source_sha256"],
            tokenizer_sha256,
            json.dumps(unit, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            unit["prepared_text"],
            unit["prepared_save_text"],
            blob,
            model,
        )
        with db:
            current = db.execute(
                "SELECT generation FROM librarian_unit_jobs WHERE client=? "
                "AND session_id=? AND source_path=?",
                (client, session, source),
            ).fetchone()
            if current is None or current[0] != generation:
                return 0
            db.execute(
                "INSERT OR REPLACE INTO librarian_units VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                values,
            )
        ready.append(unit["id"])
        if paced:
            time.sleep(max(0.01, (time.monotonic() - began) * 2))
            began = time.monotonic()
    with db:
        current = db.execute(
            "SELECT generation FROM librarian_unit_jobs WHERE client=? AND "
            "session_id=? AND source_path=?",
            (client, session, source),
        ).fetchone()
        if current is None or current[0] != generation:
            return 0
        placeholders = ",".join("?" for _ in ready) or "NULL"
        db.execute(
            "DELETE FROM librarian_units WHERE client=? AND session_id=? AND source_path=? "
            "AND id NOT IN (" + placeholders + ")",
            (client, session, source, *ready),
        )
        db.execute(
            "DELETE FROM librarian_unit_jobs WHERE client=? AND session_id=? AND "
            "source_path=? AND generation=?",
            tuple(job),
        )
    return len(ready)


def prepared_texts(db, turns):
    """No tokenization or text assembly on recall. None keeps the shipped order."""
    result = []
    try:
        for turn in turns:
            found = db.execute(
                "SELECT prepared_text FROM librarian_units u WHERE (user_turn_id=? "
                "OR assistant_turn_id=?) AND NOT EXISTS (SELECT 1 FROM librarian_unit_jobs j "
                "WHERE j.client=u.client AND j.session_id=u.session_id AND "
                "j.source_path=u.source_path) LIMIT 1",
                (turn.get("turn_id", ""),) * 2,
            ).fetchone()
            if found is None:
                return None
            result.append(found[0])
    except sqlite3.OperationalError:
        return None
    return result


_workers = set()


def pending_units(db):
    return bool(db.execute(
        "SELECT EXISTS(SELECT 1 FROM librarian_unit_jobs) OR EXISTS(SELECT 1 FROM "
        "conversation_turns WHERE revision>COALESCE((SELECT CAST(value AS INTEGER) "
        "FROM store_flags WHERE name='librarian_seed'),0))"
    ).fetchone()[0])


def start(path, embedder):
    """Only the capture service starts this single paced background worker."""
    import threading

    from turnbook.local_embedder import LocalEmbedder

    if LocalEmbedder.CORE is not None and LocalEmbedder.CORE.alive():
        return  # the native service owns the one unit worker

    key = str(Path(path).resolve())
    if key in _workers:
        return
    _workers.add(key)

    def work():
        if __import__("os").name == "nt":
            import ctypes

            ctypes.windll.kernel32.GetCurrentThread.restype = ctypes.c_void_p
            ctypes.windll.kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -1)
        from turnbook.librarian import folder
        from turnbook.librarian_tokenizer import CompactTokenizer

        tok = None
        encoder = None
        used = time.monotonic()
        failed_prepare = -60.0
        while Path(key).is_file():
            db = None
            try:
                db = sqlite3.connect(key, timeout=1)
                schema(db)
                pending = pending_units(db)
                if pending and tok is None:
                    from turnbook.librarian_assets import prepare

                    if time.monotonic() - failed_prepare < 60:
                        time.sleep(2)
                        continue
                    try:
                        prepare()
                    except Exception:
                        failed_prepare = time.monotonic()
                        raise
                    file = folder() / "sentencepiece.bpe.model"
                    digest = hashlib.sha256(file.read_bytes()).hexdigest()
                    tok = CompactTokenizer(file)

                def vector(texts):
                    nonlocal encoder
                    if encoder is None:
                        from turnbook.librarian_vectors import UnitEncoder

                        encoder = UnitEncoder(embedder.model_name)
                    return encoder.encode(texts)

                if pending and tok is not None:
                    backfill(db, tok, digest, vector, embedder.model_name)
                    used = time.monotonic()
                from turnbook.librarian import idle_minutes

                if time.monotonic() - used >= idle_minutes() * 60:
                    tok = encoder = None
                from turnbook import librarian_shelving

                if librarian_shelving.enabled() and librarian_shelving.pending_relations(db):
                    score, model_sha = librarian_shelving.scorer()
                    librarian_shelving.shelve(db, score, model_sha, active=True)
            except Exception:
                pass
            finally:
                if db is not None:
                    db.close()
            time.sleep(2)
        _workers.discard(key)

    threading.Thread(target=work, name="librarian-units", daemon=True).start()
