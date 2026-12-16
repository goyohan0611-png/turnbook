"""Round-3 newer-value labels; high confidence only, originals always retained."""

from __future__ import annotations

import math
import threading
import time

LABELS = ("newer_value", "same_task", "throwaway", "unrelated")
THRESHOLD = 0.99662099207752  # synthetic dev only; research/librarian_newer_value_metrics.json
HEAD_VERSION = "round3-newer-value-v1"


def enabled():
    if __import__("os").environ.get("TURNBOOK_LIBRARIAN") == "0":
        return False
    from turnbook.sharing import _config

    config = _config()
    return config.get("librarian_save", True) is not False and config.get("librarian") is not False


def relation(logits):
    if len(logits) != 4 or not all(math.isfinite(v) for v in logits):
        raise ValueError("LIBRARIAN_SAVE_REQUIRES_FOUR_FINITE_LOGITS")
    return LABELS[max(range(4), key=lambda i: logits[i])]


def selected(logits):
    label = relation(logits)
    maximum = max(logits)
    values = [math.exp(float(v) - maximum) for v in logits]
    return label == "newer_value" and values[0] / sum(values) > THRESHOLD


def shelve(db, score, model_sha256, *, active=None, paced=True):
    if not (enabled() if active is None else active):
        return 0
    row = db.execute(
        "SELECT u.id,u.source_sha256,u.prepared_save_text,t.revision "
        "FROM librarian_relation_jobs j JOIN librarian_units u ON u.id=j.unit_id "
        "JOIN conversation_turns t ON t.turn_id=u.user_turn_id "
        "WHERE NOT EXISTS(SELECT 1 FROM librarian_unit_jobs b WHERE b.client=u.client "
        "AND b.session_id=u.session_id AND b.source_path=u.source_path) "
        "ORDER BY t.revision,u.id LIMIT 1"
    ).fetchone()
    if row is None:
        return 0
    uid, source, text, revision = row
    candidates = db.execute(
        "SELECT u.id,u.source_sha256,u.prepared_save_text "
        "FROM librarian_units u JOIN conversation_turns t ON "
        "t.turn_id=u.user_turn_id WHERE t.revision<? AND NOT EXISTS("
        "SELECT 1 FROM librarian_unit_jobs b WHERE b.client=u.client "
        "AND b.session_id=u.session_id AND b.source_path=u.source_path) "
        "ORDER BY t.revision DESC,u.id LIMIT 10",
        (revision,),
    ).fetchall()
    count = 0
    for old, old_source, old_text in candidates:
        began = time.monotonic()
        logits = [float(v) for v in score(text, old_text)]
        keep = selected(logits)
        with db:
            # Forget, a new reply or model work racing a source rebuild cannot resurrect labels.
            fresh = db.execute(
                "SELECT 1 FROM librarian_units a,librarian_units b "
                "WHERE a.id=? AND a.source_sha256=? AND b.id=? AND b.source_sha256=?",
                (uid, source, old, old_source),
            ).fetchone()
            if fresh and keep:
                db.execute(
                    "INSERT OR REPLACE INTO librarian_relations VALUES(?,?,?,?,?,?,?,?,?)",
                    (uid, old, source, old_source, "newer_value",
                     *_score_fields(logits), model_sha256),
                )
                count += 1
        if paced:
            time.sleep(max(0.01, (time.monotonic() - began) * 2))
    with db:
        db.execute(
            "DELETE FROM librarian_relation_jobs WHERE unit_id=? AND source_sha256=?", (uid, source)
        )
    return count


def _score_fields(logits):
    import json

    # Keep exact float32 values, the chosen raw logit, and the head version for audit/rebuild.
    return max(logits), json.dumps(logits, separators=(",", ":")), HEAD_VERSION


def prefer_newer(db, turns):
    """Stable topological order, bounded to the candidates already present."""
    if not enabled() or len(turns) < 2:
        return turns
    import json

    from turnbook.librarian_assets import MANIFEST

    try:
        from turnbook.librarian import TOP

        ids = [t.get("turn_id", "") for t in turns[:TOP]]
        rows = db.execute(
            "SELECT n.user_turn_id,n.assistant_turn_id,o.user_turn_id,o.assistant_turn_id "
            "FROM librarian_relations r JOIN librarian_units n ON n.id=r.new_unit_id "
            "JOIN librarian_units o ON o.id=r.existing_unit_id "
            "WHERE r.label='newer_value' AND r.head_version=? AND r.model_sha256=? "
            "AND n.source_sha256=r.new_source_sha256 "
            "AND o.source_sha256=r.existing_source_sha256 "
            "AND (n.user_turn_id IN (SELECT value FROM json_each(?)) "
            "OR n.assistant_turn_id IN (SELECT value FROM json_each(?))) "
            "AND NOT EXISTS(SELECT 1 FROM librarian_unit_jobs j WHERE "
            "(j.client=n.client AND j.session_id=n.session_id AND j.source_path=n.source_path) "
            "OR (j.client=o.client AND j.session_id=o.session_id AND j.source_path=o.source_path))",
            (HEAD_VERSION, MANIFEST["files"][0]["sha256"], json.dumps(ids), json.dumps(ids)),
        ).fetchall()
        edges = {(i, j) for row in rows for i, a in enumerate(ids) for j, b in enumerate(ids)
                 if i != j and a in row[:2] and b in row[2:]}
        order = []
        remaining = list(range(len(ids)))
        while remaining:
            ready = next((i for i in remaining if not any(
                a in remaining and b == i for a, b in edges)), None)
            if ready is None:  # malformed/cyclic derived data cannot disturb the search
                return turns
            order.append(ready)
            remaining.remove(ready)
        return [turns[i] for i in order] + turns[TOP:]
    except Exception:
        return turns


_loaded = None  # only a callable and model hash; the callable never captures an ONNX session
_save_cache = None
_save_source = None
_save_used = 0.0
_save_lock = threading.Lock()
_save_reaper_started = False


def pending_relations(db):
    return db.execute(
        "SELECT 1 FROM librarian_relation_jobs j JOIN librarian_units u ON u.id=j.unit_id "
        "WHERE NOT EXISTS(SELECT 1 FROM librarian_unit_jobs b WHERE b.client=u.client "
        "AND b.session_id=u.session_id AND b.source_path=u.source_path) LIMIT 1"
    ).fetchone() is not None


def unload():
    global _loaded, _save_cache
    with _save_lock:
        _loaded = _save_cache = None


def expire_idle():
    global _save_cache
    from turnbook.librarian import idle_minutes

    if not _save_lock.acquire(blocking=False):
        return False
    try:
        if _save_cache is not None and time.monotonic() - _save_used >= idle_minutes() * 60:
            _save_cache = None
            return True
    finally:
        _save_lock.release()
    return False


def _load_save(path):
    import onnxruntime as ort

    from turnbook.librarian_assets import folder, prepare, verified
    from turnbook.librarian_tokenizer import CompactTokenizer

    if path.parent == folder() and not verified(path.parent):
        prepare()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    tok = CompactTokenizer(path.with_name("sentencepiece.bpe.model"))
    return session, tok, {v.name for v in session.get_inputs()}


def _score_save(a, b):
    global _save_cache, _save_used, _save_reaper_started
    import numpy as np

    from turnbook.librarian_units import prepared_pair

    if not enabled():
        raise RuntimeError("no_librarian")
    with _save_lock:
        if _save_cache is None:
            _save_cache = _load_save(_save_source)
        if not _save_reaper_started:
            _save_reaper_started = True

            def reap():
                while True:
                    time.sleep(1)
                    expire_idle()

            threading.Thread(target=reap, name="librarian-save-idle", daemon=True).start()
        try:
            session, tok, wanted = _save_cache
            e = tok.encode(*prepared_pair(a, b, tok))
            feed = {
                k: np.asarray([v], dtype=np.int64)
                for k, v in (
                    ("input_ids", e.ids),
                    ("attention_mask", e.attention_mask),
                    ("token_type_ids", e.type_ids),
                )
                if k in wanted
            }
            logits = session.run(None, feed)[0].reshape(-1)
            if len(logits) != 5:
                raise ValueError("LIBRARIAN_SAVE_REQUIRES_ROUND3_FIVE_LOGITS")
            return logits[1:].tolist()
        finally:
            _save_used = time.monotonic()


def scorer():
    """A model-free proxy: even an empty/first-unit save job does not load a model."""
    global _loaded, _save_source, _save_cache
    import hashlib

    from turnbook.librarian import FILES, folder
    from turnbook.librarian_assets import MANIFEST
    from turnbook.librarian_assets import folder as asset_folder

    root = folder()
    if root == asset_folder():
        path = root / MANIFEST["files"][0]["name"]
        digest = MANIFEST["files"][0]["sha256"]
    else:
        path = next((root / f for f in FILES if (root / f).exists()), None)
        if path is None:
            raise FileNotFoundError("LIBRARIAN_SAVE_MODEL_MISSING")
        digest = None
    with _save_lock:
        if _loaded is not None and path == _save_source:
            return _loaded
        _save_source = path
        _save_cache = None
        _loaded = (_score_save, digest or hashlib.sha256(path.read_bytes()).hexdigest())
        return _loaded
