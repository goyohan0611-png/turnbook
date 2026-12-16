"""The librarian: a small local model that reads each candidate with the question and puts the one
that answers it first (docs/design/librarian.md). Search finds candidates fast; the librarian
orders the first TOP of them.

It runs in the capture service only, beside the embedder it lends: one copy for every app. The
per-message hook's packet is built there already; a memory server asks the service ("rank").
Anything missing (no model files, an older service, a slow answer, `"librarian": false` in
~/.turnbook/config.json) leaves the search's own order: it never stands in the way.
"""

from __future__ import annotations

from pathlib import Path
import os
import threading
import time

TOP = 10  # more did not help (research/librarian_pool_probe.py) and costs time
CHARS = 800  # what it was trained and measured on
TOKENS = 128
FILES = ("model.int8.onnx", "model.onnx")  # the smaller first, when it is there
IN_SERVICE = False  # set by the capture service (local_embedder.serve)
_lock = threading.Lock()
_busy = threading.Semaphore(1)  # the one scoring running now
_loaded: dict = {}
_reaper_started = False


def idle_minutes():
    from turnbook.sharing import _config

    value = _config().get("librarian_idle_minutes", 10)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 10.0
    import math

    return float(value) if math.isfinite(value) and value > 0 else 10.0


def expire_idle():
    """Drop both the ONNX session and tokenizer, while no inference is borrowing them."""
    if not _busy.acquire(blocking=False):
        return False
    try:
        with _lock:
            if ("session" in _loaded and time.monotonic() - _loaded.get("used_at", 0)
                    >= idle_minutes() * 60):
                del _loaded["session"]
                return True
    finally:
        _busy.release()
    return False


def _start_reaper():
    global _reaper_started
    if _reaper_started:
        return
    _reaper_started = True

    def reap():
        while True:
            time.sleep(1)
            expire_idle()

    threading.Thread(target=reap, name="librarian-idle", daemon=True).start()


def folder() -> Path:
    from turnbook.librarian_assets import folder as assets_folder

    return assets_folder()


def enabled() -> bool:
    if os.environ.get("TURNBOOK_LIBRARIAN") == "0":
        return False
    try:
        from turnbook.sharing import _config

        return _config().get("librarian", True) is not False
    except Exception:
        return True


def _session():
    """The ONNX session and tokenizer, cached until idle; None without verified files."""
    with _lock:
        if "session" in _loaded:
            return _loaded["session"]
        found = None
        try:
            from turnbook.librarian_assets import verified

            if not verified(folder()):
                _loaded["failed_at"] = time.monotonic()
                return None
            model = next((folder() / f for f in FILES if (folder() / f).exists()), None)
            if model is not None and any(
                (folder() / f).exists() for f in ("sentencepiece.bpe.model", "tokenizer.json")
            ):
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = 2  # never the whole CPU
                options.inter_op_num_threads = 1
                options.enable_cpu_mem_arena = False
                options.enable_mem_pattern = False
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                session = ort.InferenceSession(
                    str(model), options, providers=["CPUExecutionProvider"]
                )
                if (folder() / "sentencepiece.bpe.model").exists():
                    from turnbook.librarian_tokenizer import CompactTokenizer

                    tok = CompactTokenizer(folder() / "sentencepiece.bpe.model")
                else:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(folder() / "tokenizer.json"))
                tok.enable_truncation(TOKENS)
                tok.enable_padding()
                found = (session, tok, {i.name for i in session.get_inputs()})
        except Exception:
            found = None
        if found is not None:
            _loaded["session"] = found
            _loaded.pop("failed_at", None)
            _loaded["used_at"] = time.monotonic()
            _start_reaper()
        else:  # files installed later, or a passing failure: try again
            _loaded["failed_at"] = time.monotonic()
        return found


RETRY = 60.0  # after no model (or a failed load), look again this often


def _ready():
    """The loaded model, or None at once: a question never waits for it to load (the load runs
    in its own thread, started here if nothing started it)."""
    loaded = _loaded.get("session")
    if loaded is not None:
        _loaded["used_at"] = time.monotonic()
        return loaded
    if time.monotonic() - _loaded.get("failed_at", -RETRY) < RETRY:
        return None
    if _lock.acquire(blocking=False):
        try:
            if _loaded.get("loading"):
                return None
            _loaded["loading"] = True
        finally:
            _lock.release()

        def load():
            try:
                from turnbook.librarian_assets import prepare

                prepare()
                _session()
            except Exception:
                with _lock:
                    _loaded["failed_at"] = time.monotonic()
            finally:
                with _lock:
                    _loaded["loading"] = False

        threading.Thread(target=load, name="librarian-load", daemon=True).start()
    return None


LOCAL_WAIT = 1.5  # inside the hook's 2.5 s for the whole packet: late means unused
_request = threading.local()  # .until: when the request this thread answers must be answered


def answer_by(seconds: float) -> None:
    """The capture service got a request needing an answer within `seconds` (the hook's
    context): scoring then waits only what is left of it, never past it."""
    _request.until = time.monotonic() + seconds


def scores_here(question: str, texts: list[str]) -> list[float] | None:
    """Score each text for the question with this process's model (the capture service), within
    LOCAL_WAIT and what is left of the request's time; None when not loaded, or too slow."""
    if not texts or not enabled():
        return None
    wait = LOCAL_WAIT
    if getattr(_request, "until", None) is not None:
        wait = min(wait, _request.until - time.monotonic() - 0.2)  # 0.2: to send the packet
        if wait <= 0:
            return None
    from turnbook.local_embedder import LocalEmbedder

    core = LocalEmbedder.CORE
    loaded = None if core is not None and core.alive() else _ready()
    if loaded is None and core is None:
        return None
    if loaded is None:  # the Rust core's librarian, within the same wait
        try:
            return [float(x) for x in core.rank(question, texts, timeout=wait)]
        except Exception:
            return None
    if not _busy.acquire(blocking=False):  # one at a time: a late one never piles up
        return None
    result = []
    completed = threading.Event()
    until = time.monotonic() + wait

    def work():
        try:
            result.append(_score(loaded, question, texts))
        except Exception:
            pass  # optional scoring failure keeps the search's original order
        finally:
            _loaded["used_at"] = time.monotonic()
            _busy.release()
            completed.set()

    threading.Thread(target=work, daemon=True).start()
    completed.wait(max(0., until - time.monotonic()))
    return result[0] if result and time.monotonic() <= until else None


def _score(loaded, question, texts):
    import numpy as np

    session, tok, wanted = loaded
    from turnbook.librarian_units import prepared_pair

    result = []
    for text in texts:
        pair = prepared_pair(question, text, tok) if hasattr(tok, "pieces") else (question, text)
        enc = tok.encode_batch([pair])
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        out = session.run(None, {k: v for k, v in feed.items() if k in wanted})[0]
        result.append(float(out.reshape(-1)[0]))  # round 3: recall is logit zero
    return result


def scores(question: str, texts: list[str]) -> list[float] | None:
    """Scores from the service's librarian (or this process's, in the service); None: none."""
    if not enabled():
        return None
    if IN_SERVICE:
        return scores_here(question, texts)
    from turnbook.local_embedder import _service

    return _service.rank(question, texts)


def text_of(turn: dict) -> str:
    """A candidate as the librarian was trained to read it: date, who, what. The excerpt search
    found (content), not the whole turn's start: in a long turn the answer can be past 800."""
    if turn.get("librarian_text") is not None:
        return turn["librarian_text"]
    body = turn.get("content") or turn.get("full") or ""
    return f"[{str(turn.get('happened_at', ''))[:10]}] {turn.get('role', 'user')}: {body}"[:CHARS]


def reorder(question: str, turns: list[dict], top: int = TOP, *, db=None) -> list[dict]:
    """The first `top` turns in the librarian's order, the rest as they were. Plain score order:
    spreading the first ones over conversations, and a packet sized by how many it judged
    relevant, both measured worse (research/librarian_e2e.py, 11-04: 78% and 79% vs 80%)."""
    head = turns[:top]
    if len(head) < 2:
        return turns
    try:
        if db is not None:
            from turnbook.librarian_units import prepared_texts

            texts = prepared_texts(db, head)
            if texts is None:
                return turns
        else:
            texts = [text_of(t) for t in head]
        found = scores(question, texts)
    except Exception:
        found = None
    if not found or len(found) != len(head):
        return turns
    order = sorted(range(len(head)), key=lambda i: -found[i])
    ranked = [head[i] for i in order]
    if db is not None:
        from turnbook.librarian_shelving import prefer_newer

        ranked = prefer_newer(db, ranked)
    return ranked + turns[top:]
