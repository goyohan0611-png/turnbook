"""Give the first ten search candidates a second, local relevance score."""

from pathlib import Path
from threading import Event, Lock, Thread
import math
import os
import time

from turnbook import librarian_assets as assets
from turnbook.librarian_tokenizer import MAX_PAIR_TOKENS, CompactTokenizer, clip

TOP = 10
CHARS = 800
WAIT = 1.0  # the search has already found evidence when this optional step starts
RETRY = 30.0
_busy = Lock()
_loaded = None
_failed = None


class Librarian:
    def __init__(self, root: Path):
        if not assets.verified(root):
            raise ValueError("librarian assets are incomplete or corrupt")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(root / assets.MODEL), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = CompactTokenizer(root / assets.TOKENIZER)
        self.inputs = {item.name for item in self.session.get_inputs()}

    def scores(self, question, turns):
        """Score query/excerpt pairs using round 3's recall logit and token budget."""
        import numpy as np

        tok = self.tokenizer
        question = question[:CHARS]
        question_length = len(tok.pieces(question))
        scores = []
        for turn in turns:
            content = (turn.get("content") or "")[:CHARS]
            date = str(turn.get("happened_at") or "")[:10]
            user, assistant = ("", content) if turn.get("role") == "assistant" else (content, "")
            candidate = clip(f"Date: {date}\nUser: {user}\nAssistant: {assistant}", tok, 96)
            a, b = question_length, len(tok.pieces(candidate))
            while a + b > MAX_PAIR_TOKENS - 4:
                if a > b:
                    a -= 1
                else:
                    b -= 1
            row = tok.encode(clip(question, tok, a), clip(candidate, tok, b))
            feed = {
                "input_ids": row.ids,
                "attention_mask": row.attention_mask,
                "token_type_ids": row.type_ids,
            }
            logits = self.session.run(
                ["logits"], {key: np.asarray([feed[key]], dtype=np.int64) for key in self.inputs}
            )[0]
            scores.append(float(logits[0, 0]))
        return scores


def reorder(question, turns):
    """Preserve the hybrid order if disabled, unavailable, busy, or over budget."""
    if len(turns) < 2 or not question or os.environ.get("TURNBOOK_LIBRARIAN") == "0":
        return turns
    root = assets.folder()
    if not all((root / name).is_file() for name in assets.FILES) or not _busy.acquire(False):
        return turns
    head = turns[:TOP]
    finished = Event()
    scores = []

    def work():
        global _loaded, _failed
        try:
            if _failed and _failed[0] == root and time.monotonic() < _failed[1]:
                return
            if _loaded is None or _loaded[0] != root:
                _loaded = (root, Librarian(root))
            scores.extend(_loaded[1].scores(question, head))
        except Exception:
            _loaded = None
            _failed = (root, time.monotonic() + RETRY)
        finally:
            _busy.release()
            finished.set()

    try:
        Thread(target=work, daemon=True).start()
    except RuntimeError:
        _busy.release()
        return turns
    if not finished.wait(WAIT) or len(scores) != len(head) or not all(map(math.isfinite, scores)):
        return turns
    order = sorted(range(len(head)), key=scores.__getitem__, reverse=True)
    return [head[i] for i in order] + turns[TOP:]
