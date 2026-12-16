"""Original XLM-R SentencePiece path, shared with the validated research format."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import threading
import weakref

_processors = weakref.WeakValueDictionary()
_lock = threading.Lock()


@dataclass
class Encoding:
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class CompactTokenizer:
    def __init__(self, model_file):
        import sentencepiece

        key = str(Path(model_file).resolve())
        with _lock:
            self.sp = _processors.get(key)
            if self.sp is None:
                self.sp = sentencepiece.SentencePieceProcessor(model_file=str(model_file))
                _processors[key] = self.sp
        self.maximum = 128
        self.special = {
            "<s>": 0,
            "<pad>": 1,
            "</s>": 2,
            "<unk>": 3,
            "<mask>": self.sp.vocab_size() + 1,
        }
        self.pattern = re.compile("(" + "|".join(re.escape(s) for s in self.special) + ")")

    def pieces(self, text):
        parts = self.pattern.split(text)
        result = []
        for i, part in enumerate(parts):
            if part in self.special:
                result.append(self.special[part])
            else:
                if i + 1 < len(parts) and parts[i + 1] == "<mask>":
                    part = part.rstrip()
                result.extend(3 if v == 0 else v + 1 for v in self.sp.encode(part))
        return result

    def enable_truncation(self, maximum):
        self.maximum = maximum

    def enable_padding(self, **kwargs):
        pass

    def encode(self, query, text=None):
        a = self.pieces(query)
        if text is None:
            ids = [0] + a[: self.maximum - 2] + [2]
        else:
            b = self.pieces(text)
            while len(a) + len(b) > self.maximum - 4:
                (a if len(a) > len(b) else b).pop()
            ids = [0] + a + [2, 2] + b + [2]
        return Encoding(ids, [1] * len(ids), [0] * len(ids))

    def encode_batch(self, pairs):
        rows = [self.encode(*pair) for pair in pairs]
        width = max((len(r.ids) for r in rows), default=0)
        return [
            Encoding(
                r.ids + [1] * (width - len(r.ids)),
                r.attention_mask + [0] * (width - len(r.ids)),
                r.type_ids + [0] * (width - len(r.ids)),
            )
            for r in rows
        ]
