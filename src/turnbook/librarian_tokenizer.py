"""Original XLM-R SentencePiece path, shared with the validated research format."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

MAX_PAIR_TOKENS = 128


def clip(text, tokenizer, budget):
    """Clip a character prefix to the actual tokenizer budget without decoding it."""
    if len(tokenizer.pieces(text)) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer.pieces(text[:mid])) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]

@dataclass
class Encoding:
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class CompactTokenizer:
    def __init__(self, model_file: Path):
        import sentencepiece

        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(model_file))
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

    def encode(self, query, text):
        a = self.pieces(query)
        b = self.pieces(text)
        while len(a) + len(b) > MAX_PAIR_TOKENS - 4:
            (a if len(a) > len(b) else b).pop()
        ids = [0] + a + [2, 2] + b + [2]
        return Encoding(ids, [1] * len(ids), [0] * len(ids))
