"""Compact SentencePiece BPE reconstructed from the pinned HF tokenizer.json.

No vocabulary pruning: IDs and merge-result priorities are retained. This is an
evaluation-input-validated path, not a claim of universal tokenizer equivalence.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from librarian_compact_tokenizer import Encoding


def reconstruct(source, target):
    from sentencepiece import sentencepiece_model_pb2 as pb
    data = json.loads(Path(source).read_text(encoding='utf-8'))
    model = data['model']
    assert model['type'] == 'BPE' and model['byte_fallback']
    assert data['normalizer'] == {'type': 'Replace', 'pattern': {'String': ' '}, 'content': '▁'}
    ranks = {}
    for i, (a, b) in enumerate(model['merges']):
        ranks.setdefault(a + b, i)
    proto = pb.ModelProto()
    proto.trainer_spec.model_type = pb.TrainerSpec.BPE
    proto.trainer_spec.vocab_size = len(model['vocab']) + 1
    proto.trainer_spec.byte_fallback = True
    proto.trainer_spec.unk_id = 3
    proto.trainer_spec.bos_id = 2
    proto.trainer_spec.eos_id = 1
    proto.trainer_spec.pad_id = 0
    proto.normalizer_spec.name = 'identity'
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.remove_extra_whitespaces = False
    proto.normalizer_spec.escape_whitespaces = True
    special = {t['content'] for t in data['added_tokens']}
    for token, token_id in sorted(model['vocab'].items(), key=lambda x: x[1]):
        assert len(proto.pieces) == token_id
        piece = proto.pieces.add(piece=token, score=-float(ranks.get(token, len(ranks) + token_id)))
        if token == '<unk>':
            piece.type = pb.ModelProto.SentencePiece.UNKNOWN
        elif re.fullmatch(r'<0x[0-9A-F]{2}>', token):
            piece.type = pb.ModelProto.SentencePiece.BYTE
        elif token in special:
            piece.type = pb.ModelProto.SentencePiece.CONTROL
        else:
            piece.type = pb.ModelProto.SentencePiece.NORMAL
    # Gemma's HF vocabulary stores byte 0x09 as a normal literal tab (ID 226).
    # SentencePiece requires all 256 byte fallback spellings; this unreachable
    # duplicate fallback is mapped back to the existing tab ID by pieces().
    assert '<0x09>' not in model['vocab'] and model['vocab']['\t'] == 226
    proto.pieces.add(piece='<0x09>', score=-1e7, type=pb.ModelProto.SentencePiece.BYTE)
    Path(target).write_bytes(proto.SerializeToString())
    Path(target).with_suffix('.special.json').write_text(json.dumps(data['added_tokens']), encoding='utf-8')


class CompactHindsightTokenizer:
    def __init__(self, model_file):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        self.maximum = 128
        self.added = json.loads(Path(model_file).with_suffix('.special.json').read_text(encoding='utf-8'))
        self.special = {t['content']: t for t in self.added}
        self.pattern = re.compile('(' + '|'.join(re.escape(t) for t in sorted(self.special, key=len, reverse=True)) + ')')

    def enable_truncation(self, maximum):
        self.maximum = maximum

    def pieces(self, text):
        parts = self.pattern.split(text)
        result = []
        for i, part in enumerate(parts):
            if part in self.special:
                result.append(self.special[part]['id'])
            else:
                if i + 1 < len(parts) and self.special.get(parts[i + 1], {}).get('lstrip'):
                    part = part.rstrip()
                if i and self.special.get(parts[i - 1], {}).get('rstrip'):
                    part = part.lstrip()
                result.extend(226 if i == 256000 else i for i in self.sp.encode(part))
        return result

    def encode(self, first, second=None):
        a = self.pieces(first)
        if second is None:
            ids = [2] + a[:self.maximum - 2] + [1]
        else:
            b = self.pieces(second)
            trim_a_on_tie = len(a) <= len(b)
            while len(a) + len(b) > self.maximum - 3:
                # tokenizers first sorts by ORIGINAL length, then balances; the
                # originally longer sequence gets an odd leftover token (B on ties).
                (a if len(a) > len(b) or (len(a) == len(b) and trim_a_on_tie) else b).pop()
            ids = [2] + a + [1] + b + [1]
        return Encoding(ids, [1] * len(ids), [0] * len(ids))

    def encode_batch(self, pairs):
        rows = [self.encode(*pair) for pair in pairs]
        width = max(map(lambda e: len(e.ids), rows))
        return [Encoding(e.ids + [0] * (width - len(e.ids)), e.attention_mask + [0] * (width - len(e.ids)),
                         [0] * width) for e in rows]
