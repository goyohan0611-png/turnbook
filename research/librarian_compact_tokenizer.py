"""Evaluate the original XLM-R SentencePiece tokenizer without its large HF vocabulary map.

ID alignment and pair formatting follow Apache-2.0 Transformers XLMRobertaTokenizer:
https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/xlm_roberta/tokenization_xlm_roberta.py
No vocabulary, model parameter, normalization model or learned score is changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
import argparse
import re
import subprocess
import sys
import urllib.request

import librarian_base_compare as base


@dataclass
class Encoding:
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class CompactTokenizer:
    def __init__(self, model_file):
        import sentencepiece

        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(model_file))
        self.maximum = 512
        self.special = {
            "<s>": 0,
            "<pad>": 1,
            "</s>": 2,
            "<unk>": 3,
            "<mask>": self.sp.vocab_size() + 1,
        }
        self.pattern = re.compile("(" + "|".join(re.escape(s) for s in self.special) + ")")

    def enable_truncation(self, maximum):
        self.maximum = maximum

    def enable_padding(self, **kwargs):
        pass  # encode_batch below pads to the longest actual sequence, using XLM-R pad ID 1.

    def id_to_token(self, token_id):
        return next((s for s, value in self.special.items() if value == token_id), None)

    def pieces(self, text):
        pieces = self.pattern.split(text)
        result = []
        for i, piece in enumerate(pieces):
            if piece in self.special:
                result.append(self.special[piece])
            else:
                if i + 1 < len(pieces) and pieces[i + 1] == "<mask>":
                    piece = piece.rstrip()
                result.extend(3 if value == 0 else value + 1 for value in self.sp.encode(piece))
        return result

    def encode(self, query, text=None):
        first = self.pieces(query)
        if text is None:
            ids = [0] + first[: self.maximum - 2] + [2]
        else:
            second = self.pieces(text)
            budget = self.maximum - 4
            while len(first) + len(second) > budget:
                (first if len(first) > len(second) else second).pop()
            ids = [0] + first + [2, 2] + second + [2]
        return Encoding(ids, [1] * len(ids), [0] * len(ids))

    def encode_batch(self, pairs):
        rows = [self.encode(*pair) for pair in pairs]
        width = max(len(row.ids) for row in rows)
        return [
            Encoding(
                row.ids + [1] * (width - len(row.ids)),
                row.attention_mask + [0] * (width - len(row.ids)),
                row.type_ids + [0] * (width - len(row.ids)),
            )
            for row in rows
        ]


def prepare():
    base.limits()
    metadata = base.read(base.OUT / "downloads.json")["minilm"]
    target = base.ROOT / metadata["folder"] / "sentencepiece.bpe.model"
    url = (
        "https://huggingface.co/"
        + metadata["spec"]["repo"]
        + "/resolve/"
        + metadata["revision"]
        + "/sentencepiece.bpe.model"
    )
    transferred = 0
    if not target.exists():
        temporary = target.with_suffix(".tmp")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(target)
        transferred = target.stat().st_size
    base.write(
        base.OUT / "compact-tokenizer-download.json",
        {
            "checked_at": base.now(),
            "url": url,
            "revision": metadata["revision"],
            "file_bytes": target.stat().st_size,
            "sha256": base.digest(target),
            "transferred_this_invocation_bytes": transferred,
            "already_present": not bool(transferred),
            "model_card_license": "Apache-2.0",
            "model_card": "https://huggingface.co/" + metadata["spec"]["repo"],
            "library_license": "https://github.com/google/sentencepiece/blob/master/LICENSE",
        },
    )


def validate():
    from tokenizers import Tokenizer

    base.limits()
    metadata = base.read(base.OUT / "downloads.json")["minilm"]
    folder = base.ROOT / metadata["folder"]
    compact = CompactTokenizer(folder / "sentencepiece.bpe.model")
    hf = Tokenizer.from_file(str(folder / "tokenizer.json"))
    dataset = base.read(base.OUT / "dataset.json")
    pairs = [(row["query"], c["text"]) for row in dataset["recall"] for c in row["candidates"]]
    pairs += [(row["query"], row["text"]) for row in dataset["save"]]
    pairs += [
        (f[task], text)
        for f in dataset["speed"].values()
        for task in ("recall", "save")
        for text in f["candidates"]
    ]
    pairs += [
        (text, text[::-1])
        for text in (
            "",
            " ",
            "abc\tdef\n한국어  test",
            "literal <s> text </s> <pad> <unk> <mask>!",
            "ＡＢＣ café e\u0301 👩‍💻",
            "same length " * 100,
        )
    ]
    errors = []
    checked = 0
    for maximum in (128, 256, 512):
        hf.enable_truncation(maximum)
        compact.enable_truncation(maximum)
        for query, text in pairs:
            expected = hf.encode(query, text)
            actual = compact.encode(query, text)
            checked += 1
            if actual.ids != expected.ids:
                if len(errors) < 10:
                    errors.append(
                        {
                            "maximum": maximum,
                            "query": query[:80],
                            "text": text[:80],
                            "actual": actual.ids[:30],
                            "expected": expected.ids[:30],
                        }
                    )
    result = {
        "checked_at": base.now(),
        "status": "pass" if not errors else "fail",
        "checked_pair_caps": checked,
        "first_mismatches": errors,
        "dataset_sha256": base.digest(base.OUT / "dataset.json"),
        "model_file_sha256": base.digest(folder / "sentencepiece.bpe.model"),
        "model_file_bytes": (folder / "sentencepiece.bpe.model").stat().st_size,
        "model_revision": metadata["revision"],
        "model_file_source_url": (
            "https://huggingface.co/"
            + metadata["spec"]["repo"]
            + "/resolve/"
            + metadata["revision"]
            + "/sentencepiece.bpe.model"
        ),
        "sentencepiece_version": version("sentencepiece"),
        "source": "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "license": "Apache-2.0",
        "library_license": "https://github.com/google/sentencepiece/blob/master/LICENSE",
    }
    base.write(base.OUT / "compact-tokenizer-parity.json", result)
    print({"status": result["status"], "checked": checked, "mismatches": len(errors)})


def benchmark(args):
    import psutil

    base.limits()
    if args.wait_pid:
        try:
            psutil.Process(args.wait_pid).wait()
        except psutil.NoSuchProcess:
            pass
    parity = base.read(base.OUT / "compact-tokenizer-parity.json")
    if parity["status"] != "pass":
        raise RuntimeError("TOKENIZER_PARITY_REQUIRED")
    # Heavy candidates were stopped by the coordinator; never queue them here.
    followup = base.HERE / "librarian_base_finish.py"
    subprocess.run([sys.executable, str(followup), "sweep"], cwd=base.ROOT, check=True)
    for key in ("minilm", "round2"):
        subprocess.run(
            [sys.executable, str(followup), "focused", "--model", key], cwd=base.ROOT, check=True
        )
    subprocess.run([sys.executable, str(followup), "finalize"], cwd=base.ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "validate", "benchmark"), nargs="?", default="validate"
    )
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "validate":
        validate()
    else:
        benchmark(args)
