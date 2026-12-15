"""Measure the effect of scoring pooled E5 vectors with and without L2 normalization."""

from pathlib import Path
import argparse
import json

import numpy as np

from experiment import E5Encoder, evaluate
from prepare import read
from sources import E5, LOCAL, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=LOCAL)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run = args.data_dir / "normalization"
    run.mkdir(parents=True, exist_ok=True)
    path = args.data_dir / "eval.json"
    corpus = read(path)
    encoder = E5Encoder(args.threads, 192)
    cache = {}

    class Scorer:
        def __init__(self, normalized):
            self.normalized = normalized

        def encode(self, texts, query=False):
            key = (query, tuple(texts))
            if key not in cache:
                cache[key] = encoder.encode(texts, query, normalize=False)
            vectors = cache[key]
            if self.normalized:
                return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
            return vectors

    summary = {}
    for name, normalized in (("raw-dot", False), ("cosine", True)):
        result = evaluate(Scorer(normalized), corpus, run, name,
                          {"revision": E5, "eval_sha256": sha256(path)})
        summary[name] = {mode: groups["all"] for mode, groups in result["modes"].items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
