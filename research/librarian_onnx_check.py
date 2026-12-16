"""Does the exported librarian rank as the PyTorch one did? LongMemEval's shipped candidates (the
first 10 of the 91.8% run's packets, research/librarian_pool_probe.py): answer first / in 3 / in 5
with model.onnx and model.int8.onnx, and seconds per question.

    python research/librarian_onnx_check.py [--folder runs/librarian-model/round2-onnx]
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="runs/librarian-model/round2-onnx")
    args = parser.parse_args()
    from librarian_pool_probe import first, longmemeval_lists
    from tokenizers import Tokenizer
    import numpy as np
    import onnxruntime as ort
    folder = HERE / args.folder
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(256)
    tok.enable_padding()
    items = longmemeval_lists()
    report = {}
    for file in ("model.onnx", "model.int8.onnx"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        session = ort.InferenceSession(str(folder / file), options,
                                       providers=["CPUExecutionProvider"])
        wanted = [i.name for i in session.get_inputs()]
        orders, seconds = [], []
        for item in items:
            pool = item["shipped"][:10]
            began = time.time()
            enc = tok.encode_batch([(item["question"], t) for t, _ in pool])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            scores = session.run(None, {k: v for k, v in feed.items() if k in wanted})[0]
            seconds.append(time.time() - began)
            scores = scores.reshape(-1)
            orders.append([pool[j] for j in np.argsort(-scores)])
        seconds.sort()
        report[file] = {**{f"at{k}": first(orders, k) for k in (1, 3, 5)},
                        "seconds_median": round(seconds[len(seconds) // 2], 2)}
        print(file, json.dumps(report[file]), flush=True)
    (folder / "check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
