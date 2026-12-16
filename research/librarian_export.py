"""The trained librarian as ONNX, for onnxruntime (what Turnbook already runs its embedder on: no
PyTorch at run time). Checks the exported scores against PyTorch's, then times 10 candidates
(the product's pool) and the process memory, fp32 and onnxruntime's dynamic int8.

    python research/librarian_export.py [--model runs/librarian-model/round2]
Output: <model>-onnx/{model.onnx, model.int8.onnx, tokenizer.json, export.json}
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PAIRS = [("where do I keep my old sneakers?", "[2023-05-27] user: I moved them to the shoe rack"),
         ("where do I keep my old sneakers?", "[2023-04-02] user: pizza tonight, I think"),
         ("운동화 어디 뒀더라", "[2023-05-27] user: 오래된 운동화는 신발장으로 옮겼어"),
         ("운동화 어디 뒀더라", "[2023-04-02] user: 오늘 저녁은 피자 먹자")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/librarian-model/round2")
    args = parser.parse_args()
    from sentence_transformers import CrossEncoder
    import numpy as np
    import onnxruntime as ort
    import psutil
    import torch
    source = HERE / args.model
    out = source.with_name(source.name + "-onnx")
    out.mkdir(parents=True, exist_ok=True)
    ce = CrossEncoder(str(source), max_length=256, device="cpu")
    net, tok = ce.model.eval(), ce.tokenizer
    enc = tok([q for q, _ in PAIRS], [t for _, t in PAIRS], padding=True, truncation=True,
              max_length=256, return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in enc]
    torch.onnx.export(net, tuple(enc[n] for n in names), str(out / "model.onnx"),
                      input_names=names, output_names=["logits"], opset_version=17,
                      dynamic_axes={**{n: {0: "batch", 1: "tokens"} for n in names},
                                    "logits": {0: "batch"}}, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(out / "model.onnx"), str(out / "model.int8.onnx"),
                     weight_type=QuantType.QInt8)
    shutil.copy(source / "tokenizer.json", out / "tokenizer.json")
    reference = ce.predict(PAIRS)
    report = {"inputs": names, "reference": [round(float(x), 4) for x in reference]}
    texts = [("where did we leave the release?", f"[2023-0{i % 9 + 1}-01] user: " + "word " * 120)
             for i in range(10)]
    big = tok([q for q, _ in texts], [t for _, t in texts], padding=True, truncation=True,
              max_length=256, return_tensors="np")
    for file in ("model.onnx", "model.int8.onnx"):
        before = psutil.Process().memory_info().rss
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        session = ort.InferenceSession(str(out / file), options,
                                       providers=["CPUExecutionProvider"])
        got = session.run(None, {n: enc[n].numpy() for n in names})[0].reshape(-1)
        session.run(None, {n: big[n] for n in names})                     # warm
        began = time.time()
        for _ in range(5):
            session.run(None, {n: big[n] for n in names})
        report[file] = {"scores": [round(float(x), 4) for x in got],
                        "max_diff": round(float(np.max(np.abs(got - reference))), 5),
                        "same_order": bool(list(np.argsort(-got)) == list(np.argsort(-reference))),
                        "seconds_10": round((time.time() - began) / 5, 3),
                        "memory_mb": round((psutil.Process().memory_info().rss - before) / 2**20),
                        "file_mb": round((out / file).stat().st_size / 2**20)}
        print(file, json.dumps(report[file]), flush=True)
        del session
    (out / "export.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
