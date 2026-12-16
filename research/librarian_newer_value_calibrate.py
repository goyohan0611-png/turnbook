"""Select newer_value confidence on synthetic dev only, report frozen held-out splits."""
from pathlib import Path
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import _isolate  # noqa: E402,F401

SOURCE = ROOT / "research/runs/librarian-units-round3-20261109"
OUT = ROOT / "research/librarian_newer_value_metrics.json"


def confidence(logits):
    maximum = max(logits)
    values = [math.exp(float(v) - maximum) for v in logits]
    return values[0] / sum(values)


def metrics(rows, threshold):
    positive = [r for r in rows if r["label"] == "newer_value"]
    selected = [r for r in rows if r["best"] == 0 and r["confidence"] > threshold]
    tp = sum(r["label"] == "newer_value" for r in selected)
    return dict(n=len(rows), positives=len(positive), selected=len(selected), tp=tp,
                fp=len(selected)-tp, precision=tp/len(selected) if selected else None,
                recall=tp/len(positive) if positive else None)


def main():
    import numpy as np
    import onnxruntime as ort
    from turnbook.librarian_tokenizer import CompactTokenizer

    model = SOURCE / "weights/onnx/model.int8.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    wanted = {x.name for x in session.get_inputs()}
    tok = CompactTokenizer(model.with_name("sentencepiece.bpe.model"))
    tok.enable_truncation(128)
    evaluated = []
    for line in (SOURCE / "save.jsonl").read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["split"] not in ("dev", "unseen", "old_heldout", "probe"):
            continue
        e = tok.encode(row["first"], row["second"])
        feed = {k: np.asarray([v], dtype=np.int64) for k,v in (
            ("input_ids",e.ids),("attention_mask",e.attention_mask),("token_type_ids",e.type_ids))
            if k in wanted}
        logits = session.run(None,feed)[0].reshape(-1)[1:].tolist()
        assert len(logits) == 4 and all(math.isfinite(v) for v in logits)
        evaluated.append(dict(id=row.get("pair_id",row["id"]),split=row["split"],
                              label=row["label"],logits=logits,
                              best=max(range(4),key=lambda i:logits[i]),
                              confidence=confidence(logits)))
        if len(evaluated)%100 == 0:
            print("scored",len(evaluated),flush=True)
    dev = [r for r in evaluated if r["split"] == "dev"]
    values = sorted({r["confidence"] for r in dev if r["best"] == 0})
    cuts = [0.5] + [(a+b)/2 for a,b in zip(values,values[1:]) if (a+b)/2 >= .5]
    eligible = [(metrics(dev,t),t) for t in cuts]
    eligible = [(m,t) for m,t in eligible if m["selected"] and m["precision"] >= .95]
    assert eligible, "NO_THRESHOLD_MEETS_REQUIRED_DEV_PRECISION"
    best,threshold = max(eligible,key=lambda item:(item[0]["tp"],-item[0]["fp"],-item[1]))
    report = dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        save_data_sha256=hashlib.sha256((SOURCE/"save.jsonl").read_bytes()).hexdigest(),
        selection="synthetic dev only; maximize TP at precision >= .95; then fewer FP, lower cutoff",
        confidence="softmax of four save logits, argmax newer_value, probability > threshold",
        threshold=threshold,splits={s:metrics([r for r in evaluated if r["split"]==s],threshold)
                                  for s in ("dev","unseen","old_heldout","probe")},
        evaluated=evaluated)
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="evaluated"},indent=2),flush=True)


if __name__ == "__main__":
    main()
