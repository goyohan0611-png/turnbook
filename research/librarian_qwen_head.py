"""Remove unused Qwen vocabulary logits, preserving its quantization and yes/no score.

The dynamic activation quantizer still sees the FULL sequence, exactly as in the
upstream graph. Only its already-quantized final row and the unchanged yes/no
weight columns reach the final MatMulInteger. No training or re-quantization.
Conversion and numerical verification run in separate, sequential processes so
their temporary protobuf allocations do not pollute resident-model measurements.
"""

from __future__ import annotations

import argparse

from librarian_base_compare import OUT, digest, limits, read, write

SOURCE = OUT / "models/qwen/onnx/model_quantized.onnx"
TARGET = OUT / "models/qwen/onnx/model_binary_head.onnx"


def convert():
    from onnx import helper, numpy_helper
    import numpy as np
    import onnx

    vocabulary = read(OUT / "models/qwen/vocab.json")
    ids = [vocabulary["yes"], vocabulary["no"]]
    model = onnx.load(str(SOURCE))
    nodes = list(model.graph.node)
    head = next(n for n in nodes if n.name == "/lm_head/MatMul_quant")
    if head.op_type != "MatMulInteger":
        raise ValueError("Expected pinned quantized LM head")
    weights_name = head.input[1]
    initializers = {v.name: v for v in model.graph.initializer}
    weights = initializers[weights_name]
    old_shape = list(weights.dims)
    if old_shape != [1024, 151669]:
        raise ValueError("Unexpected vocabulary head shape: " + str(old_shape))
    if sum(weights_name in n.input for n in nodes) != 1:
        raise ValueError("Cannot modify a shared embedding initializer")
    narrowed = numpy_helper.to_array(weights)[:, ids].copy()
    weights.CopyFrom(numpy_helper.from_array(narrowed, weights_name))
    for name in (
        weights_name.removesuffix("_quantized") + "_scale",
        weights_name.removesuffix("_quantized") + "_zero_point",
    ):
        value = initializers.get(name)
        if value is None:
            raise ValueError("Missing quantization parameter: " + name)
        if list(value.dims) == [old_shape[1]]:
            value.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(value)[ids].copy(), name))
        elif list(value.dims) not in ([], [1]):
            raise ValueError("Unexpected head quantization shape: " + str(value.dims))
    last = "librarian_last_token_index"
    model.graph.initializer.append(numpy_helper.from_array(np.asarray([-1], dtype=np.int64), last))
    activation = head.input[0]
    head.input[0] = "librarian_final_quantized_hidden"
    gather = helper.make_node(
        "Gather", [activation, last], [head.input[0]], name="LibrarianLastQuantizedToken", axis=1
    )
    index = next(i for i, n in enumerate(nodes) if n is head)
    nodes.insert(index, gather)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    output = next(v for v in model.graph.output if v.name == "logits")
    output.type.tensor_type.shape.dim[1].ClearField("dim_param")
    output.type.tensor_type.shape.dim[1].dim_value = 1
    output.type.tensor_type.shape.dim[2].dim_value = 2
    onnx.save_model(model, str(TARGET))
    write(
        OUT / "qwen-binary-head-transform.json",
        {
            "source_sha256": digest(SOURCE),
            "derived_sha256": digest(TARGET),
            "source_bytes": SOURCE.stat().st_size,
            "derived_bytes": TARGET.stat().st_size,
            "yes_no_token_ids": ids,
            "old_head_shape": old_shape,
            "new_head_shape": [1024, 2],
            "changes": [
                "Select yes/no weight columns and their original quantization parameters",
                (
                    "Gather final sequence row AFTER the original full-sequence "
                    "dynamic activation quantizer"
                ),
            ],
            "training": False,
            "re_quantization": False,
            "license": "Apache-2.0 upstream; modified inference graph; preserve applicable notices",
        },
    )


def check(part):
    from librarian_base_compare import Engine
    import psutil

    pairs = [
        ("What is the capital of France?", "Paris is the capital of France."),
        ("이 프로젝트 담당자가 누구야?", "가람 프로젝트 담당자는 김하린에서 박서진으로 바뀌었어."),
    ]
    raw = part == "raw"
    engine = Engine(
        "qwen", maximum=512, batch=1, threads=2, low_memory=True, qwen_binary_head=not raw
    )
    values = engine.scores(pairs)
    write(
        OUT / ("qwen-head-check-" + part + ".json"),
        {
            "scores": values,
            "pairs": pairs,
            "peak_rss_bytes": psutil.Process().memory_info().peak_wset,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("convert", "raw", "binary"))
    args = parser.parse_args()
    limits()
    if args.stage == "convert":
        convert()
    else:
        check(args.stage)


if __name__ == "__main__":
    main()
