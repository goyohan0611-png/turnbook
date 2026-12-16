"""The Rust embedder (native/core, stage 2) against Python's: same texts, same model files, the
cosine between the two vectors of each text (1.0 = the same).

    python research/rust_embed_check.py
"""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
from turnbook.local_embedder import LocalEmbedder, chosen_model, model_paths  # noqa: E402

TEXTS = ["우리 강아지 콩이는 골든 리트리버야", "The launch moved to Friday after the review.",
         "Rust로 전부 바꿀까? 설치도 빨라지고", "short", "x" * 3000]
EXE = ROOT / "native" / "core" / "target" / "release" / "examples" / ("embed_check" + (".exe" if os.name == "nt" else ""))


def main():
    model = chosen_model()
    tokenizer, onnx = model_paths(model)
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi" /
                                               "onnxruntime.dll")}
    python = LocalEmbedder(Path(os.environ.get("TEMP", ".")) / "rust-check-cache.json", model)
    report = {}
    for kind in ("query", "passage"):
        done = subprocess.run([str(EXE), tokenizer, onnx, model, kind, *TEXTS],
                              capture_output=True, env=env, timeout=300)
        if done.returncode:
            print(done.stderr.decode("utf-8", "replace")[-2000:])
            sys.exit(1)
        rust = np.array(json.loads(done.stdout), dtype=np.float32)
        with LocalEmbedder._lock:
            python._load()
        ours = np.array(python._encode(TEXTS, query=(kind == "query")), dtype=np.float32)
        report[kind] = [round(float(a @ b), 6) for a, b in zip(rust, ours)]
    print(json.dumps(report, indent=1))
    worst = min(min(v) for v in report.values())
    print("worst cosine", worst, "OK" if worst > 0.9999 else "DIFFERENT")


if __name__ == "__main__":
    main()
