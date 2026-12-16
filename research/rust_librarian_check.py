"""The Rust librarian (native/core, stage 2) against Python's: the same candidate texts and the
same scores (round2 int8 model from research/runs/librarian-model/round2-onnx).

    python research/rust_librarian_check.py
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
MODEL = ROOT / "research" / "runs" / "librarian-model" / "round2-onnx"
os.environ["TURNBOOK_HOME"] = tempfile.mkdtemp(prefix="librarian-check-")
import onnxruntime  # noqa: E402
from turnbook import librarian  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / "examples" / ("librarian_check" + (".exe" if os.name == "nt" else ""))
TURNS = [{"content": "우리 강아지 콩이는 골든 리트리버야", "happened_at": "2026-10-01T10:00:00", "role": "user"},
         {"content": "The launch moved to Friday after the design review.", "happened_at": "2026-10-02T09:00:00",
          "role": "assistant"},
         {"content": "", "full": "콩이 사료는 로얄캐닌으로 바꿨어", "happened_at": "2026-10-03T11:00:00"},
         {"content": "x" * 2000, "happened_at": "2026-10-04T11:00:00", "role": "user"},
         {"content": "My sister's birthday dinner is at the Italian place.", "happened_at": "2026-10-05",
          "role": "user"}]
QUESTIONS = ["콩이 품종이 뭐야?", "When is the launch?", "what food does the dog eat now?"]


def main():
    folder = librarian.folder()
    folder.mkdir(parents=True)
    for name in ("model.int8.onnx", "tokenizer.json"):
        (folder / name).write_bytes((MODEL / name).read_bytes())
    loaded = librarian._session()
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll")}
    worst, same_texts, same_order = 0.0, True, True
    for q in QUESTIONS:
        texts = [librarian.text_of(t) for t in TURNS]
        python = librarian._score(loaded, q, texts)
        done = subprocess.run([str(EXE), str(folder)], input=json.dumps(
            {"question": q, "turns": TURNS}).encode(), capture_output=True, env=env, timeout=300)
        if done.returncode:
            print(done.stderr.decode("utf-8", "replace")[-1500:])
            sys.exit(1)
        rust = json.loads(done.stdout)
        same_texts &= rust["texts"] == texts
        worst = max(worst, max(abs(a - b) for a, b in zip(python, rust["scores"])))
        rank = lambda s: sorted(range(len(s)), key=lambda i: -s[i])
        same_order &= rank(python) == rank(rust["scores"])
        print(f"{q!r:36} python {[round(x, 3) for x in python]}\n{'':36} rust   "
              f"{[round(x, 3) for x in rust['scores']]}")
    print(f"texts {'same' if same_texts else 'DIFF'}, order {'same' if same_order else 'DIFF'}, "
          f"largest score gap {worst:.6f}")


if __name__ == "__main__":
    main()
