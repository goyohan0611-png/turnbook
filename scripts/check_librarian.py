"""Public release download, checksum and real Rust/Python inference parity on synthetic input."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="turnbook-release-model-") as temporary:
        os.environ["TURNBOOK_HOME"] = temporary
        os.environ["TURNBOOK_CONFIG"] = str(Path(temporary) / "config.json")
        if args.source:
            os.environ["TURNBOOK_LIBRARIAN_SOURCE"] = str(args.source.resolve())
        else:
            os.environ.pop("TURNBOOK_LIBRARIAN_SOURCE", None)
        from turnbook import librarian, librarian_assets

        folder = librarian_assets.prepare()
        assert librarian_assets.verified(folder)
        loaded = librarian._session()
        assert loaded is not None
        texts = ["Date: 2026-01-01\nUser: Release is Friday.\nAssistant: Confirmed.",
                 "Date: 2026-01-02\nUser: 출시일을 월요일로 바꿨어.\nAssistant: 확인했어."]
        question = "When is the release?"
        scores = librarian._score(loaded, question, texts)
        assert len(scores) == 2 and all(__import__("math").isfinite(s) for s in scores)
        difference = None
        if args.native:
            import onnxruntime

            runtime = Path(onnxruntime.__file__).parent / "capi"
            patterns = ("onnxruntime.dll", "libonnxruntime.so*", "libonnxruntime*.dylib")
            libraries = [p for pattern in patterns for p in runtime.glob(pattern)]
            assert libraries, "Install an onnxruntime wheel containing the shared runtime"
            env = dict(os.environ, ORT_DYLIB_PATH=str(libraries[0]))
            exe = ROOT / "native/core/target/release/examples" / (
                "librarian_check.exe" if os.name == "nt" else "librarian_check")
            case = {"question": question, "turns": [{"librarian_text": t} for t in texts]}
            result = subprocess.run([str(exe), str(folder)], input=json.dumps(case).encode(),
                                    capture_output=True, timeout=120, env=env, check=True)
            native = json.loads(result.stdout)
            assert native["texts"] == texts
            difference = max(abs(a-b) for a, b in zip(scores, native["scores"], strict=True))
            assert difference < 0.0001, (scores, native)
        os.environ["TURNBOOK_LIBRARIAN"] = "0"
        assert not librarian.enabled() and librarian.scores(question, texts) is None
        os.environ.pop("TURNBOOK_LIBRARIAN", None)
        librarian._loaded.clear()
        with __import__("unittest.mock").mock.patch.object(librarian_assets, "folder",
                                                           return_value=folder / "missing"):
            assert librarian._session() is None
        print(json.dumps({"model": librarian_assets.MANIFEST, "python_scores": scores,
                          "native_max_difference": difference, "off_and_missing_fallback": True}))


if __name__ == "__main__":
    main()
