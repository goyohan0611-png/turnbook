"""Pinned local distribution and actual round-3 prepared-unit score/order parity."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import _isolate  # noqa: E402,F401
from turnbook import librarian, librarian_assets as assets  # noqa: E402

SOURCE = ROOT / "research/runs/librarian-units-round3-20261109"
EXE = ROOT / "native/core/target/release/turnbook-brain.exe"


def main():
    import numpy as np
    import shutil
    source = Path(os.environ["TURNBOOK_HOME"]) / "release-source"
    source.mkdir()
    for entry in assets.MANIFEST["files"]:
        name = entry["name"]
        origin = SOURCE / (name if name == "export.json" else "weights/onnx/" + name)
        os.link(origin, source / name)
    os.environ["TURNBOOK_LIBRARIAN_SOURCE"] = str(source)
    folder = assets.prepare()
    assert assets.verified(folder)
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    def native_paths(success=True):
        p = subprocess.run([str(EXE), "--librarian-path"], capture_output=True,
                           timeout=60, creationflags=flags)
        assert (p.returncode == 0) == success, p.stderr.decode("utf-8", "replace")
        return json.loads(p.stdout) if success else None
    assert Path(native_paths()["folder"]) == folder
    # A corrupted cached file cannot survive verification; local pinned bytes repair it.
    (folder / "export.json").write_bytes(b"corrupted")
    assert not assets.verified(folder)
    native_paths()
    assert assets.verified(folder)
    shutil.rmtree(folder)
    (source / "export.json").unlink()
    (source / "export.json").write_bytes(b"invalid release")
    native_paths(False)
    try:
        assets.prepare()
    except (OSError, ValueError):
        pass
    else:
        raise AssertionError("Python accepted bad release")
    assert not folder.exists()
    assert not list(folder.parent.glob("*.partial-*"))
    shutil.copyfile(SOURCE / "export.json", source / "export.json")
    assets.prepare()
    loaded = librarian._session()
    assert loaded is not None
    cases = [json.loads(s) for s in (SOURCE / "recall.jsonl").read_text("utf-8").splitlines()
             if json.loads(s)["split"] == "dev"][:3]
    exe = ROOT / "native/core/target/release/examples/librarian_check.exe"
    for row in cases:
        pairs = row["candidates"][:10]
        question = pairs[0]["first"]
        texts = [c["second"] for c in pairs]
        expected = librarian._score(loaded, question, texts)
        # Only one model resident per process group: release reference before native load.
        librarian._loaded.clear()
        del loaded
        import gc
        gc.collect()
        p = subprocess.run([str(exe), str(folder)], input=json.dumps({"question":question,
            "turns":[{"librarian_text":t} for t in texts]}).encode(), capture_output=True,
            timeout=120, creationflags=flags)
        assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
        actual = json.loads(p.stdout)
        assert actual["texts"] == texts
        assert max(abs(a-b) for a,b in zip(expected, actual["scores"], strict=True)) < .0001
        assert np.asarray(expected,dtype='<f4').tobytes() == np.asarray(
            actual['scores'],dtype='<f4').tobytes(), 'recall float32 bytes differ'
        assert sorted(range(len(texts)),key=lambda i:-expected[i]) == sorted(
            range(len(texts)),key=lambda i:-actual["scores"][i])
        loaded = librarian._session()
    librarian._loaded.clear()
    print("PASS: pinned download/cache/corruption/failure; round3 prepared TOP10 x128 scores/order equal")


if __name__ == "__main__":
    main()
