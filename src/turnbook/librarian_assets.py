"""Explicit installation of the verified Turnbook round 3 librarian assets."""

from pathlib import Path
from urllib.request import urlopen
import argparse
import hashlib
import shutil
import tempfile

from turnbook.paths import turnbook_home

MODEL_ID = "librarian-round3"
RELEASE = "https://github.com/goyohan0611-png/turnbook/releases/download/librarian-round3"
MODEL = "model.int8.onnx"
TOKENIZER = "sentencepiece.bpe.model"
FILES = {
    MODEL: (118215937, "a282128fa064b4726cf2257c1b2ce8d0c97a375b958de4de6ddc6737c460d628"),
    TOKENIZER: (5069051, "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
}


def folder():
    return turnbook_home() / "models" / MODEL_ID


def verified(root):
    try:
        for name, (size, digest) in FILES.items():
            file = root / name
            if file.stat().st_size != size:
                return False
            with file.open("rb") as stream:
                hasher = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(block)
            if hasher.hexdigest() != digest:
                return False
        return True
    except OSError:
        return False


def install(source=None):
    """Fetch or copy the exact artifacts. Each replacement is atomic for active readers."""
    import fasteners

    root = folder()
    root.mkdir(parents=True, exist_ok=True)
    with fasteners.InterProcessLock(str(root.parent / f"{MODEL_ID}.lock")):
        if verified(root):
            return root
        with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=root.parent) as staging:
            staging = Path(staging)
            for name, (size, _) in FILES.items():
                target = staging / name
                if source is not None:
                    shutil.copyfile(source / name, target)
                    continue
                with urlopen(f"{RELEASE}/{name}", timeout=30) as response, target.open("wb") as out:
                    remaining = size + 1
                    while remaining and (block := response.read(min(remaining, 1024 * 1024))):
                        out.write(block)
                        remaining -= len(block)
            if not verified(staging):
                raise ValueError("librarian asset checksum mismatch")
            for name in FILES:
                (staging / name).replace(root / name)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="copy from a directory of matching assets")
    print(install(parser.parse_args().source))


if __name__ == "__main__":
    main()
