"""Immutable round-3 release assets; validate every file before publishing a directory."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request

MANIFEST = json.loads(Path(__file__).with_name("librarian_manifest.json").read_text("utf-8"))
MODEL = "model.int8.onnx"
TOKENIZER = "sentencepiece.bpe.model"


def folder():
    from turnbook.paths import turnbook_home

    return turnbook_home() / "models" / MANIFEST["id"]


def verified(root):
    try:
        for entry in MANIFEST["files"]:
            path = Path(root) / entry["name"]
            if path.stat().st_size != entry["size"]:
                return False
            with path.open("rb") as stream:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
            if digest != entry["sha256"]:
                return False
        return True
    except OSError:
        return False


def prepare():
    """Local source setting is a directory containing the same pinned release bytes."""
    root = folder()
    root.parent.mkdir(parents=True, exist_ok=True)
    import fasteners

    with fasteners.InterProcessLock(str(root.parent / (MANIFEST["id"] + ".lock"))):
        if verified(root):
            return root
        staging = Path(tempfile.mkdtemp(prefix=MANIFEST["id"] + ".partial-", dir=root.parent))
        try:
            source = os.environ.get("TURNBOOK_LIBRARIAN_SOURCE")
            for entry in MANIFEST["files"]:
                target = staging / entry["name"]
                if source:
                    shutil.copyfile(Path(source) / entry["name"], target)
                else:
                    url = MANIFEST["release_url"] + "/" + entry["name"]
                    with (urllib.request.urlopen(url, timeout=30) as stream,
                          target.open("wb") as out):
                        shutil.copyfileobj(stream, out)
            if not verified(staging):
                raise ValueError("LIBRARIAN_CHECKSUM_MISMATCH")
            # Readers only use a complete verified directory. An invalid old cache is discarded.
            if root.exists():
                shutil.rmtree(root)
            staging.rename(root)
            return root
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def install(source=None):
    """Keep the public Python installer API while sharing the native release manifest."""
    previous = os.environ.get("TURNBOOK_LIBRARIAN_SOURCE")
    try:
        if source is not None:
            os.environ["TURNBOOK_LIBRARIAN_SOURCE"] = str(source)
        return prepare()
    finally:
        if previous is None:
            os.environ.pop("TURNBOOK_LIBRARIAN_SOURCE", None)
        else:
            os.environ["TURNBOOK_LIBRARIAN_SOURCE"] = previous


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    print(install(parser.parse_args().source))


if __name__ == "__main__":
    main()
