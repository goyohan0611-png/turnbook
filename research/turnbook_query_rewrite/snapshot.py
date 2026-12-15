"""Snapshot utilities exercised with temporary fixture files."""

from pathlib import Path
import json
import re
import sqlite3

from turnbook.local_embedder import GEMMA as MODEL


def read_only(path: Path):
    db = sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.row_factory = sqlite3.Row
    return db


def copy_vectors(source: Path, dest: Path, index: bytes) -> int:
    meta = json.loads(index)
    if meta["model"] != MODEL or meta["dim"] != 768 or not meta["keys"]:
        raise ValueError("The source index is not a populated 768-dimensional Gemma Q4 index")
    blob = meta["blob"]
    if not re.fullmatch(r"vectors(?:-\d+-\d+)?\.f32", blob):
        raise ValueError("Unexpected vector blob name")
    size = (max(meta["keys"].values()) + 1) * meta["dim"] * 4
    dest.mkdir()
    # A writer can append after publishing this index. Only copy its immutable committed prefix.
    with (source / blob).open("rb") as src, (dest / blob).open("wb") as out:
        remaining = size
        while remaining:
            block = src.read(min(remaining, 4 * 1024 * 1024))
            if not block:
                raise OSError("Vector blob disappeared or is shorter than its published index")
            out.write(block)
            remaining -= len(block)
    (dest / "index.json").write_bytes(index)
    return len(meta["keys"])
