import _isolate  # noqa: F401
import json
from unittest import mock

import pytest

from turnbook import librarian, librarian_assets as assets


def test_pin_and_top_budget():
    assert librarian.TOP == 10 and librarian.TOKENS == 128
    assert assets.MANIFEST["release_url"].endswith("/turnbook/releases/download/librarian-round3")
    assert {e["name"] for e in assets.MANIFEST["files"]} == {
        "model.int8.onnx", "sentencepiece.bpe.model"
    }


def test_local_source_is_verified_before_publication(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.int8.onnx").write_bytes(b"wrong")
    monkeypatch.setenv("TURNBOOK_LIBRARIAN_SOURCE", str(source))
    with mock.patch.object(assets, "folder", return_value=tmp_path / "cache"):
        with pytest.raises((OSError, ValueError)):
            assets.prepare()
        assert not (tmp_path / "cache").exists()
        assert not list(tmp_path.glob("*.partial-*"))


def test_valid_local_source_and_corrupt_cache_repair(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / "source"
    source.mkdir()
    (source / "fixture").write_bytes(b"pinned bytes")
    spec = {"id": "fixture", "files": [{"name": "fixture", "size": 12,
            "sha256": hashlib.sha256(b"pinned bytes").hexdigest()}]}
    monkeypatch.setenv("TURNBOOK_LIBRARIAN_SOURCE", str(source))
    with (mock.patch.object(assets, "MANIFEST", spec),
          mock.patch.object(assets, "folder", return_value=tmp_path / "cache")):
        root = assets.prepare()
        assert assets.verified(root)
        (root / "fixture").write_bytes(b"corrupt")
        assert not assets.verified(root)
        assert assets.prepare() == root
        assert (root / "fixture").read_bytes() == b"pinned bytes"


def test_recall_reads_head_zero_and_keeps_tail():
    import numpy as np

    tok = mock.Mock()
    del tok.pieces
    encoded = mock.Mock(ids=[0, 2], attention_mask=[1, 1], type_ids=[0, 0])
    tok.encode_batch.return_value = [encoded]
    session = mock.Mock()
    session.run.return_value = [np.array([[3., 99., -1., -2., 0.]], dtype=np.float32)]
    assert librarian._score((session, tok, {"input_ids"}), "q", ["prepared"]) == [3.]
    turns = [{"turn_id": str(i)} for i in range(12)]
    with mock.patch.object(librarian, "scores", return_value=list(range(10))):
        got = librarian.reorder("q", turns)
    assert got == list(reversed(turns[:10])) + turns[10:]


def test_manifest_export_agrees():
    # The export metadata itself is pinned, including five-logit semantics.
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "research/runs/librarian-units-round3-20261109"
    data = json.loads((path / "export.json").read_text("utf-8"))
    assert data["model_sha256"] == assets.MANIFEST["files"][0]["sha256"]
