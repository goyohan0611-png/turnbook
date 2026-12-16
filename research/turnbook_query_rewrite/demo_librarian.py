"""Run Turnbook MCP search on a temporary SQLite store with both real CPU models."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import asyncio
import json
import os
import shutil
import time

GEMMA_REPO = "onnx-community/embeddinggemma-300m-ONNX"
GEMMA_REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66"
GEMMA_FILES = ("tokenizer.json", "onnx/model_q4.onnx", "onnx/model_q4.onnx_data")
TURN_TEXTS = {
    "index": "Orchid bridge inspection. When did the Orchid bridge reopen? Interview notes index.",
    "proof": "The Orchid bridge reopened to traffic on Tuesday after the repairs were completed.",
    "decoy": "The Orchid bridge visitor guide describes its decorative lamps and nearby cafes.",
    "ko": "오키드 교량은 보수 공사를 마치고 화요일에 통행을 재개했다.",
}
QUESTION = "When did the Orchid bridge reopen?"


async def compare(db):
    from mcp import Client

    from turnbook import librarian, librarian_assets, librarian_units, local_embedder
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.mcp_server import build_server

    with ConversationMemoryStore(db) as store:
        for index, (identifier, text) in enumerate(TURN_TEXTS.items()):
            store.record({
                "turn_id": identifier, "role": "user", "client": "fixture", "scope": "global",
                "content_redacted": text, "raw_sha256": identifier, "client_session_id": identifier,
                "source_path": "fixtures/orchid.txt", "source_ordinal": index,
                "happened_at": "2026-01-01T00:00:00", "known_at": "2026-01-01T00:00:00",
            })
        words = store.search(QUESTION)["turns"]
        loaded = librarian._session()
        assert loaded is not None, "The checksum-verified release model must load"
        embedder = local_embedder.LocalEmbedder(db.with_suffix(".vectors.json"))
        while librarian_units.backfill(store.db, loaded[1], "public-demo", embedder.embed,
                                       local_embedder.LOCAL_MODEL, paced=False):
            pass
    async with Client(build_server(db)) as client:
        args = {"query": QUESTION, "scopes": ["global"], "policy": "always"}
        start = time.perf_counter()
        with patch.dict(os.environ, {"TURNBOOK_LIBRARIAN": "0"}):
            baseline = (await client.call_tool("brain_context", args)).structured_content
        assert baseline["status"] == "KNOWN" and "ko" in baseline["ids"], baseline
        assert "ko" not in {row["turn_id"] for row in words}, words
        with (patch.object(librarian, "IN_SERVICE", True),
              patch.object(librarian, "_score", wraps=librarian._score) as scores):
            deadline = time.monotonic() + 20
            while True:
                reranked = (await client.call_tool("brain_context", args)).structured_content
                if reranked["ids"] != baseline["ids"] or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.15)
            assert scores.call_count >= 1, "MCP did not invoke the deployed model"
            assert len(scores.call_args.args[2]) == len(TURN_TEXTS)
        with (patch.object(librarian, "IN_SERVICE", True),
              patch.object(librarian, "_loaded", {"failed_at": time.monotonic()}),
              patch.object(librarian_assets, "folder", return_value=db.parent / "missing")):
            absent = (await client.call_tool("brain_context", args)).structured_content
        assert baseline["ids"] == absent["ids"], (baseline["ids"], absent["ids"])
        assert baseline["ids"].index("decoy") < baseline["ids"].index("ko"), baseline["ids"]
        assert reranked["ids"].index("ko") < reranked["ids"].index("decoy"), reranked["ids"]
        assert TURN_TEXTS["proof"] in reranked["context"] and "fixtures/orchid.txt" in reranked["context"]
        print(json.dumps({"keyword": [row["turn_id"] for row in words],
                          "hybrid": baseline["ids"], "librarian": reranked["ids"],
                          "asset_missing": absent["ids"], "source_preserved": True,
                          "seconds": round(time.perf_counter() - start, 2)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-snapshot", type=Path, help="use an existing public model snapshot")
    parser.add_argument("--librarian-source", type=Path, help="use existing checksum-matched assets")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="turnbook-demo-") as tmp:
        root = Path(tmp)
        for name in ("TURNBOOK_FOLDER", "TURNBOOK_DB", "TURNBOOK_UNDERSTAND"):
            os.environ.pop(name, None)
        os.environ.update(TURNBOOK_HOME=tmp, TURNBOOK_MODEL="gemma", TURNBOOK_LIBRARIAN="1",
                          TURNBOOK_CONFIG=str(root / "config.json"), HF_HOME=str(root / "hf"),
                          HF_HUB_DISABLE_TELEMETRY="1")
        from huggingface_hub import snapshot_download

        from turnbook import librarian, librarian_assets, local_embedder

        librarian_assets.install(args.librarian_source)
        snapshot = args.gemma_snapshot or Path(snapshot_download(
            GEMMA_REPO, revision=GEMMA_REVISION, allow_patterns=GEMMA_FILES, token=False,
        ))
        staged = root / "gemma"
        staged.mkdir()
        for item in GEMMA_FILES:
            shutil.copyfile(snapshot / item, staged / Path(item).name)
        paths = (str(staged / "tokenizer.json"), str(staged / "model_q4.onnx"))
        with patch.object(local_embedder, "model_paths", return_value=paths):
            # Warm the exact production embedder so model download does not enter query timing.
            local_embedder.LocalEmbedder(root / "gemma-cache.json")._load()
            try:
                asyncio.run(compare(root / "fixture.sqlite"))
            finally:
                librarian._loaded.clear()
                local_embedder.LocalEmbedder._model = None


if __name__ == "__main__":
    main()
