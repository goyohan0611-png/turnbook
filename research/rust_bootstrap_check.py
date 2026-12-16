"""Compare native schema upgrades and model selection with Python, in empty homes."""

from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys

from rust_startup_check import ROOT, isolate


def main():
    root = isolate("rust-bootstrap-")
    sys.path.insert(0, str(ROOT / "src"))
    from turnbook.associative_memory import AssociativeMemoryIndex
    from turnbook.coding_memory import CodingMemoryStore
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.local_brain import LocalBrainStore
    from turnbook.local_embedder import chosen_model, migrating
    from turnbook.work_state import WorkState

    exe = (
        ROOT
        / "native/core/target/release"
        / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
    )

    def run(*args):
        result = subprocess.run(
            [str(exe), *map(str, args)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=45,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        assert result.returncode == 0, (args, result.stdout, result.stderr)
        return json.loads(result.stdout)

    home = Path(os.environ["TURNBOOK_HOME"])
    for old in (False, True):
        py, native = (root / (f"{name}-{old}.sqlite") for name in ("python", "native"))
        with (
            ConversationMemoryStore(py),
            LocalBrainStore(py),
            CodingMemoryStore(py),
            AssociativeMemoryIndex(py),
        ):
            pass
        board = WorkState(py)
        board.db.close()
        if old:
            with sqlite3.connect(py) as source, sqlite3.connect(native) as target:
                source.backup(target)
        if old:
            for path in (py, native):
                with sqlite3.connect(path) as db:
                    db.execute("DROP TRIGGER conversation_turns_ai")
                    db.execute("ALTER TABLE conversation_turns DROP COLUMN content_z")
                    db.execute(
                        "CREATE TRIGGER conversation_turns_ai AFTER INSERT ON conversation_turns "
                        "BEGIN INSERT INTO conversation_turns_fts(rowid,content_redacted) "
                        "VALUES(new.revision,new.content_redacted); END"
                    )
                    db.execute("DROP INDEX work_items_queue")
                    db.execute("ALTER TABLE work_items DROP COLUMN is_open")
                    db.execute("ALTER TABLE work_items DROP COLUMN updated_at")
                    db.execute(
                        "INSERT INTO work_items VALUES(?,?,?,?)",
                        (
                            str(root),
                            "sample",
                            1,
                            json.dumps({"state": "ACTIVE", "updated_at": "2026-11-09T12:00:00"}),
                        ),
                    )
        with ConversationMemoryStore(py), LocalBrainStore(py):
            pass
        board = WorkState(py)
        board.db.close()
        assert run("--bootstrap-schema", native)["status"] == "READY"
        assert run("--bootstrap-schema", native)["status"] == "READY"
        with sqlite3.connect(py) as expected, sqlite3.connect(native) as actual:
            tables = [
                r[0] for r in expected.execute("SELECT name FROM sqlite_master WHERE type='table'")
            ]
            for table in tables:
                assert list(expected.execute(f'PRAGMA table_info("{table}")')) == list(
                    actual.execute(f'PRAGMA table_info("{table}")')
                ), table
                before = list(expected.execute(f'SELECT * FROM "{table}"'))
                after = list(actual.execute(f'SELECT * FROM "{table}"'))
                if table == "local_brain_meta" and not old:
                    # Fresh independent stores each generate a distinct 128-bit ID.
                    for rows in (before, after):
                        identity = dict(rows)["store_id"]
                        assert len(identity) == 32 and int(identity, 16) >= 0
                    before = [(k, v) for k, v in before if k != "store_id"]
                    after = [(k, v) for k, v in after if k != "store_id"]
                assert before == after, (table, before, after)
            assert (
                "content_z"
                in actual.execute(
                    "SELECT sql FROM sqlite_master WHERE name='conversation_turns_ai'"
                ).fetchone()[0]
            )
    choices = 0
    for old in (False, True):
        cache = home / "development.semantic-embed-mpnet8.vec"
        if old:
            cache.mkdir()
        for file_value in (
            None,
            "",
            "gemma",
            "english",
            "multilingual",
            "intfloat/multilingual-e5-base@onnx/model.onnx",
        ):
            file = home / "model.txt"
            file.unlink(missing_ok=True)
            if file_value is not None:
                file.write_text(file_value + "\n", encoding="utf-8")
            for env in ("", "gemma", "multilingual", "custom/repo@onnx/custom.onnx"):
                os.environ["TURNBOOK_MODEL"] = env
                result = run("--model-choice")
                assert result == {"model": chosen_model(), "migrating": migrating()}, (
                    result,
                    file_value,
                    env,
                )
                choices += 1
    print(
        "PASS: fresh/legacy schema and idempotent upgrade parity, "
        f"{choices} model choices equal Python"
    )
    print("profile:", root)


if __name__ == "__main__":
    main()
