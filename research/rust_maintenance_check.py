"""Live rule/tool metadata and associative index parity without model loading."""

from pathlib import Path
from unittest import mock
import json
import os
import sqlite3
import subprocess
import sys

from rust_startup_check import ROOT, isolate


def main():
    root = isolate("rust-maintenance-")
    sys.path.insert(0, str(ROOT / "src"))
    from turnbook import mcp_server
    from turnbook.associative_memory import AssociativeMemoryIndex
    from turnbook.brain_service import snapshot
    from turnbook.coding_memory import CodingMemoryCapture, CodingMemoryStore
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.local_brain import LocalBrainStore

    exe = (
        ROOT
        / "native/core/target/release/examples"
        / ("metadata.exe" if os.name == "nt" else "metadata")
    )
    child = subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    )
    db = root / "brain.sqlite"

    def ask(**request):
        child.stdin.write(json.dumps({"db": str(db), **request}, ensure_ascii=False) + "\n")
        child.stdin.flush()
        return json.loads(child.stdout.readline())

    with ConversationMemoryStore(db), LocalBrainStore(db), AssociativeMemoryIndex(db):
        pass
    checks = 0
    try:
        server = mcp_server.build_server(db)
        for content in (
            None,
            "Always answer in Korean. 한국어로 답해 주세요.",
            "Use concise examples.",
        ):
            if content:
                with LocalBrainStore(db) as store:
                    store.remember(
                        {
                            "memory_id": "rule-" + str(checks),
                            "scope": "global",
                            "memory_type": "RULE",
                            "title": "User rule",
                            "content": content,
                            "effective_at": "2026-11-09T12:00:00",
                            "known_at": "2026-11-09T12:00:00",
                            "actor": "user",
                            "tags": [],
                            "entities": [],
                            "provenance": {"source_type": "user", "source_ref": "stage5"},
                        }
                    )
            for captured in (False, True):
                expected = snapshot(server, db, captured)
                actual = ask(op="meta", captured=captured)
                assert actual == expected, (captured, actual, expected)
                checks += 1
            assert ask(op="publish")["ok"]
            cached = json.loads(
                (Path(os.environ["TURNBOOK_HOME"]) / "brain-meta.json").read_text(encoding="utf-8")
            )
            assert cached["db:"]["proactive"] == ask(op="meta", captured=False)
        reference_db = root / "reference.sqlite"
        with sqlite3.connect(db) as source, sqlite3.connect(reference_db) as target:
            source.backup(target)
        native_result = ask(op="index", now="2026-11-09T13:00:00.000000")
        with AssociativeMemoryIndex(reference_db) as index:
            with mock.patch(
                "turnbook.associative_memory.now",
                return_value="2026-11-09T13:00:00.000000",
                create=True,
            ):
                python_result = index.sync_sources(limit=200)
        assert native_result == python_result, (native_result, python_result)
        # Chat-side folder changes retain the exact user-run terminal contract.
        for args in (
            {},
            {"path": str(root / "share")},
            {"share_existing": True},
            {"path": "C:/bad;command"},
            {"export_to": "diary.jsonl", "project": str(root)},
            {"import_from": "diary.jsonl"},
        ):
            expected = server._tool_manager.get_tool("brain_folder").fn(**args)
            actual = ask(op="folder", args=args)
            assert actual == expected, (args, actual, expected)
            checks += 1
        workspace = root / "workspace"
        workspace.mkdir()
        with CodingMemoryStore(db) as store:
            capture = CodingMemoryCapture(
                workspace,
                store,
                project_id="stage5",
                session_id="s",
                state_dir=root / "coding-state",
                now=lambda: "2026-11-09T12:00:00",
            )
            capture.initialize_baseline()
            (workspace / "app.py").write_text(
                "def hello():\n    return '한국어'\n", encoding="utf-8"
            )
            capture.scan(reason="Create greeting", related_tests=["test_hello"])
            (workspace / "app.py").write_text(
                "def hello():\n    return '한국어 수정'\n", encoding="utf-8"
            )
            capture.scan(reason="Update greeting", related_tests=["test_hello"])
        for args in (
            {},
            {"project_id": "stage5"},
            {"project_id": "absent"},
            {"file_path": "app.py"},
            {"symbol": "hello"},
            {"change_kind": "added"},
            {"happened_from": "2026-11-09"},
            {"happened_to": "2026-11-09"},
            {"happened_from": "2026-11-09T11:00:00+09:00"},
            {"max_diff_chars": 10},
            {"happened_from": "invalid"},
            {"limit": 0},
        ):
            expected = server._tool_manager.get_tool("code_activity").fn(**args)
            actual = ask(op="code_activity", args=args)
            assert actual == expected, (args, actual, expected)
            checks += 1
        print(
            f"PASS: {checks} metadata/rules/folder outputs and background index plan equal Python"
        )
    finally:
        child.stdin.close()
        assert child.wait(timeout=10) == 0
        print("profile:", root)


if __name__ == "__main__":
    main()
