"""The core switch and side-effect-free capture fallback, on generated transcripts only."""

import _isolate  # noqa: F401
from pathlib import Path
from unittest import mock
import json
import os
import subprocess
import sys
import tempfile
import unittest

from turnbook.conversation_memory import CodexConversationCapture, ConversationMemoryStore
from turnbook.local_embedder import LocalEmbedder
from turnbook.native_capture import live_core

ROOT = Path(__file__).resolve().parents[1]
EXE = (
    ROOT / "native/core/target/release/examples" / ("capture.exe" if os.name == "nt" else "capture")
)


class Driver:
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = 0, fail_at

    def alive(self):
        return True

    def ask(self, **request):
        self.calls += 1
        if self.calls == self.fail_at:
            raise ConnectionError("lost read-only plan")
        env = {
            **os.environ,
            "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
        }
        result = subprocess.run(
            [str(EXE)],
            input=json.dumps(request) + "\n",
            text=True,
            capture_output=True,
            encoding="utf8",
            env=env,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        plan = json.loads(result.stdout)
        if plan.get("unsupported"):
            raise RuntimeError("unsupported_capture")
        return {"plan": plan}


@unittest.skipUnless(EXE.exists(), "native capture driver not built")
class NativeCaptureTests(unittest.TestCase):
    def fixture(self, root, content="hello password=abc1234"):
        source = root / "sessions"
        source.mkdir()
        for n in range(2):
            (source / f"s{n}.jsonl").write_text(
                json.dumps(
                    {
                        "timestamp": "2026-11-05T12:00:00",
                        "type": "response_item",
                        "payload": {"type": "message", "role": "user", "content": content},
                    }
                )
                + "\n",
                encoding="utf8",
            )
        return source

    def test_existing_core_switch_selects_the_reader_and_an_idle_pass_adds_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver()
            source = self.fixture(root)
            with ConversationMemoryStore(root / "brain.sqlite") as store:
                capture = CodexConversationCapture(source, store, state_path=root / "cursor.json")
                capture._write_state({})
                with (
                    mock.patch("turnbook.core.enabled", return_value=True),
                    mock.patch.object(LocalEmbedder, "CORE", driver),
                    mock.patch.object(
                        capture, "_scan_python", side_effect=AssertionError("fallback")
                    ),
                ):
                    self.assertEqual(capture.scan()["recorded_turns"], 2)
                    before = capture.state_path.stat().st_mtime_ns
                    self.assertEqual(capture.scan()["recorded_turns"], 0)
                    self.assertEqual(capture.state_path.stat().st_mtime_ns, before)
                self.assertEqual(driver.calls, 4)
                self.assertEqual(
                    [
                        r[0]
                        for r in store.db.execute("SELECT content_redacted FROM conversation_turns")
                    ],
                    ["hello password=[REDACTED]"] * 2,
                )
            with (
                mock.patch("turnbook.core.enabled", return_value=False),
                mock.patch.object(LocalEmbedder, "CORE", driver),
            ):
                self.assertIsNone(live_core())

    def test_lost_second_file_plan_falls_back_before_any_record_or_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root, driver, published = Path(directory), Driver(fail_at=2), []
            source = self.fixture(root)
            with ConversationMemoryStore(root / "brain.sqlite") as store:
                capture = CodexConversationCapture(
                    source, store, state_path=root / "cursor.json", publish=published.append
                )
                capture._write_state({})
                with (
                    mock.patch("turnbook.native_capture.live_core", return_value=driver),
                    mock.patch.object(store, "record", wraps=store.record) as record,
                ):
                    result = capture.scan()
                self.assertEqual(record.call_count, 2)
                self.assertEqual(len(published), 2)
                self.assertEqual(
                    [r["disposition"] for r in result["record_results"]], ["RECORDED", "RECORDED"]
                )

    def test_unsupported_surrogate_file_keeps_python_prepare_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver()
            source = self.fixture(root, content="public lone \ud800 tail")
            with ConversationMemoryStore(root / "brain.sqlite") as store:
                capture = CodexConversationCapture(source, store, state_path=root / "cursor.json")
                capture._write_state({})
                with mock.patch("turnbook.native_capture.live_core", return_value=driver):
                    self.assertEqual(capture.scan()["recorded_turns"], 2)
                self.assertEqual(
                    [
                        r[0]
                        for r in store.db.execute("SELECT content_redacted FROM conversation_turns")
                    ],
                    ["public lone ? tail"] * 2,
                )

    def test_unicode_code_boundary_preserves_action_without_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver()
            source = self.fixture(root)
            for path in source.iterdir():
                action = {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call",
                        "input": "\u0301cmd: " + json.dumps("echo hi"),
                    },
                }
                reply = {
                    "type": "response_item",
                    "payload": {"type": "message", "role": "assistant", "content": "done"},
                }
                path.write_text(
                    json.dumps(action) + "\n" + json.dumps(reply) + "\n", encoding="utf8"
                )
            with ConversationMemoryStore(root / "brain.sqlite") as store:
                capture = CodexConversationCapture(source, store, state_path=root / "cursor.json")
                capture._write_state({})
                with (
                    mock.patch("turnbook.native_capture.live_core", return_value=driver),
                    mock.patch.object(capture, "_scan_python", wraps=capture._scan_python) as ref,
                ):
                    self.assertEqual(capture.scan()["recorded_turns"], 4)
                    self.assertEqual(ref.call_count, 0)
                self.assertEqual(
                    store.db.execute(
                        "SELECT count(*) FROM conversation_turns WHERE content_redacted=?",
                        ("Did:\nran: echo hi",),
                    ).fetchone()[0],
                    2,
                )
