from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import json
import tempfile
import unittest

import _isolate  # noqa: F401

from turnbook.automatic_capture import AutomaticCaptureService, make_config
from turnbook.local_embedder import LocalEmbedder


class FakeCore:
    def __init__(self, *, old=False, ambiguous=False, error=None, restart=False):
        self.old, self.ambiguous, self.error = old, ambiguous, error
        self.restart, self.stopped, self.calls = restart, False, []

    def alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True

    def ask(self, **request):
        self.calls.append(request)
        if request["op"] == "capture_support":
            if self.old:
                raise RuntimeError("unknown_op")
            return {"capture_loop": 1}
        if request["op"] == "capture_start":
            if self.ambiguous:
                raise TimeoutError("lost start reply")
            return {"started": True}
        return {"capture": {"finished": True, "error": self.error, "restart": self.restart}}


class NativeCaptureLoopTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        config = make_config(
            workspace=root,
            project_id="p",
            session_id="s",
            sessions_root=root / "missing",
            db_path=root / "brain.sqlite",
        )
        config["code_workspaces"] = []
        self.service = AutomaticCaptureService(config, state_dir=root / "state")
        self.service.brain = SimpleNamespace()
        self.service.run_once = mock.Mock(return_value={"conversation_sources": {}})
        self.service.embed_new_turns = mock.Mock(return_value=0)
        self.service.pull_shared = mock.Mock()
        self.enterContext(mock.patch.object(LocalEmbedder, "CORE", None))

    def run_loop(self, native, enabled=True):
        self.service._core = native
        with mock.patch("turnbook.core.enabled", return_value=enabled):
            self.service.run_forever(max_iterations=1)

    def test_disabled_switch_keeps_the_reference_loop(self):
        native = FakeCore()
        self.run_loop(native, enabled=False)
        self.service.run_once.assert_called_once_with(capture_code=True)
        self.assertEqual(native.calls, [])

    def test_enabled_switch_gives_the_loop_and_embedding_to_core(self):
        native = FakeCore()
        self.run_loop(native)
        self.service.run_once.assert_not_called()
        self.service.embed_new_turns.assert_not_called()
        self.assertEqual(
            [r["op"] for r in native.calls], ["capture_support", "capture_start", "capture_status"]
        )
        self.assertEqual(native.calls[1]["max_iterations"], 1)
        self.assertIsNotNone(self.service.brain.capture_companion)

    def test_an_older_core_keeps_the_reference_scheduler(self):
        native = FakeCore(old=True)
        self.run_loop(native)
        self.service.run_once.assert_called_once()
        self.assertFalse(native.stopped)

    def test_an_ambiguous_start_is_stopped_before_python_resumes(self):
        native = FakeCore(ambiguous=True)

        def reference(**_):
            self.assertTrue(native.stopped)
            return {"conversation_sources": {}}

        self.service.run_once.side_effect = reference
        self.run_loop(native)
        self.service.run_once.assert_called_once()
        self.assertIsNone(LocalEmbedder.CORE)

    def test_a_native_runtime_error_never_starts_a_second_loop(self):
        native = FakeCore(error="durable capture failure")
        with self.assertRaisesRegex(RuntimeError, "durable capture failure"):
            self.run_loop(native)
        self.assertTrue(native.stopped)
        self.service.run_once.assert_not_called()
        self.assertFalse(self.service.pid_path.exists())

    def test_migration_restarts_only_after_releasing_the_service_lock(self):
        import fasteners

        native = FakeCore(restart=True)

        def restart():
            self.assertTrue(native.stopped)
            lock = fasteners.InterProcessLock(str(self.service.state_dir / "service.lock"))
            self.assertTrue(lock.acquire(blocking=False))
            lock.release()

        with mock.patch("turnbook.automatic_capture.ensure_service", side_effect=restart) as ensure:
            self.run_loop(native)
        ensure.assert_called_once()

    def test_a_missing_core_keeps_the_reference_scheduler(self):
        with (
            mock.patch("turnbook.core.enabled", return_value=True),
            mock.patch("turnbook.core.start", return_value=None),
        ):
            self.service.run_forever(max_iterations=1)
        self.service.run_once.assert_called_once()

    def test_finite_limits_cannot_turn_into_unbounded_native_requests(self):
        for limit, expected in ((-1, 0), (1.5, 2), (True, 1)):
            native = FakeCore()
            self.service._core = native
            with mock.patch("turnbook.core.enabled", return_value=True):
                self.service.run_forever(max_iterations=limit)
            self.assertEqual(native.calls[1]["max_iterations"], expected)

    def test_compatibility_planning_never_writes_the_store_or_cursor(self):
        from turnbook.capture_prepare import prepare

        source = self.service.state_dir / "source.jsonl"
        source.write_text(
            json.dumps(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "text", "text": "x\ud800"}],
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        before = {p: p.read_bytes() for p in self.service.state_dir.iterdir() if p.is_file()}
        plan = prepare(
            {
                "path": str(source),
                "db": str(self.service.db_path),
                "reader": "codex",
                "client": "codex",
                "now": "2026-11-05T12:00:00",
            }
        )
        self.assertEqual(plan["events"][0]["turn"]["content_redacted"], "x?")
        self.assertEqual(plan["offset"], source.stat().st_size)
        self.assertFalse(self.service.db_path.exists())
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.service.state_dir.iterdir() if p.is_file()}
        )

    def test_companion_provisions_a_migration_only_when_requested(self):
        from turnbook.capture_companion import handle
        from turnbook.local_embedder import GEMMA

        request = {"db": str(self.service.db_path), "action": "migration_model"}
        with mock.patch("turnbook.local_embedder.model_paths", return_value=("tokenizer", "graph")):
            result = handle(self.service, request)
        self.assertEqual(result, {"model": GEMMA, "tokenizer": "tokenizer", "onnx": "graph"})


if __name__ == "__main__":
    unittest.main()
