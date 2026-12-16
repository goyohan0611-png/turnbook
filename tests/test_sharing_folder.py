"""Model-free adapter/reference checks; these do not establish Rust runtime parity."""

import _isolate  # noqa: F401

from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import unittest

from turnbook import sharing_folder as folder


class FolderAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="sharing-folder-fixture-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.shared = self.root / "shared"
        (self.shared / "log").mkdir(parents=True)
        self.db_path = self.root / "index.sqlite"
        self.db = sqlite3.connect(self.db_path)
        self.addCleanup(self.db.close)
        self.db.executescript(
            "CREATE TABLE brain_log_cursor(source TEXT PRIMARY KEY,"
            "offset INTEGER NOT NULL, mark TEXT);"
        )
        self.settings = {"core": True}
        self.opener = mock.Mock(side_effect=lambda value: value)
        self.save = mock.Mock(side_effect=lambda changes: self.settings.update(changes))
        self.sharing = SimpleNamespace(
            BATCH_BYTES=8 << 20,
            MARK_BYTES=4096,
            _opener=lambda _: self.opener,
            _marker=lambda _: self.shared / "sealed.json",
            _line_key=lambda _: None,
            _config=lambda: dict(self.settings),
            _folder_id=lambda _: str(self.shared.resolve()),
            _save=self.save,
        )

    def entry(self, raw=b"a\n", offset=0, mark=None):
        path = self.shared / "log/a.jsonl"
        path.write_bytes(raw)
        return {"source": path.name, "path": str(path), "offset": offset, "mark": mark}

    def fake_core(self, reply=None, error=None):
        client = mock.Mock()
        client.alive.return_value = True

        def ask(**request):
            if request["op"] == "sharing_folder_support":
                return {
                    "id": request["id"],
                    "ok": True,
                    "sharing_folder_plan": 1,
                    "raw_encoding": "hex",
                }
            if error is not None:
                raise error
            return {**reply, "id": request["id"]} if reply is not None else None

        client.ask.side_effect = ask
        return client

    def test_fixed_byte_cases_use_independent_reference(self):
        cases = json.loads(
            (Path(__file__).parent / "fixtures/sharing_folder_cases.json").read_text(
                encoding="utf-8"
            )
        )
        for case in cases:
            files = []
            for item in case["files"]:
                path = self.shared / "log" / item["source"]
                path.write_bytes(bytes.fromhex(item["hex"]))
                offset = item.get("offset", 0)
                previous = bytes.fromhex(item.get("previous_hex", ""))
                mark = (
                    hashlib.sha256(previous[max(0, offset - 4096) : offset]).hexdigest()
                    if "previous_hex" in item
                    else None
                )
                files.append(
                    {"source": path.name, "path": str(path), "offset": offset, "mark": mark}
                )
            actual = folder.reference_plan(files, batch_bytes=case["budget"], mark_bytes=4096)
            self.assertEqual([c["raw_hex"] for c in actual["chunks"]], case["raw"], case["name"])
            self.assertEqual([c["end"] for c in actual["chunks"]], case["ends"], case["name"])
            self.assertIs(actual["more"], case["more"], case["name"])

    def test_old_dead_and_failing_core_return_no_partial_plan(self):
        files = [self.entry()]
        clients = [
            None,
            self.fake_core(error=ConnectionError("synthetic dead core")),
            self.fake_core(reply={"ok": False, "error": "response_too_large"}),
        ]
        old = mock.Mock()
        old.alive.return_value = True
        old.ask.return_value = {"ok": True}
        clients.append(old)
        dead = mock.Mock()
        dead.alive.return_value = False
        clients.append(dead)
        for client in clients:
            self.assertIsNone(
                folder.native_plan(
                    client, self.db_path, self.shared, files, batch_bytes=8 << 20, mark_bytes=4096
                )
            )
        dead.ask.assert_not_called()

    def test_inbound_size_is_checked_before_any_core_call(self):
        entry = self.entry()
        entry["source"] = "x" * folder.MAX_LINE + ".jsonl"
        client = self.fake_core()
        self.assertIsNone(
            folder.native_plan(
                client, self.db_path, self.shared, [entry], batch_bytes=8 << 20, mark_bytes=4096
            )
        )
        client.ask.assert_not_called()

    def test_bad_or_oversized_response_is_discarded_before_decode_or_cursor_write(self):
        files = [self.entry()]
        valid = folder.reference_plan(files, batch_bytes=8 << 20, mark_bytes=4096)
        for plan in (
            {"chunks": [{**valid["chunks"][0], "raw_hex": "00"}], "more": False},
            {"chunks": valid["chunks"] * 2, "more": False},
            {"chunks": [{**valid["chunks"][0], "raw_hex": "61" * folder.MAX_LINE}], "more": False},
        ):
            client = self.fake_core(reply={"ok": True, "plan": plan})
            self.assertIsNone(
                folder.native_plan(
                    client, self.db_path, self.shared, files, batch_bytes=8 << 20, mark_bytes=4096
                )
            )
        self.assertEqual(self.db.execute("SELECT * FROM brain_log_cursor").fetchall(), [])

    def test_no_key_stops_before_manifest_core_or_opener(self):
        self.entry()
        (self.shared / "sealed.json").write_text("{}", encoding="utf-8")
        client = self.fake_core()
        self.assertEqual(
            folder.new_folder_lines(self.db, self.shared, self.sharing, native=client),
            ([], [], False),
        )
        client.ask.assert_not_called()
        self.opener.assert_not_called()

    def test_reread_prelude_remains_python_and_only_returns_candidate_cursor(self):
        self.entry(raw=b"a\n")
        self.db.executemany(
            "INSERT INTO brain_log_cursor VALUES(?,?,?)",
            [("a.jsonl", 2, None), ("postgres:fixture", 100, None)],
        )
        self.db.commit()
        self.settings["folder_reread"] = str(self.shared.resolve())
        actual = folder.new_folder_lines(self.db, self.shared, self.sharing, force_reference=True)
        self.assertEqual(actual[0], ["a"])
        self.assertEqual(actual[1][0][:2], ("a.jsonl", 2))
        self.assertEqual(
            self.db.execute("SELECT source FROM brain_log_cursor").fetchall(),
            [("postgres:fixture",)],
        )
        self.save.assert_called_once_with({"folder_reread": None})

    def test_force_reference_and_default_off_never_consult_core(self):
        self.entry(raw=b"a\xe2\x80\xa8b\n")
        client = self.fake_core(error=AssertionError("must not call"))
        for forced, setting in ((True, True), (False, False), (False, None)):
            self.settings["core"] = setting
            lines, cursors, more = folder.new_folder_lines(
                self.db, self.shared, self.sharing, native=client, force_reference=forced
            )
            self.assertEqual(lines, ["a", "b"])
            self.assertEqual(cursors[0][1], 6)
            self.assertFalse(more)
        client.ask.assert_not_called()

    def test_native_failure_runs_full_reference_once_and_keeps_io_error(self):
        self.entry()
        client = self.fake_core(error=TimeoutError("read timeout"))
        with mock.patch.object(folder, "reference_plan", wraps=folder.reference_plan) as reference:
            lines, _, _ = folder.new_folder_lines(self.db, self.shared, self.sharing, native=client)
        self.assertEqual(lines, ["a"])
        reference.assert_called_once()
        self.assertEqual(self.db.execute("SELECT * FROM brain_log_cursor").fetchall(), [])

    def test_preserved_original_is_full_fallback_in_product_adapter(self):
        self.entry()
        original = mock.Mock(return_value=(["whole reference"], [], False))
        self.sharing._new_lines_python = original
        client = self.fake_core(error=TimeoutError("synthetic"))
        result = folder.new_folder_lines(self.db, self.shared, self.sharing, native=client)
        self.assertEqual(result, (["whole reference"], [], False))
        original.assert_called_once_with(self.db, self.shared)

    def test_wrong_capability_id_never_sends_plan_and_uses_whole_original(self):
        self.entry()
        original = mock.Mock(return_value=(["original entire batch"], [], False))
        self.sharing._new_lines_python = original
        client = mock.Mock()
        client.alive.return_value = True
        client.ask.side_effect = lambda **request: {
            "ok": True,
            "id": "different-" + request["id"],
            "sharing_folder_plan": 1,
            "raw_encoding": "hex",
        }
        result = folder.new_folder_lines(self.db, self.shared, self.sharing, native=client)
        self.assertEqual(result, (["original entire batch"], [], False))
        self.assertEqual(client.ask.call_count, 1)
        self.assertEqual(client.ask.call_args.kwargs["op"], "sharing_folder_support")
        original.assert_called_once_with(self.db, self.shared)
        self.assertEqual(self.db.execute("SELECT * FROM brain_log_cursor").fetchall(), [])

    def test_valid_chunk_prefix_plus_invalid_suffix_has_no_partial_application(self):
        entry = self.entry()
        good = folder.reference_plan([entry], batch_bytes=8 << 20, mark_bytes=4096)["chunks"][0]
        original = mock.Mock(return_value=(["full original"], [], False))
        self.sharing._new_lines_python = original
        for invalid in (
            {**good, "source": "not-in-manifest.jsonl"},
            {**good, "raw_hex": "ff"},
            {**good, "end": "2"},
        ):
            original.reset_mock()
            self.opener.reset_mock()
            client = self.fake_core(
                reply={"ok": True, "plan": {"chunks": [good, invalid], "more": False}}
            )
            result = folder.new_folder_lines(self.db, self.shared, self.sharing, native=client)
            self.assertEqual(result, (["full original"], [], False))
            self.opener.assert_not_called()
            original.assert_called_once_with(self.db, self.shared)
            self.assertEqual(self.db.execute("SELECT * FROM brain_log_cursor").fetchall(), [])

    def test_startup_authority_uses_only_literal_config_with_service_precedence(self):
        second = self.root / "second"
        (second / "log").mkdir(parents=True)
        with mock.patch.dict(os.environ, {"TURNBOOK_FOLDER": str(second)}):
            self.assertEqual(
                folder.startup_read_root({"memory_folder": str(self.shared)}, {}),
                str(self.shared.resolve()),
            )
            self.assertEqual(
                folder.startup_read_root({}, {"memory_folder": "local"}), str(second.resolve())
            )
            for value in ("local", "gm1.synthetic", "gmt1.synthetic", "postgres://synthetic/db"):
                self.assertIsNone(folder.startup_read_root({"memory_folder": value}, {}))
        self.assertIsNone(
            folder.startup_read_root({"memory_folder": str(self.root / "missing")}, {})
        )

    def test_context_binding_restores_and_does_not_cross_threads(self):
        client, observations = object(), []
        self.assertIsNone(folder._LIVE.get())
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            with folder.using(client):
                self.assertIs(folder._LIVE.get(), client)
                thread = threading.Thread(target=lambda: observations.append(folder._LIVE.get()))
                thread.start()
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
                raise RuntimeError("synthetic")
        self.assertEqual(observations, [None])
        self.assertIsNone(folder._LIVE.get())

    def test_postgres_default_off_and_absent_binding_use_original_directly(self):
        original = mock.Mock(return_value=([], [], False))
        self.sharing._new_lines_python = original
        self.sharing.is_database = lambda value: (
            isinstance(value, str) and value.startswith("postgres:")
        )
        with folder.using(self.fake_core()):
            self.assertEqual(
                folder.dispatched_new_lines(self.db, "postgres:fixture", self.sharing),
                ([], [], False),
            )
            self.settings["core"] = False
            folder.dispatched_new_lines(self.db, self.shared, self.sharing)
        self.settings["core"] = True
        folder.dispatched_new_lines(self.db, self.shared, self.sharing)
        self.assertEqual(original.call_count, 3)

    def test_real_python_folder_branch_six_passes_on_core_refusal(self):
        from turnbook import sharing

        client = mock.Mock()
        client.alive.return_value = True
        client.ask.side_effect = lambda **request: {
            "id": request["id"],
            "ok": False,
            "error": "sharing_read_scope_unavailable",
        }
        leaf = self.shared / "log/a.jsonl"
        original = sharing._new_lines_python
        with (
            mock.patch.object(sharing, "_config", return_value={"core": True}),
            mock.patch.object(sharing, "_opener", return_value=lambda value: value),
            mock.patch.object(sharing, "_marker", return_value=self.shared / "sealed.json"),
        ):
            for raw in (b"a\n", b"a\nb\npartial", b"a\nb\npartial\n", b"x\n", b"y\n", None):
                if raw is None:
                    leaf.unlink()
                else:
                    leaf.write_bytes(raw)
                expected = original(self.db, self.shared)
                before = self.db.execute("SELECT * FROM brain_log_cursor").fetchall()
                with (
                    folder.using(client),
                    mock.patch.object(sharing, "_new_lines_python", wraps=original) as fallback,
                ):
                    actual = sharing._new_lines(self.db, self.shared)
                    fallback.assert_called_once_with(self.db, self.shared)
                self.assertEqual(actual, expected)
                self.assertEqual(
                    self.db.execute("SELECT * FROM brain_log_cursor").fetchall(), before
                )
                for source, offset, mark in actual[1]:
                    self.db.execute(
                        "INSERT OR REPLACE INTO brain_log_cursor VALUES(?,?,?)",
                        (source, offset, mark),
                    )
                self.db.commit()
        self.assertTrue(client.ask.call_count >= 6)
        self.assertTrue(
            all(call.kwargs["op"] == "sharing_folder_support" for call in client.ask.call_args_list)
        )

    def test_real_reference_permission_error_is_preserved_after_fallback(self):
        from turnbook import sharing

        entry = self.entry()
        denied = PermissionError(13, "synthetic fixture denial", entry["path"])
        client = self.fake_core(error=TimeoutError("synthetic core timeout"))
        with (
            mock.patch.object(sharing, "_config", return_value={"core": True}),
            mock.patch.object(sharing, "_opener", return_value=lambda value: value),
            mock.patch.object(sharing, "_marker", return_value=self.shared / "sealed.json"),
            mock.patch.object(Path, "open", side_effect=denied),
            folder.using(client),
        ):
            with self.assertRaises(PermissionError) as expected:
                sharing._new_lines_python(self.db, self.shared)
            with self.assertRaises(PermissionError) as actual:
                sharing._new_lines(self.db, self.shared)
        self.assertIs(actual.exception, expected.exception)
        self.assertEqual(self.db.execute("SELECT * FROM brain_log_cursor").fetchall(), [])

    def test_real_postgres_branch_keeps_original_transport_and_never_consults_core(self):
        from turnbook import sharing

        client = mock.Mock()
        destination = "postgresql://synthetic.invalid/fixture"
        with (
            mock.patch.object(
                sharing, "_read_rows", side_effect=[[("fixture-hub",)], [(7, "row")]]
            ),
            mock.patch.object(sharing, "_opener", return_value=lambda value: value),
            mock.patch.object(
                sharing, "_config", side_effect=AssertionError("PG needs no core flag")
            ),
            folder.using(client),
        ):
            actual = sharing._new_lines(self.db, destination)
        self.assertEqual(actual, (["row"], [("postgres:fixture-hub", 7, None)], False))
        client.ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
