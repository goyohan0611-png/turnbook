import _isolate  # noqa: F401  (first: never touch the real ~/.turnbook)
from pathlib import Path
import json
import socket
import tempfile
import threading
import unittest

from turnbook import brain_service


class BrainServiceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = Path(self.folder.name) / "brain.sqlite"
        self.service = brain_service.BrainService(self.db).start()

    def tearDown(self):
        self.service.listener.close()
        self.folder.cleanup()

    def test_tools_answer_as_the_mcp_server_does(self):
        client = brain_service.Client()
        meta = client.ask(op="meta", captured=True)
        names = {t["name"] for t in meta["tools"]}
        self.assertIn("brain_context", names)
        self.assertIn("brain_work_status", names)
        self.assertTrue(meta["instructions"])
        saved = client.ask(op="tool", name="brain_remember",
                           args={"content": "our dog Kongi is a golden retriever"})
        self.assertTrue(saved["ok"])
        self.assertFalse(saved["result"].get("isError", False))
        found = client.ask(op="tool", name="brain_recall", args={"query": "Kongi"})
        self.assertIn("Kongi", json.dumps(found["result"], ensure_ascii=False))
        wrong = client.ask(op="tool", name="no_such_tool", args={})
        self.assertTrue(wrong["result"]["isError"])
        client.close()

    def test_a_new_session_reads_the_store_it_was_asked_about(self):
        """SessionStart from the native hook: the service's store (or the one the hook names),
        not whatever TURNBOOK_DB the service process inherited (2026-11-04: the board and rules
        never reached a new Claude session)."""
        import os
        from unittest import mock
        client = brain_service.Client()
        client.ask(op="tool", name="brain_remember",
                   args={"content": "Always answer in Korean.", "memory_type": "rule"})
        event = {"cwd": self.folder.name, "session_id": "s1", "source": "startup"}
        elsewhere = str(Path(self.folder.name) / "other.sqlite")
        with mock.patch.dict(os.environ, {"TURNBOOK_DB": elsewhere}):
            text = client.ask(op="session", event=event)["text"]
            named = client.ask(op="session", event=event, db=str(self.db))["text"]
        self.assertIn("Always answer in Korean.", text)
        self.assertIn("Always answer in Korean.", named)
        client.close()

    def test_a_write_asked_twice_runs_once(self):
        """A front that lost the reply asks again with the same id: the first answer, not a
        second memory."""
        client = brain_service.Client()
        args = {"content": "the meeting moved to Tuesday"}
        first = client.ask(id="w1", op="tool", name="brain_remember", args=args)
        again = client.ask(id="w1", op="tool", name="brain_remember", args=args)
        self.assertEqual(first, again)
        listed = client.ask(op="tool", name="brain_recall", args={"query": "meeting"})
        matches = listed["result"]["structuredContent"]["matches"]
        self.assertEqual(sum("moved to Tuesday" in m["content"] for m in matches), 1)
        client.close()

    def test_core_write_maintenance_never_replays_the_tool(self):
        from unittest import mock
        client = brain_service.Client()
        indexed = []
        with mock.patch("turnbook.mcp_server.index_in_background", side_effect=indexed.append), \
                mock.patch.object(self.service, "tool", side_effect=AssertionError("replayed")):
            supported = client.ask(op="write_support")
            self.assertTrue(supported["ok"])
            self.assertEqual(supported["write_maintenance"], 1)
            self.assertEqual(indexed, [])
            for name in ("brain_remember", "brain_forget"):
                answer = client.ask(op="write_maintenance", name=name, db=str(self.db))
                self.assertTrue(answer["ok"])
            self.assertEqual(indexed, [self.db])
        client.close()

    def test_busy_writes_are_refused_before_they_start(self):
        client = brain_service.Client()
        for _ in range(brain_service.MAX_WRITES):
            self.service._writes.acquire()
        try:
            busy = client.ask(op="tool", name="brain_remember", args={"content": "x"})
            self.assertEqual(busy["error"], "not_started")
            read = client.ask(op="tool", name="brain_recall", args={"query": "x"})
            self.assertTrue(read["ok"])                     # reads are not held back
        finally:
            for _ in range(brain_service.MAX_WRITES):
                self.service._writes.release()
        client.close()

    def test_the_wrong_key_gets_nothing(self):
        info = json.loads(brain_service.file().read_text(encoding="utf-8"))
        with socket.create_connection(("127.0.0.1", info["port"]), timeout=5) as sock:
            reader = sock.makefile("rb")
            hello = json.loads(reader.readline())
            fake = brain_service.proof(b"not the token", "client", hello["nonce"])
            sock.sendall(json.dumps({"auth": fake, "nonce": "n"}).encode() + b"\n")
            try:                                            # closed already, or closing
                sock.sendall(json.dumps({"op": "meta"}).encode() + b"\n")
                self.assertEqual(reader.readline(), b"")    # no answer
            except OSError:
                pass

    def test_a_line_too_long_is_cut_off(self):
        client = brain_service.Client()
        old = brain_service.MAX_LINE                        # the server reads its limit live
        brain_service.MAX_LINE = 100
        try:
            client._send({"op": "meta", "pad": "x" * 500})
            with self.assertRaises((ConnectionError, OSError)):
                client._read()
        finally:
            brain_service.MAX_LINE = old
            client.close()

    def test_a_listener_without_the_key_is_not_trusted(self):
        """The port in brain.json now belongs to someone else: the client learns it before
        sending any request."""
        fake = socket.socket()
        fake.bind(("127.0.0.1", 0))
        fake.listen(1)

        def pretend():
            conn, _ = fake.accept()
            with conn:
                reader = conn.makefile("rb")
                conn.sendall(b'{"protocol": 1, "nonce": "abc"}\n')
                reader.readline()
                conn.sendall(b'{"auth": "guess"}\n')
        threading.Thread(target=pretend, daemon=True).start()
        info = json.loads(brain_service.file().read_text(encoding="utf-8"))
        info["port"] = fake.getsockname()[1]
        brain_service.file().write_text(json.dumps(info), encoding="utf-8")
        with self.assertRaises(ConnectionError):
            brain_service.Client()
        fake.close()


if __name__ == "__main__":
    unittest.main()
