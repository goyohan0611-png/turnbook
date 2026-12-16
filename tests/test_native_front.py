"""The Rust MCP front (native/, turnbook-mcp) against a real brain service on a throwaway home:
it answers at once, shows the same tools, and runs them through the service. Skipped when the
binary is not built (cargo build --release in native/)."""
import _isolate  # noqa: F401  (first: never touch the real ~/.turnbook)
from pathlib import Path
import json
import os
import subprocess
import socket
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "native" / "target" / "release" / (
    "turnbook-mcp.exe" if os.name == "nt" else "turnbook-mcp")


@unittest.skipUnless(BINARY.exists(), "native front not built")
class NativeFrontTests(unittest.TestCase):
    def setUp(self):
        from turnbook import brain_service
        self.home = Path(os.environ["TURNBOOK_HOME"])
        self.service = brain_service.BrainService(self.home / "brain.sqlite").start()
        self.front = subprocess.Popen([str(BINARY)], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, env={**os.environ})
        self.n = 0

    def tearDown(self):
        self.front.kill()
        self.front.wait()
        self.service.listener.close()

    def rpc(self, method, params=None):
        self.n += 1
        message = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}
        self.front.stdin.write(json.dumps(message).encode() + b"\n")
        self.front.stdin.flush()
        return json.loads(self.front.stdout.readline())

    def test_it_answers_at_once_and_runs_the_tools(self):
        began = time.monotonic()
        hello = self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                        "clientInfo": {"name": "t", "version": "1"}})
        self.assertLess(time.monotonic() - began, 1.0)        # the Python server took ~7 s
        self.assertTrue(hello["result"]["instructions"])
        self.assertEqual(hello["result"]["protocolVersion"], "2025-06-18")
        tools = {t["name"]: t for t in self.rpc("tools/list")["result"]["tools"]}
        self.assertIn("brain_work_status", tools)
        self.assertTrue(tools["brain_context"]["annotations"]["readOnlyHint"])
        saved = self.rpc("tools/call", {"name": "brain_remember",
                                        "arguments": {"content": "our dog Kongi turned three"}})
        self.assertFalse(saved["result"].get("isError", False))
        found = self.rpc("tools/call", {"name": "brain_recall", "arguments": {"query": "Kongi"}})
        self.assertIn("Kongi", json.dumps(found["result"], ensure_ascii=False))
        wrong = self.rpc("tools/call", {"name": "no_such_tool", "arguments": {}})
        self.assertTrue(wrong["result"]["isError"])
        self.assertEqual(self.rpc("no/such/method")["error"]["code"], -32601)

    def test_a_pause_between_turns_does_not_break_the_next_call(self):
        """The service closes a silent line after READ_WAIT; the user reading for a while must
        not make the next tool call fail."""
        from turnbook import brain_service
        old = brain_service.READ_WAIT
        brain_service.READ_WAIT = 0.5
        try:
            first = self.rpc("tools/call", {"name": "brain_recall", "arguments": {"query": "a"}})
            self.assertFalse(first["result"].get("isError", False))
            time.sleep(1.5)
            again = self.rpc("tools/call", {"name": "brain_recall", "arguments": {"query": "b"}})
            self.assertFalse(again["result"].get("isError", False))
        finally:
            brain_service.READ_WAIT = old

    def test_the_rules_saved_reach_a_new_front(self):
        """A rule saved through one app is in the next front's tools (via brain-meta.json)."""
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "t", "version": "1"}})
        self.rpc("tools/call", {"name": "brain_remember", "arguments": {
            "content": "항상 한국어로 답해", "memory_type": "rule"}})
        meta = self.home / "brain-meta.json"
        for _ in range(100):                                   # refreshed in the background
            if meta.exists() and "항상 한국어로 답해" in meta.read_text(encoding="utf-8"):
                break
            time.sleep(0.1)
        second = subprocess.Popen([str(BINARY)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env={**os.environ})
        try:
            second.stdin.write(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n')
            second.stdin.flush()
            tools = json.loads(second.stdout.readline())["result"]["tools"]
        finally:
            second.kill()
            second.wait()
        board = next(t for t in tools if t["name"] == "brain_work_status")
        self.assertIn("항상 한국어로 답해", board["description"])

    def test_core_first_and_every_failure_falls_back(self):
        """An authenticated core read wins; refusals and a lost reply reach Python once.

        A refused write reaches the Python service, which validates and writes once.
        """
        from turnbook import brain_service
        core = brain_service.BrainService(self.home / "brain.sqlite")
        core.listener = socket.socket()
        core.listener.bind(("127.0.0.1", 0))
        core.listener.listen()
        info = self.home / "core.json"
        info.write_text(json.dumps({"port": core.listener.getsockname()[1],
                                    "token": core.token.hex()}), encoding="utf-8")
        threading.Thread(target=core._accept, daemon=True).start()
        calls = []
        mode = ["success"]

        def handle(request):
            calls.append(request)
            if mode[0] == "closed":
                raise ConnectionError("lost core read")
            if mode[0] != "success" or request["name"] != "brain_work_status":
                return {"ok": False, "error": mode[0] if mode[0] != "success" else
                        "unsupported_tool"}
            return {"ok": True, "result": {"content": [{"type": "text", "text": "core"}],
                                           "isError": False}}

        core.handle = handle
        try:
            args = {"name": "brain_work_status", "arguments": {"workspace": "C:/test"}}
            self.assertEqual(self.rpc("tools/call", args)["result"]["content"][0]["text"], "core")
            for failure in ("unsupported_tool", "other_store", "panic", "closed"):
                mode[0] = failure
                answer = self.rpc("tools/call", args)["result"]
                self.assertEqual(answer["structuredContent"]["status"], "KNOWN")
            mode[0] = "success"
            saved = self.rpc("tools/call", {"name": "brain_remember", "arguments": {
                "content": "one fallback write", "title": "fallback-write"}})
            self.assertFalse(saved["result"].get("isError", False))
            found = self.rpc("tools/call", {"name": "brain_recall", "arguments": {
                "query": "fallback-write"}})["result"]["structuredContent"]["matches"]
            self.assertEqual(sum(m["content"] == "one fallback write" for m in found), 1)
            self.assertEqual(sum(r["name"] == "brain_remember" for r in calls), 1)
            info.unlink()
            self.assertEqual(self.rpc("tools/call", args)["result"]["structuredContent"]["status"],
                             "KNOWN")
        finally:
            core.listener.close()
            info.unlink(missing_ok=True)

    def test_core_writes_fallback_only_when_refused_before_running(self):
        from turnbook import brain_service
        import sqlite3
        core = brain_service.BrainService(self.home / "brain.sqlite")
        core.listener = socket.socket()
        core.listener.bind(("127.0.0.1", 0))
        core.listener.listen()
        info = self.home / "core.json"
        info.write_text(json.dumps({"port": core.listener.getsockname()[1],
                                    "token": core.token.hex()}), encoding="utf8")
        threading.Thread(target=core._accept, daemon=True).start()
        calls = []
        mode = ["success"]

        def handle(request):
            calls.append(request)
            if mode[0] in ("unsupported_tool", "other_store", "not_started"):
                return {"ok": False, "error": mode[0]}
            answer = self.service.tool(request)  # a real durable write before the reply
            if mode[0] == "closed":
                raise ConnectionError("committed, reply lost")
            if mode[0] in ("panic", "unfamiliar_error"):
                return {"ok": False, "error": mode[0]}
            return answer

        core.handle = handle
        try:
            for failure in ("success", "unsupported_tool", "other_store", "not_started",
                            "closed", "panic", "unfamiliar_error"):
                mode[0] = failure
                text = f"core write routing {failure}"
                answer = self.rpc("tools/call", {"name": "brain_remember", "arguments": {
                    "content": text}})["result"]
                uncertain = failure in ("closed", "panic", "unfamiliar_error")
                self.assertEqual(answer.get("isError", False), uncertain)
                if uncertain:
                    self.assertIn("unknown", answer["content"][0]["text"])
                with sqlite3.connect(self.home / "brain.sqlite") as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM local_brain_memories "
                                                "WHERE content=?", (text,)).fetchone()[0], 1)
            self.assertEqual(len(calls), 7)
            # A different write tool always remains with Python.
            self.rpc("tools/call", {"name": "brain_index", "arguments": {}})
            self.assertEqual(len(calls), 7)
        finally:
            core.listener.close()
            info.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
