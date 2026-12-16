"""The brain's JSON endpoint: what a native front (docs/design/rust.md, stage 1) asks the capture
service, in a language any client speaks.

The capture service opens it at start, before any model loads: database-only tools work at once,
search by meaning once the embedder is lent. It answers on 127.0.0.1 only. The port and a random
token are in ~/.turnbook/brain.json (user-only, as embedder.json). Each side proves it knows the
token without sending it (HMAC over the other side's nonce, a different tag per direction), so a
stale port taken over by another listener learns nothing, and a client that is not the user's
never gets a request in.

One JSON object per line, both ways, at most MAX_LINE bytes, each line within READ_WAIT:
  {"id", "op": "meta",    "db", "captured"}        -> instructions and the tools (live text)
  {"id", "op": "tool",    "db", "name", "args"}    -> the MCP CallToolResult, as the SDK makes it
  {"id", "op": "context", "db", "message"}         -> the per-message hook's packet (text)
  {"id", "op": "rules", "db"?}                     -> the user's rules (text, may be empty)
  {"id", "op": "session", "event"}                 -> the SessionStart packet (text)
Tools run through the server build_server registers (its validation, its results): no second
implementation. A write is never run twice: a repeated id gets the first answer, and when
MAX_WRITES are running a new one is refused before it starts ("not_started").
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import hashlib
import hmac
import json
import os
import secrets
import socket
import threading

PROTOCOL = 1
MAX_LINE = 4 * 2**20
READ_WAIT = 10.0
MAX_CONNECTIONS = 16
MAX_WRITES = 4
REMEMBERED = 512          # answered ids kept: a front retrying after a lost reply gets them back


def file() -> Path:
    from turnbook.paths import turnbook_home
    return turnbook_home() / "brain.json"


def proof(token: bytes, tag: str, nonce: str) -> str:
    return hmac.new(token, (tag + nonce).encode("ascii"), hashlib.sha256).hexdigest()


class BrainService:
    def __init__(self, default_db, embedder=None, context=None):
        self.default_db = Path(default_db)
        self.embedder = embedder              # the capture service's, lent once it loads
        self.context = context                # the service's warm packet maker, when it has one
        self.token = secrets.token_bytes(32)
        self._servers = {}
        self._build = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self._writes = threading.BoundedSemaphore(MAX_WRITES)
        self._answered = OrderedDict()
        self._running = set()
        self._ids = threading.Lock()
        self.listener = None

    # -- serving ------------------------------------------------------------------------------
    def start(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(MAX_CONNECTIONS)
        from turnbook import __version__
        path = file()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                       encoding="utf-8") as handle:
            handle.write(json.dumps({"port": self.listener.getsockname()[1],
                                     "token": self.token.hex(), "pid": os.getpid(),
                                     "protocol": PROTOCOL, "version": __version__}))
        os.replace(temporary, path)
        threading.Thread(target=self._accept, name="brain-service", daemon=True).start()
        # the tools a front shows, built and written now (5 s of SDK import), not on a question
        threading.Thread(target=self.refresh, args=(self.REFRESH,), name="brain-meta",
                         daemon=True).start()
        return self

    REFRESH = 60.0        # a rule saved through another server (the Python one) shows this soon

    def refresh(self, every=None):
        while True:
            try:
                self.meta({})
                for key in list(self._servers):
                    if key != str(self.default_db):
                        self.meta({"db": key})
            except Exception:
                pass
            if every is None:
                return
            import time
            time.sleep(every)

    def _accept(self):
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            if not self._slots.acquire(blocking=False):       # full: no thread for it
                conn.close()
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            conn.settimeout(READ_WAIT)
            reader = conn.makefile("rb")

            def read():
                line = reader.readline(MAX_LINE + 1)
                if not line or len(line) > MAX_LINE or not line.endswith(b"\n"):
                    raise ConnectionError("closed, too long or cut")
                return json.loads(line)

            def send(obj):
                conn.sendall(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")
            mine = secrets.token_hex(16)
            send({"protocol": PROTOCOL, "nonce": mine})
            hello = read()
            if not hmac.compare_digest(str(hello.get("auth", "")),
                                       proof(self.token, "client", mine)):
                return
            send({"auth": proof(self.token, "server", str(hello.get("nonce", "")))})
            while True:
                send(self.handle(read()))
        except Exception:                 # a client gone, a bad line, a timeout: this one ends
            pass
        finally:
            try:
                conn.close()
            finally:
                self._slots.release()

    # -- requests -----------------------------------------------------------------------------
    def handle(self, request: dict) -> dict:
        rid = request.get("id")
        op = request.get("op")
        try:
            if op == "capture_sharing":
                callback = getattr(self, "capture_companion", None)
                if callback is None:
                    return {"id": rid, "ok": False, "error": "capture_companion_unavailable"}
                return {**callback(request), "id": rid, "ok": True}
            if op == "meta":
                return {"id": rid, "ok": True, **self.meta(request)}
            if op == "tool":
                return self.tool(request)
            if op == "write_support":
                # Stage 2: the core owns the durable local write; this process still owns
                # asynchronous indexing and the fronts' cached schema/rules snapshots.
                return {"id": rid, "ok": True, "write_maintenance": 1}
            if op == "write_maintenance":
                from turnbook.mcp_server import index_in_background
                db = self.database(request)
                if request.get("name") == "brain_remember":
                    index_in_background(db)
                threading.Thread(target=self.meta, args=({"db": str(db)},), daemon=True).start()
                return {"id": rid, "ok": True}
            if op == "context":
                return {"id": rid, "ok": True, "text": self.packet(request)}
            if op == "rules":           # OpenCode drops a server's instructions
                from turnbook.mcp_server import user_rules
                return {"id": rid, "ok": True, "text": user_rules(self.database(request))}
            if op == "session":
                from turnbook.hook import left_off
                return {"id": rid, "ok": True, "text": left_off(request.get("event") or {},
                                                                self.database(request))}
            return {"id": rid, "ok": False, "error": "unknown_op"}
        except Exception as error:
            return {"id": rid, "ok": False, "error": type(error).__name__}

    def lend(self, embedder, context=None):
        """The model is loaded: searches by meaning use this one copy from now on."""
        from turnbook import mcp_server
        with self._build:
            self.embedder, self.context = embedder, context
            for key in self._servers:
                mcp_server._EMBEDDER[key] = embedder

    def database(self, request) -> Path:
        db = request.get("db")
        return Path(db).expanduser() if db else self.default_db

    def server(self, db: Path):
        with self._build:
            key = str(db)
            if key not in self._servers:
                from turnbook import mcp_server
                if self.embedder is not None:       # the service's model, not a second copy
                    mcp_server._EMBEDDER.setdefault(key, self.embedder)
                self._servers[key] = mcp_server.build_server(db)
            return self._servers[key]

    def meta(self, request) -> dict:
        """Instructions and tools as a front shows them, with the rules saved now (the server
        built once carries the rules of its start: they are put in fresh here). Written to
        brain-meta.json too, for a front that starts before this service answers."""
        db = self.database(request)
        both = {"captured": snapshot(self.server(db), db, True),
                "proactive": snapshot(self.server(db), db, False)}
        try:                    # by database: a front on another store gets that store's rules
            from turnbook.paths import turnbook_home
            target = turnbook_home() / "brain-meta.json"
            with self._build:
                try:
                    cached = json.loads(target.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cached = {}
                cached = {k: v for k, v in cached.items() if k.startswith("db:")}
                cached["db:" + str(db.resolve())] = both
                if db == self.default_db:
                    cached["db:"] = both                    # a front with no TURNBOOK_DB
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
                os.replace(temporary, target)
        except OSError:
            pass
        return {"protocol": PROTOCOL,
                **both["captured" if request.get("captured") else "proactive"]}

    def tool(self, request) -> dict:
        import asyncio
        rid, name = request.get("id"), request.get("name")
        with self._ids:         # checked and reserved together: two lines, one id, one run
            if rid is not None and rid in self._answered:
                return self._answered[rid]                  # a lost reply, asked again
            if rid is not None and rid in self._running:
                return {"id": rid, "ok": False, "error": "in_progress"}
            if rid is not None:
                self._running.add(rid)
        writes = False
        try:
            server = self.server(self.database(request))
            known = server._tool_manager.get_tool(name)
            writes = known is not None and not (known.annotations and
                                                known.annotations.read_only_hint)
        except Exception:
            with self._ids:
                self._running.discard(rid)
            raise
        if writes and not self._writes.acquire(blocking=False):
            with self._ids:
                self._running.discard(rid)
            return {"id": rid, "ok": False, "error": "not_started"}   # busy: safe to retry
        answer = None
        try:
            from mcp.server.mcpserver.exceptions import ToolError
            try:
                result = asyncio.run(server.call_tool(name, request.get("args") or {}))
                body = result.model_dump(mode="json", by_alias=True, exclude_none=True)
            except ToolError as error:                      # unknown tool, bad arguments
                body = {"content": [{"type": "text", "text": str(error)}], "isError": True}
            answer = {"id": rid, "ok": True, "result": body}
        finally:
            if writes:
                self._writes.release()
            with self._ids:       # the answer kept before the reservation goes: no gap
                if rid is not None and answer is not None:
                    self._answered[rid] = answer
                    while len(self._answered) > REMEMBERED:
                        self._answered.popitem(last=False)
                self._running.discard(rid)
        if name in ("brain_remember", "brain_forget"):   # a rule saved or gone: fronts' copy
            threading.Thread(target=self.refresh, daemon=True).start()
        return answer

    def packet(self, request) -> str:
        from turnbook import librarian
        from turnbook.inject import SERVICE_WAIT
        if self.embedder is None:         # still loading: nothing rather than a second model
            return ""
        librarian.answer_by(SERVICE_WAIT)
        try:
            # the warm packet builder serves its own store, named or not
            if (self.context is not None
                    and self.database(request).resolve() == self.default_db.resolve()):
                return self.context(str(request.get("message", ""))) or ""
            from turnbook.inject import context
            return context(str(request.get("message", "")), database=self.database(request),
                           embedder=self.embedder) or ""
        finally:
            librarian._request.until = None


def snapshot(server, db, captured: bool) -> dict:
    """The instructions and tool list for one kind of app, the rules of `db` as they are now."""
    import asyncio

    from turnbook.mcp_server import RULES, instructions, user_rules
    rules = user_rules(db) if db else ""
    tools = []
    for tool in asyncio.run(server.list_tools()):
        entry = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        if entry.get("name") in ("brain_context", "brain_work_status"):
            base = entry.get("description", "").split("\n" + RULES)[0].rstrip()
            entry["description"] = base + ("\n" + rules if rules else "")
        tools.append(entry)
    return {"instructions": instructions(captured, db), "tools": tools}


def dump(path) -> None:
    """The schemas a native front carries built in: from an empty memory in a throwaway home,
    so no rule of the machine that builds it goes into the binary."""
    import tempfile
    with tempfile.TemporaryDirectory() as home:
        os.environ["TURNBOOK_HOME"] = home
        from turnbook import mcp_server
        from turnbook.mcp_server import build_server
        mcp_server.other_agents = lambda: ""     # the CLIs of the build PC are not the user's
        db = Path(home) / "brain.sqlite"
        server = build_server(db)
        Path(path).write_text(json.dumps({"captured": snapshot(server, None, True),
                                          "proactive": snapshot(server, None, False)},
                                         ensure_ascii=False, indent=1), encoding="utf-8")


class Client:
    """A Python client of the endpoint (tests and tools; the Rust fronts speak the same)."""

    def __init__(self, timeout=30.0, path=None):
        """`path`: another endpoint's file with the same handshake (core.json: the Rust core)."""
        info = json.loads(Path(path or file()).read_text(encoding="utf-8"))
        self.token = bytes.fromhex(info["token"])
        self.sock = socket.create_connection(("127.0.0.1", info["port"]), timeout=timeout)
        self.reader = self.sock.makefile("rb")
        hello = self._read()
        mine = secrets.token_hex(16)
        self._send({"auth": proof(self.token, "client", hello["nonce"]), "nonce": mine})
        if not hmac.compare_digest(str(self._read().get("auth", "")),
                                   proof(self.token, "server", mine)):
            raise ConnectionError("not the brain service")

    def _send(self, obj):
        self.sock.sendall(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")

    def _read(self):
        line = self.reader.readline(MAX_LINE + 1)
        if not line:
            raise ConnectionError("closed")
        return json.loads(line)

    def ask(self, **request):
        request.setdefault("id", secrets.token_hex(8))
        self._send(request)
        return self._read()

    def close(self):
        self.sock.close()


if __name__ == "__main__":                 # python -m turnbook.brain_service --dump-tools PATH
    import sys
    if sys.argv[1:2] == ["--dump-tools"] and len(sys.argv) == 3:
        dump(sys.argv[2])
