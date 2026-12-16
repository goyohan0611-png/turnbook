"""DRAFT future gate: same product core_wire auth/router, no model loading.

Requires already-built sharing_folder_service and sharing_folder_races examples. Never builds them.
This source has NOT been executed. Apply/review drafts and get CPU authorization before running.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
import argparse
import csv
import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading

MAX_LINE = 4 << 20


def frame(value, *, ascii_only=False, compact=False):
    options = {"separators": (",", ":")} if compact else {}
    return json.dumps(value, ensure_ascii=ascii_only, **options).encode("utf-8") + b"\n"


class SkipCase(Exception):
    pass


class Live:
    def __init__(self, exe, db, root, *, truncate=False):
        self.db, self.root = db, root
        command = [str(exe), str(db), str(root)]
        if truncate:
            command.append("--truncate-plan-response")
        self.child = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        self.info = json.loads(self.child.stdout.readline())
        assert self.info["model_gate_held"] is True

    def alive(self):
        return self.child.poll() is None

    @contextmanager
    def connection(self, *, wrong_token=False):
        sock = socket.create_connection(("127.0.0.1", self.info["port"]), timeout=5)
        sock.settimeout(5)
        reader = sock.makefile("rb")
        try:
            hello = json.loads(reader.readline(MAX_LINE + 1))
            token = bytes.fromhex(self.info["token"])
            if wrong_token:
                token = b"synthetic wrong token"
            nonce = secrets.token_hex(16)
            proof = hmac.new(token, ("client" + hello["nonce"]).encode(), "sha256").hexdigest()
            sock.sendall(frame({"auth": proof, "nonce": nonce}))
            response = reader.readline(MAX_LINE + 1)
            if wrong_token:
                assert response == b"", "wrong token reached an authenticated route"
            else:
                expected = hmac.new(token, ("server" + nonce).encode(), "sha256").hexdigest()
                assert hmac.compare_digest(json.loads(response)["auth"], expected)
            yield sock, reader
        finally:
            reader.close()
            sock.close()

    def raw(self, request_bytes, *, rejected=False, sent=None, eof=False):
        with self.connection() as (sock, reader):
            try:
                sock.sendall(request_bytes)
                if sent is not None:
                    sent.set()
                if eof:
                    sock.shutdown(socket.SHUT_WR)
                reply = reader.readline(MAX_LINE + 1)
            except (BrokenPipeError, ConnectionResetError):
                if not rejected:
                    raise
                return b""
            if rejected:
                assert reply == b"", "oversized/torn inbound frame was dispatched"
            else:
                assert reply and reply.endswith(b"\n") and len(reply) <= MAX_LINE
            return reply

    def ask(self, **request):
        request.setdefault("id", secrets.token_hex(8))
        return json.loads(self.raw(frame(request)))

    def request(self, op="sharing_folder_support", **extra):
        return {"id": "fixture", "op": op, "db": str(self.db), "root": str(self.root), **extra}

    def release(self):
        self.child.stdin.write("release\n")
        self.child.stdin.flush()

    def close(self):
        if self.child.poll() is None:
            self.child.stdin.write("quit\n")
            self.child.stdin.flush()
        self.child.stdin.close()
        assert self.child.wait(timeout=15) == 0
        self.child.stdout.close()


def records(root):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def scope_and_auth(live, work):
    with live.connection(wrong_token=True):
        pass
    for field in ("db", "root"):
        other = work / ("other.sqlite" if field == "db" else "other-root")
        if field == "db":
            other.touch()
        else:
            other.mkdir()
        reply = live.ask(**live.request(**{field: str(other)}))
        assert reply["ok"] is False and "plan" not in reply
        assert reply["error"] == ("other_store" if field == "db" else "other_folder")
    for source in (
        "../outside.jsonl",
        "/outside.jsonl",
        "C:\\outside.jsonl",
        "a.jsonl:stream",
        "config.json",
    ):
        reply = live.ask(
            **live.request(
                "sharing_folder_plan",
                batch_bytes=8 << 20,
                mark_bytes=4096,
                files=[{"source": source, "offset": 0, "mark": None}],
            )
        )
        assert reply["ok"] is False and "plan" not in reply, source


def exact_inbound(live, *, native_disabled=False):
    for ascii_only in (False, True):
        for target in (MAX_LINE - 1, MAX_LINE, MAX_LINE + 1):
            request = live.request(id='é\\"\n\u2028-id', pad="")
            missing = target - len(frame(request, ascii_only=ascii_only))
            assert missing >= 0
            request["pad"] = "x" * missing
            raw = frame(request, ascii_only=ascii_only)
            assert len(raw) == target
            reply = live.raw(raw, rejected=target > MAX_LINE)
            if target <= MAX_LINE:
                parsed = json.loads(reply)
                assert parsed["id"] == request["id"] and parsed["ok"] is (not native_disabled)
                if native_disabled:
                    assert (
                        parsed["error"] == "sharing_read_scope_unavailable" and "plan" not in parsed
                    )
    # Not an LF-delimited frame even if JSON itself is valid. EOF ends the deterministic wait.
    live.raw(frame(live.request())[:-1], rejected=True, eof=True)
    # A legal inbound frame can devote almost everything to its id and lack authority fields.
    # Even the error must fit; an uncarryable id becomes a whole null-id refusal, never a prefix.
    bad = {"id": "", "op": "sharing_folder_support"}
    bad["id"] = "x" * (MAX_LINE - len(frame(bad)))
    assert len(frame(bad)) == MAX_LINE
    response = live.raw(frame(bad))
    assert len(response) <= MAX_LINE and json.loads(response)["ok"] is False


def exact_outbound(live):
    size = ((MAX_LINE - 4096) // 4) * 2
    raw = b"a\n" * (size // 2)
    (live.root / "log/a.jsonl").write_bytes(raw)
    for target in (MAX_LINE - 1, MAX_LINE, MAX_LINE + 1):
        identifier = 'é\\"\n-id'
        expected = {
            "id": identifier,
            "ok": True,
            "plan": {
                "chunks": [
                    {
                        "source": "a.jsonl",
                        "raw_hex": raw.hex(),
                        "end": len(raw),
                        "mark": hashlib.sha256(raw[-4096:]).hexdigest(),
                    }
                ],
                "more": False,
            },
        }
        identifier += "x" * (target - len(frame(expected, compact=True)))
        expected["id"] = identifier
        assert len(frame(expected, compact=True)) == target
        request = live.request(
            "sharing_folder_plan",
            id=identifier,
            batch_bytes=8 << 20,
            mark_bytes=4096,
            files=[{"source": "a.jsonl", "offset": 0, "mark": None}],
        )
        assert len(frame(request)) < MAX_LINE
        received = live.raw(frame(request))
        reply = json.loads(received)
        if target <= MAX_LINE:
            assert len(received) == target and reply == expected
        else:
            assert reply["error"] == "response_too_large" and "plan" not in reply
    # Restore a small file for subsequent cases; never reduce the planner's batch budget.
    (live.root / "log/a.jsonl").write_bytes(b"a\n")


def mutex_independence(live, *, native_disabled=False):
    sent = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(live.raw, frame({"id": "normal", "op": "fixture-normal"}), sent=sent)
        assert sent.wait(timeout=5), "normal request was not sent"
        try:
            # The fixture advertised only after owning the normal/model gate. The SAME shared
            # router must return this plan without ever invoking the guarded normal callback.
            answer = live.ask(
                **live.request(
                    "sharing_folder_plan",
                    batch_bytes=8 << 20,
                    mark_bytes=4096,
                    files=[{"source": "a.jsonl", "offset": 0, "mark": None}],
                )
            )
            assert answer["ok"] is (not native_disabled)
            if native_disabled:
                assert answer["error"] == "sharing_read_scope_unavailable" and "plan" not in answer
            assert not future.done(), "normal route escaped its held mutex"
        finally:
            live.release()
        assert json.loads(future.result(timeout=5))["normal_gate_entered"] is True


def data_version_live(live, adapter):
    with closing(sqlite3.connect(live.db)) as db, db:
        db.execute(
            "CREATE TABLE brain_log_cursor(source TEXT PRIMARY KEY,offset INTEGER,mark TEXT)"
        )
        db.execute("INSERT INTO brain_log_cursor VALUES('a.jsonl',0,NULL)")
    from types import SimpleNamespace
    from unittest import mock

    original = mock.Mock(return_value=(["fresh original after rival commit"], [], False))
    sharing = SimpleNamespace(
        BATCH_BYTES=8 << 20,
        MARK_BYTES=4096,
        _opener=lambda _: mock.Mock(),
        _marker=lambda _: live.root / "sealed.json",
        _line_key=lambda _: None,
        _config=lambda: {"core": True},
        _folder_id=lambda _: str(live.root),
        _save=mock.Mock(),
        _new_lines_python=original,
    )

    class CommitAfterWireReply:
        def alive(self):
            return live.alive()

        def ask(self, **request):
            reply = live.ask(**request)
            if request["op"] == "sharing_folder_plan":
                errors = []

                def commit():
                    try:
                        with closing(sqlite3.connect(live.db)) as rival, rival:
                            rival.execute(
                                "UPDATE brain_log_cursor SET offset=2 WHERE source='a.jsonl'"
                            )
                    except Exception as error:
                        errors.append(error)

                thread = threading.Thread(target=commit)
                thread.start()
                thread.join(timeout=5)
                assert not thread.is_alive() and not errors
            return reply

    with closing(sqlite3.connect(live.db)) as db, db:
        result = adapter.new_folder_lines(db, live.root, sharing, native=CommitAfterWireReply())
        assert result == (["fresh original after rival commit"], [], False)
        original.assert_called_once_with(db, live.root)
        assert db.execute("SELECT offset FROM brain_log_cursor").fetchone() == (2,)


@contextmanager
def unreadable(path):
    """Deny only a newly-created throwaway file, restore on all paths; never real app ACLs."""
    mode = path.stat().st_mode
    if os.name != "nt":
        if os.geteuid() == 0:
            raise SkipCase("effective uid 0 can bypass POSIX read bits; denial is not testable")
        try:
            path.chmod(0)
            try:
                path.read_bytes()
            except PermissionError:
                pass
            else:
                raise SkipCase("process can bypass mode 000 (capability/ACL); denial not testable")
            yield
        finally:
            path.chmod(mode)
        return
    whoami, icacls = shutil.which("whoami"), shutil.which("icacls")
    if not whoami or not icacls:
        raise SkipCase("Windows whoami/icacls unavailable for fixture-local ACL")
    identity = subprocess.run(
        [whoami, "/user", "/fo", "csv", "/nh"], check=True, capture_output=True, text=True
    )
    sid = next(csv.reader(identity.stdout.splitlines()))[1]
    if not sid.startswith("S-1-") or any(c not in "S-0123456789" for c in sid):
        raise AssertionError("unexpected Windows SID shape")
    try:
        setup = subprocess.run(
            [icacls, str(path), "/deny", "*" + sid + ":(R)"], capture_output=True
        )
        if setup.returncode:
            raise SkipCase(f"OS refused fixture ACL setup, icacls exit {setup.returncode}")
        try:
            path.read_bytes()
        except PermissionError:
            pass
        else:
            raise SkipCase("Windows token bypasses the fixture deny ACL; denial not testable")
        yield
    finally:
        cleanup = subprocess.run([icacls, str(path), "/remove:d", "*" + sid], capture_output=True)
        assert cleanup.returncode == 0, "fixture ACL restoration failed"


def permissions(live):
    path = live.root / "log/a.jsonl"
    with unreadable(path):
        reply = live.ask(
            **live.request(
                "sharing_folder_plan",
                batch_bytes=8 << 20,
                mark_bytes=4096,
                files=[{"source": path.name, "offset": 0, "mark": None}],
            )
        )
        assert reply["error"] == "reference_io_required" and "plan" not in reply


def parent_link_scope(exe, db, work):
    root, outside = work / "linked-root", work / "outside-log"
    root.mkdir()
    outside.mkdir()
    (outside / "a.jsonl").write_bytes(b"synthetic outside authorized log\n")
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(outside), str(root / "log"))
        else:
            os.symlink(outside, root / "log", target_is_directory=True)
    except OSError as error:
        if error.errno in (1, 13, 95) or getattr(error, "winerror", None) in (5, 1314):
            raise SkipCase(
                f"OS refused fixture directory link: {type(error).__name__}/{error.errno}"
            )
        raise
    live = Live(exe, db, root)
    try:
        reply = live.ask(**live.request())
        assert reply["error"] == "sharing_read_scope_unavailable" and "plan" not in reply
    finally:
        live.close()


def partial_reply_full_fallback(exe, db, root, adapter):
    from types import SimpleNamespace
    from unittest import mock

    live = Live(exe, db, root, truncate=True)
    opener = mock.Mock(side_effect=lambda value: value)
    original = mock.Mock(return_value=(["whole original batch after EOF"], [], False))
    sharing = SimpleNamespace(
        BATCH_BYTES=8 << 20,
        MARK_BYTES=4096,
        _opener=lambda _: opener,
        _marker=lambda _: root / "sealed.json",
        _line_key=lambda _: None,
        _config=lambda: {"core": True},
        _folder_id=lambda _: str(root),
        _save=mock.Mock(),
        _new_lines_python=original,
    )
    try:
        with closing(sqlite3.connect(db)) as connection, connection:
            before = list(connection.execute("SELECT * FROM brain_log_cursor"))
            result = adapter.new_folder_lines(connection, root, sharing, native=live)
            assert result == (["whole original batch after EOF"], [], False)
            original.assert_called_once_with(connection, root)
            opener.assert_not_called()
            assert list(connection.execute("SELECT * FROM brain_log_cursor")) == before
    finally:
        live.close()


def windows_policy_fallback(live, adapter):
    """Real auth/router refusal; full adapter fallback, not candidate native parity."""
    from types import SimpleNamespace
    from unittest import mock

    assert live.info["native_disabled_reason"] == "windows_atomic_scope_unproven"
    with live.connection(wrong_token=True):
        pass
    for op in ("sharing_folder_support", "sharing_folder_plan"):
        answer = live.ask(
            **live.request(
                op,
                batch_bytes=8 << 20,
                mark_bytes=4096,
                files=[{"source": "a.jsonl", "offset": 0, "mark": None}],
            )
        )
        assert answer["ok"] is False and answer["error"] == "sharing_read_scope_unavailable"
        assert "plan" not in answer
    with closing(sqlite3.connect(live.db)) as db, db:
        db.execute(
            "CREATE TABLE brain_log_cursor(source TEXT PRIMARY KEY,offset INTEGER,mark TEXT)"
        )
        db.execute("INSERT INTO brain_log_cursor VALUES('a.jsonl',0,NULL)")
    calls = []

    class RecordActualWire:
        def alive(self):
            return live.alive()

        def ask(self, **request):
            calls.append(request["op"])
            return live.ask(**request)

    original = mock.Mock(return_value=(["entire Python reference batch"], [], False))
    opener = mock.Mock()
    sharing = SimpleNamespace(
        BATCH_BYTES=8 << 20,
        MARK_BYTES=4096,
        _opener=lambda _: opener,
        _marker=lambda _: live.root / "sealed.json",
        _line_key=lambda _: None,
        _config=lambda: {"core": True},
        _folder_id=lambda _: str(live.root),
        _save=mock.Mock(),
        _new_lines_python=original,
    )
    before = records(live.root)
    with closing(sqlite3.connect(live.db)) as db, db:
        rows = list(db.execute("SELECT * FROM brain_log_cursor"))
        assert adapter.new_folder_lines(db, live.root, sharing, native=RecordActualWire()) == (
            ["entire Python reference batch"],
            [],
            False,
        )
        original.assert_called_once_with(db, live.root)
        opener.assert_not_called()
        assert calls == ["sharing_folder_support"], "disabled capability still sent a plan"
        assert list(db.execute("SELECT * FROM brain_log_cursor")) == rows
    assert records(live.root) == before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--race-exe", required=True, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "pyproject.toml").is_file():
        raise SystemExit("apply/review drafts first; do not execute ignored sources as a gate")
    args.exe, args.race_exe = args.exe.resolve(), args.race_exe.resolve()
    assert args.exe.is_file() and args.race_exe.is_file()
    with tempfile.TemporaryDirectory(prefix="sharing-folder-wire-") as directory:
        work = Path(directory)
        from rust_sharing_folder_check import isolate

        isolate(work)
        sys.path.insert(0, str(repo / "src"))
        from turnbook import sharing_folder

        db, root = work / "fixture.sqlite", work / "shared"
        db.touch()
        (root / "log").mkdir(parents=True)
        (root / "log/a.jsonl").write_bytes(b"a\n")
        before = records(root)
        live = Live(args.exe, db, root)
        results = []

        def run(name, function):
            try:
                function()
            except SkipCase as error:
                results.append({"case": name, "status": "skipped", "reason": str(error)})
            else:
                results.append({"case": name, "status": "tested", "reason": None})

        try:
            disabled = live.info["native_disabled_reason"]
            assert disabled == ("windows_atomic_scope_unproven" if os.name == "nt" else None)
            if disabled:
                run(
                    "windows-live-policy-whole-reference-fallback",
                    lambda: windows_policy_fallback(live, sharing_folder),
                )
                for name in (
                    "shared-positive-authority",
                    "exact-outbound-sharing-frames",
                    "fixture-file-read-permissions",
                    "actual-wire-then-rival-data-version-commit",
                ):
                    results.append(
                        {
                            "case": name,
                            "status": "skipped",
                            "reason": disabled
                            + "; native planner inaccessible; no native parity/ACL/race claim",
                        }
                    )
            else:
                run("shared-auth-and-authority", lambda: scope_and_auth(live, work))
                run("exact-outbound-sharing-frames", lambda: exact_outbound(live))
                run("fixture-file-read-permissions", lambda: permissions(live))
                run(
                    "actual-wire-then-rival-data-version-commit",
                    lambda: data_version_live(live, sharing_folder),
                )
            run("exact-inbound-frames", lambda: exact_inbound(live, native_disabled=bool(disabled)))
            run(
                "early-route-while-normal-mutex-held",
                lambda: mutex_independence(live, native_disabled=bool(disabled)),
            )
            assert records(root) == before, "read-only server changed shared log bytes"
        finally:
            live.close()
        # The rival-commit case left offset=2; reset only this synthetic test DB so the next
        # request has a nonempty actual plan for the shared sender fault to tear.
        with closing(sqlite3.connect(db)) as reset, reset:
            reset.execute("UPDATE brain_log_cursor SET offset=0")
        if disabled:
            for name in (
                "actual-shared-path-partial-reply-entire-fallback",
                "startup-directory-junction-or-symlink",
            ):
                results.append(
                    {
                        "case": name,
                        "status": "skipped",
                        "reason": disabled
                        + "; policy refusal precedes egress and link-specific startup validation",
                    }
                )
        else:
            run(
                "actual-shared-path-partial-reply-entire-fallback",
                lambda: partial_reply_full_fallback(args.exe, db, root, sharing_folder),
            )
            run(
                "startup-directory-junction-or-symlink",
                lambda: parent_link_scope(args.exe, db, work),
            )
        done = subprocess.run(
            [str(args.race_exe)],
            capture_output=True,
            text=True,
            timeout=60,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        assert done.returncode == 0, (done.returncode, done.stderr)
        races = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
        assert len(races) >= (6 if disabled else 12)
        assert all(r["status"] in {"tested", "skipped"} for r in races)
        if disabled:
            required = {
                "windows-production-authority-disabled",
                "windows-leaf-open-reparse-point-rejects-link",
            }
            required.update(
                "windows-volume-file-id-rename-recreate-retain-" + k
                for k in ("root", "log", "leaf")
            )
            assert required <= {r["case"] for r in races}
        assert all(r.get("reason") for r in races if r["status"] == "skipped")
        results.extend(races)
        print(
            json.dumps(
                {
                    "cases": results,
                    "tested": sum(r["status"] == "tested" for r in results),
                    "skipped": sum(r["status"] == "skipped" for r in results),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
