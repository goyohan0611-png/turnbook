"""Stage 3 capture parity; only test sources and generated scratch transcripts are read.

Run after `sh native/core/build-local.sh build --release --bins --examples`.
The JSONL driver loads no model and opens no user home. Python is the reference.
"""

from pathlib import Path
from unittest import mock
import ast
import copy
import importlib
import json
import os
import random
import string
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HOME = Path(tempfile.mkdtemp(prefix="rust-capture-check-"))
MODEL_CACHE = os.environ.get("HF_HOME") or str(Path.home() / ".cache/huggingface")
os.environ.update(
    TURNBOOK_HOME=str(HOME),
    TURNBOOK_CONFIG=str(HOME / "config.json"),
    TURNBOOK_DB=str(HOME / "brain.sqlite"),
    HF_HOME=MODEL_CACHE,
    HOME=str(HOME),
    USERPROFILE=str(HOME),
    APPDATA=str(HOME / "AppData/Roaming"),
    LOCALAPPDATA=str(HOME / "AppData/Local"),
)
from turnbook.conversation_memory import _redact  # noqa: E402
from turnbook.privacy import strip_private  # noqa: E402

EXE = (
    ROOT / "native/core/target/release/examples" / ("capture.exe" if os.name == "nt" else "capture")
)


class Native:
    def __init__(self):
        env = {
            **os.environ,
            "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
        }
        self.process = subprocess.Popen(
            [str(EXE)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf8",
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )

    def ask(self, **request):
        self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        assert line, f"native driver exited: {self.process.poll()}"
        answer = json.loads(line)
        if request.get("op") == "capture":
            if answer.get("unsupported"):
                raise RuntimeError("unsupported_capture")
            return {"plan": answer}
        return answer

    def close(self):
        self.process.stdin.close()
        assert self.process.wait(10) == 0


def corpus():
    # Fixtures live inline in the tests, rather than in tests/fixtures. Every string
    # literal is included, including dictionary keys, docstrings, and Korean text.
    texts = set()
    for path in (ROOT / "tests").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        texts.update(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and not any(0xD800 <= ord(c) <= 0xDFFF for c in n.value)
        )
    rng = random.Random(20261105)
    keys = [
        "sk-ant-" + "a" * 20,
        "sk-proj-" + "b" * 30,
        "key_" + "c" * 12,
        "dop_v1_" + "ab" * 32,
        "glpat-" + "a" * 22,
        "npm_" + "x" * 36,
        "hf_" + "a" * 32,
        "github_pat_" + "a" * 42,
        "AKIA" + "B" * 16,
        "AIza" + "x" * 35,
        "xoxb-1234567890-abc",
        "sk_live_" + "a" * 20,
        "eyJabcdefghijk.eyJlmnopqrst.xyz12345678",
        "4111 1111 1111 1111",
        "900101-1234567",
        "postgres://name:pw@host/db",
        "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----",
    ]
    for _ in range(500):
        keys.append(
            "".join(
                rng.choices(string.ascii_letters + string.digits + "_-", k=rng.randrange(18, 90))
            )
        )
    for value in keys:
        texts.add("한국어 열쇠 " + value + " 끝")
        for name in ("password", "TOKEN", "client_secret", "api-key", "비밀번호", "암호"):
            for quote in ("", "'", '"'):
                texts.add(f"  {name}: {quote}{value}{quote}  \n")
    for a in ("", "공개", "word ", "`<private>`", "```\n<private>\n```", "\n"):
        for b in (
            "<private>숨김</private>",
            "<PRIVATE >중첩<private>더</private>",
            "</private>",
            "<private>미완성",
            "`<private>`",
            "```<private>```",
            "",
        ):
            texts.add(a + b + "남음")
    texts.update(
        (
            'token: "[REDACTED][REDACTED]"',
            "<private>one</private><private>two</private>",
            "safe <private>one<private>two</private>end",
            "use `<private>` as code",
            "```python\n<private>mention</private>\n``` kept",
            "password: str",
            'PASSWORD: "escaped\\" value"',
            "내 비밀번호가 1234야",
            "<environment_context>x</environment_context> user",
            "# AGENTS.md instructions\n<INSTRUCTIONS>rules</INSTRUCTIONS> hi",
        )
    )
    for letter in ("i", "I", "İ", "ı"):
        for space in ("", " ", "\t", "\x1c", "\x1f", "\u0085", "\u2003"):
            texts.add(f"앞<pr{letter}vate{space}>숨김</private>뒤")
    return sorted(texts)


def masking(native):
    checks, fallback = 0, 0
    for value in corpus():
        assert native.ask(op="private", text=value)["text"] == strip_private(value), repr(value)
        for mask in (False, True):
            for preserve in (False, True):
                with mock.patch("turnbook.conversation_memory.masking_on", return_value=mask):
                    expected = _redact(value, preserve_source=preserve)
                answer = native.ask(text=value, mask=mask, preserve_source=preserve)
                assert not answer.get("unsupported"), (
                    "native masking must cover Unicode", repr(value)
                )
                actual = answer["text"], answer["redaction_count"]
                assert actual == expected, (repr(value), mask, preserve, expected, actual)
                checks += 1
    print(
        f"masking: {checks} byte-equal text/count pairs; {fallback} explicit Unicode fallbacks",
        flush=True,
    )


def rows(db):
    """All turn columns, FTS external contents, shadows and the actual token index."""
    result = {}
    for (name,) in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND (name='conversation_turns' "
        "OR name LIKE 'conversation_turns_fts%') ORDER BY name"
    ):
        columns = "rowid,*" if name == "conversation_turns_fts" else "*"
        result[name] = sorted(map(tuple, db.execute(f'SELECT {columns} FROM "{name}"')), key=repr)
    db.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.capture_vocab USING "
        "fts5vocab(main,conversation_turns_fts,instance)"
    )
    result["fts_tokens"] = list(
        map(tuple, db.execute("SELECT * FROM capture_vocab ORDER BY term,doc,col,offset"))
    )
    return result


def readers(native):
    from turnbook import conversation_memory as cm
    from turnbook.native_capture import scan

    original = cm.CodexConversationCapture._scan_python
    original_blocks, original_message = (
        cm.AUTOMATIC_BLOCKS,
        cm.ClaudeCodeConversationCapture._message,
    )
    counts, compared_rows, historical = {}, 0, 0

    def compare(capture):
        nonlocal compared_rows, historical
        if capture.CLIENT not in {
            "codex",
            "claude-code",
            "claude-cowork",
            "opencode",
            "copilot-cli",
            "cursor",
            "gemini-cli",
        }:
            return original(capture)
        if cm.AUTOMATIC_BLOCKS is not original_blocks or (
            cm.ClaudeCodeConversationCapture._message is not original_message
        ):
            # Two fixtures first simulate the old Python release, then exercise the
            # current cleanup. An old release is deliberately not our native spec.
            historical += 1
            return original(capture)
        with tempfile.TemporaryDirectory(prefix="capture-pair-", dir=HOME) as directory:
            folder = Path(directory)
            clone = copy.copy(capture)
            clone._forget_sessions = copy.deepcopy(getattr(capture, "_forget_sessions", {}))
            if hasattr(capture, "_said_ats"):
                clone._said_ats = copy.deepcopy(capture._said_ats)
            clone.state_path = folder / "cursor.json"
            clone.state_path.write_bytes(capture.state_path.read_bytes())
            with cm.ConversationMemoryStore(folder / "native.sqlite") as store:
                capture.store.db.backup(store.db)
                clone.store, clone.forget = store, clone._forget_here
                published, expected_published = [], []
                publish = capture.publish
                clone.publish = published.append if publish else None

                def observed_publish(turn):
                    expected_published.append(copy.deepcopy(turn))
                    return publish(turn)

                known = capture.now()
                clone.now = lambda: known
                with (
                    mock.patch.object(capture, "now", lambda: known),
                    mock.patch.object(capture, "publish", observed_publish if publish else None),
                ):
                    expected = original(capture)
                actual = scan(clone, native)
                assert actual is not None, (capture.CLIENT, "unexpected native refusal")
                assert actual == expected, (capture.CLIENT, "result", expected, actual)
                assert published == expected_published, (capture.CLIENT, "published turns")
                if capture.CLIENT == "cursor":
                    assert getattr(capture, "_said_ats", {}) == getattr(clone, "_said_ats", {}), (
                        "Cursor per-process timestamp state"
                    )
                expected_rows, actual_rows = rows(capture.store.db), rows(store.db)
                assert actual_rows == expected_rows, (
                    capture.CLIENT,
                    "turn/FTS rows",
                    expected_rows,
                    actual_rows,
                )
                assert json.loads(capture.state_path.read_text(encoding="utf8")) == json.loads(
                    clone.state_path.read_text(encoding="utf8")
                ), (capture.CLIENT, "cursor")
                compared_rows += sum(map(len, expected_rows.values()))
                counts[capture.CLIENT] = counts.get(capture.CLIENT, 0) + 1
                return expected

    sys.path.insert(0, str(ROOT / "tests"))
    modules = [
        importlib.import_module(name)
        for name in (
            "test_conversation_memory",
            "test_automatic_capture",
            "test_private_blocks",
            "test_forget_conversation",
            "test_real_transcripts",
            "test_hooks",
            "test_opencode",
        )
    ]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    with mock.patch.object(cm.CodexConversationCapture, "_scan_python", compare):
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        generated_readers()
    assert result.wasSuccessful(), "existing fixture tests failed"
    assert set(counts) == {
        "codex",
        "claude-code",
        "claude-cowork",
        "opencode",
        "copilot-cli",
        "cursor",
        "gemini-cli",
    }, counts
    print(
        f"readers: {counts}; {compared_rows} complete turn/FTS rows equal; "
        f"{historical} old-release setup scans",
        flush=True,
    )


def generated_readers():
    """Partial baselines, growing/truncated files, compression, replay and tombstones."""
    from turnbook import conversation_memory as cm
    from turnbook.forget import erase

    for cls in (
        cm.CodexConversationCapture,
        cm.ClaudeCodeConversationCapture,
        cm.ClaudeCoworkConversationCapture,
        cm.OpenCodeConversationCapture,
        cm.CopilotConversationCapture,
        cm.CursorConversationCapture,
        cm.HookConversationCapture,
    ):
        with tempfile.TemporaryDirectory(prefix="capture-generated-", dir=HOME) as directory:
            root = Path(directory)
            source_dir, workspace = root / "transcripts", root / "workspace"
            source_dir.mkdir()
            workspace.mkdir()
            source = source_dir / "session.jsonl"
            if cls is cm.ClaudeCoworkConversationCapture:
                source = source_dir / "s/.claude/projects/p/session.jsonl"
            elif cls is cm.CopilotConversationCapture:
                source = source_dir / "session/events.jsonl"
            elif cls is cm.CursorConversationCapture:
                source = source_dir / "project/agent-transcripts/session.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            claude = issubclass(cls, cm.ClaudeCodeConversationCapture)

            def record(n, role, text):
                common = {
                    "timestamp": f"2026-11-05T10:{n:02d}:00Z",
                    "ordinal": n,
                    "uuid": f"r{n}",
                    "sessionId": "generated",
                    "cwd": str(workspace),
                }
                if claude:
                    return {**common, "type": role, "message": {"content": text}}
                if cls is cm.CopilotConversationCapture:
                    return {
                        **common,
                        "id": f"r{n}",
                        "type": role + ".message",
                        "data": {"content": text},
                    }
                if cls is cm.CursorConversationCapture:
                    if role == "user":
                        text = (
                            "<timestamp>Sunday, Oct 18, 2026, 2:46 PM (UTC+9)</timestamp>"
                            "\n<user_query>" + text + "</user_query>"
                        )
                    return {
                        "ordinal": n,
                        "role": role,
                        "message": {"content": [{"type": "text", "text": text}]},
                    }
                return {
                    **common,
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": role,
                        "content": [{"type": "input_text", "text": text}],
                    },
                }

            def encoded(value):
                return (json.dumps(value, ensure_ascii=False) + "\n").encode("utf8")

            header = encoded(
                {
                    "type": "session_meta",
                    "sessionId": "generated",
                    "cwd": str(workspace),
                    "payload": {"session_id": "generated", "cwd": str(workspace)},
                }
            )
            partial = encoded(record(1, "user", "기준선 도중 쓰는 말 password=abc1234"))
            source.write_bytes(header + partial[: len(partial) // 2])
            with cm.ConversationMemoryStore(root / "python.sqlite") as store:
                store.start_packing()
                published = []
                args = (
                    ("gemini-cli", source_dir, store)
                    if cls is cm.HookConversationCapture
                    else (source_dir, store)
                )
                capture = cls(
                    *args,
                    state_path=root / "cursor.json",
                    workspace_scopes={str(workspace): "project:generated"},
                    publish=published.append,
                    now=lambda: "2026-11-05T12:00:00",
                )
                capture.initialize_baseline()
                assert not capture.scan()["recorded_turns"]
                with source.open("ab") as out:
                    out.write(partial[len(partial) // 2 :])
                assert capture.scan()["recorded_turns"] == 1
                assert capture.scan()["recorded_turns"] == 0
                with source.open("ab") as out:
                    out.write(b"not-json\n[]\n\xff\n")
                    for n, text in enumerate(
                        (
                            "code `<private>` mention",
                            "앞<private>숨김<private>중첩</private>비공개</private>뒤",
                            "비밀번호는 qwer1234! 이야",
                            "공개문장 " * 100,
                            "<unknown_app>모르는 태그</unknown_app>",
                            "<private>아무것도 안 남음",
                        ),
                        2,
                    ):
                        out.write(encoded(record(n, "user", text)))
                    last = encoded(record(8, "assistant", "last line grows"))
                    out.write(last[:-1])
                capture.scan()
                with source.open("ab") as out:
                    out.write(b"\n")
                assert capture.scan()["recorded_turns"] == 1
                forgotten = store.db.execute(
                    "SELECT turn_id FROM conversation_turns ORDER BY revision LIMIT 1"
                ).fetchone()[0]
                erase(store.path, {"turn_ids": [forgotten]})
                state = json.loads(capture.state_path.read_text(encoding="utf8"))
                state["offsets"] = {key: 0 for key in state["offsets"]}
                capture.state_path.write_text(json.dumps(state), encoding="utf8")
                replay = capture.scan()
                assert any(r["disposition"] == "FORGOTTEN" for r in replay["record_results"])
                assert not store.db.execute(
                    "SELECT 1 FROM conversation_turns WHERE turn_id=?", (forgotten,)
                ).fetchone()
                source.write_bytes(
                    header + encoded(record(9, "user", "파일이 작아진 뒤 추가한 말"))
                )
                assert capture.scan()["recorded_turns"] == 1
                assert not capture.scan()["recorded_turns"]
                assert all("숨김" not in t["content_redacted"] for t in published)
                if cls is cm.CursorConversationCapture:
                    for n, zone in enumerate(
                        ("UTC", "UTC-7:30", "UTC-0:30", "UTC+0:99", "UTC+23:59"), 10
                    ):
                        text = (
                            f"<timestamp>Sunday, Oct 18, 2026, 2:46 PM ({zone})</timestamp>"
                            f"<user_query>시각 조합 {n}</user_query>"
                        )
                        with source.open("ab") as out:
                            out.write(
                                encoded(
                                    {
                                        "role": "user",
                                        "message": {"content": [{"type": "text", "text": text}]},
                                    }
                                )
                            )
                        assert capture.scan()["recorded_turns"] == 1
                    # On restart Python has no in-process timestamp for a reply read first.
                    restarted = cls(
                        source_dir,
                        store,
                        state_path=capture.state_path,
                        now=lambda: "2026-11-05T12:00:00",
                    )
                    with source.open("ab") as out:
                        out.write(
                            encoded(
                                {
                                    "role": "assistant",
                                    "message": {
                                        "content": [{"type": "text", "text": "재시작 뒤 답변"}]
                                    },
                                }
                            )
                        )
                    assert restarted.scan()["recorded_turns"] == 1
    print("generated readers: partial/growing/truncated/packed/replayed/forgotten PASS", flush=True)


def endpoint():
    """Exercise the shipped authenticated op, core switch, and dead-core fallback."""
    from turnbook import core
    from turnbook.brain_service import Client
    from turnbook.conversation_memory import CodexConversationCapture, ConversationMemoryStore
    from turnbook.local_embedder import LocalEmbedder

    with tempfile.TemporaryDirectory(prefix="capture-endpoint-", dir=HOME) as directory:
        root = Path(directory)
        (root / "config.json").write_text('{"core":true,"librarian":false}', encoding="utf8")
        source = root / "transcripts"
        source.mkdir()
        path = source / "fixture.jsonl"
        path.write_text(
            json.dumps(
                {
                    "type": "response_item",
                    "ordinal": 1,
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": "endpoint 비교 password=abc1234 <private>빼기</private>",
                    },
                }
            )
            + "\n",
            encoding="utf8",
        )
        env = {
            "TURNBOOK_HOME": str(root),
            "TURNBOOK_CONFIG": str(root / "config.json"),
            "TURNBOOK_NATIVE_DIR": str(ROOT / "native/core/target/release"),
            "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
        }
        with (
            mock.patch.dict(os.environ, env),
            ConversationMemoryStore(root / "python.sqlite") as py,
            ConversationMemoryStore(root / "native.sqlite") as rs,
        ):
            live = core.start(rs.path)
            assert live is not None, "real capture core failed to start"
            try:
                args = {"now": lambda: "2026-11-05T12:00:00"}
                reference = CodexConversationCapture(
                    source, py, state_path=root / "py.json", **args
                )
                capture = CodexConversationCapture(source, rs, state_path=root / "rs.json", **args)
                reference._write_state({})
                capture._write_state({})
                expected = reference._scan_python()
                with (
                    mock.patch.object(LocalEmbedder, "CORE", live),
                    mock.patch.object(
                        capture, "_scan_python", side_effect=AssertionError("fallback")
                    ),
                ):
                    assert capture.scan() == expected
                assert rows(py.db) == rows(rs.db), "authenticated capture rows differ"
                client = Client(path=live.info)
                try:
                    refused = client.ask(
                        op="capture", db=str(py.path), client="codex", path=str(path)
                    )
                    assert refused["error"] == "other_store", refused
                finally:
                    client.close()
            finally:
                live.process.stdin.close()
                live.process.wait(10)
            with path.open("a", encoding="utf8") as out:
                out.write(
                    json.dumps(
                        {
                            "type": "response_item",
                            "ordinal": 2,
                            "payload": {
                                "type": "message",
                                "role": "user",
                                "content": "core down fallback",
                            },
                        }
                    )
                    + "\n"
                )
            with mock.patch.object(LocalEmbedder, "CORE", live):
                assert capture.scan()["recorded_turns"] == 1
    print(
        "core endpoint: authenticated reader/core switch/other-store/dead-core fallback PASS",
        flush=True,
    )


def main():
    if os.name == "nt":
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    native = Native()
    try:
        masking(native)
        readers(native)
        endpoint()
    finally:
        native.close()
    print("capture parity: PASS", flush=True)


if __name__ == "__main__":
    main()
