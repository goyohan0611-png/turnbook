"""Compare local writes through BrainService and the running Rust core, on cloned scratch DBs.

Every table (including FTS shadow tables and sqlite_sequence) is compared after each call.
Only generated memory ids, save/work/index timestamps and the two scratch store paths are
mapped. Fingerprints are independently recomputed BEFORE mapping, then recomputed with mapped
ids/times; a bad fingerprint is never ignored. JSON text, packets and SDK text are compared
as bytes after those substitutions. Background indexing is real and awaited on both stores.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
HOME = Path(tempfile.mkdtemp(prefix="rust-write-check-"))
os.environ.update(TURNBOOK_HOME=str(HOME), TURNBOOK_DB=str(HOME / "python.sqlite"))
for key in ("TURNBOOK_FOLDER", "TURNBOOK_CONFIG"):
    os.environ.pop(key, None)
import onnxruntime  # noqa: E402

from turnbook import mcp_server  # noqa: E402
from turnbook.associative_memory import AssociativeMemoryIndex  # noqa: E402
from turnbook.brain_service import BrainService, Client  # noqa: E402
from turnbook.coding_memory import CodingMemoryStore  # noqa: E402
from turnbook.conversation_memory import SECRET_PATTERNS, ConversationMemoryStore  # noqa: E402
from turnbook.local_brain import LocalBrainStore, _canonical_json  # noqa: E402
from turnbook.local_embedder import chosen_model, default_embedder, model_paths  # noqa: E402
from turnbook.work_state import WorkState  # noqa: E402

PYDB, RSDB = HOME / "python.sqlite", HOME / "rust.sqlite"
EXE = (
    ROOT
    / "native/core/target/release"
    / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
)


class FreshClient:
    """The fronts open a fresh authenticated line per call; idle lines expire after 10 s."""

    def __init__(self, path=None):
        self.path = path

    def ask(self, **request):
        client = Client(path=self.path, timeout=60) if self.path else Client(timeout=60)
        try:
            return client.ask(**request)
        finally:
            client.close()

    def close(self):
        pass


def seed():
    # Python creates these stores lazily; native bootstrap creates them eagerly.
    with CodingMemoryStore(PYDB), AssociativeMemoryIndex(PYDB):
        pass
    with LocalBrainStore(PYDB):
        pass
    with WorkState(PYDB):
        pass
    with ConversationMemoryStore(PYDB) as store:
        for i, text in enumerate(
            (
                "삭제후보 여행계획 부산 바다",
                "Delete candidate launch postponed to Friday",
                "owner transcript",
                "compressed forgotten phrase " * 150,
            )
        ):
            store.record(
                dict(
                    turn_id=f"turn-{i}",
                    client="codex",
                    client_session_id="old-owner",
                    scope="global",
                    happened_at="2026-01-01T10:00:00",
                    known_at="2026-01-01T10:00:00",
                    role="user",
                    content_redacted=text,
                    raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    source_path=str(HOME / "transcript.jsonl"),
                    source_ordinal=i,
                    cwd="C:/scratch",
                )
            )
    (HOME / "transcript.jsonl").write_text("{}\n", encoding="utf8")
    old = time.time() - 1000
    os.utime(HOME / "transcript.jsonl", (old, old))
    with sqlite3.connect(PYDB) as db:
        db.execute("CREATE TABLE IF NOT EXISTS forgotten_ids(id TEXT PRIMARY KEY)")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with sqlite3.connect(RSDB) as target:
            db.backup(target)


def digest(v):
    return hashlib.sha256(_canonical_json(v).encode()).hexdigest()


def raw_tables(path):
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        names = [
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ]
        return {
            name: [dict(r) for r in db.execute('SELECT * FROM "' + name + '"')] for name in names
        }


class Compare:
    def __init__(self):
        self.maps = [{str(PYDB): "@store"}, {str(RSDB): "@store"}]
        self.n = 0
        self.rows = 0
        self.native = None

    def bind(self, left, right, label):
        for mapping, value in zip(self.maps, (left, right)):
            if value is not None:
                mapping.setdefault(value, label)

    def norm(self, value, side):
        if isinstance(value, str):
            for raw, mapped in sorted(self.maps[side].items(), key=lambda kv: -len(kv[0])):
                value = value.replace(json.dumps(raw, ensure_ascii=False)[1:-1], mapped)
                value = value.replace(raw, mapped)
            return value
        if isinstance(value, bytes):
            for raw, mapped in sorted(self.maps[side].items(), key=lambda kv: -len(kv[0])):
                value = value.replace(raw.encode(), mapped.encode())
            return value.hex()
        if isinstance(value, dict):
            return {k: self.norm(v, side) for k, v in value.items()}
        if isinstance(value, list):
            return [self.norm(v, side) for v in value]
        return value

    def fingerprints(self, tables, side):
        memories = {m["memory_id"]: m for m in tables.get("local_brain_memories", [])}
        profiles = {p["memory_id"]: p for p in tables.get("local_brain_memory_profiles", [])}
        for mid, row in memories.items():
            normalized = {
                k: row[k]
                for k in (
                    "memory_id",
                    "scope",
                    "memory_type",
                    "title",
                    "content",
                    "effective_at",
                    "known_at",
                    "actor",
                    "supersedes_memory_id",
                )
            }
            normalized.update(
                {k: json.loads(row[k + "_json"]) for k in ("tags", "entities", "provenance")}
            )
            assert row["fingerprint"] == digest(normalized), ("bad memory fingerprint", side, mid)
            self.maps[side][row["fingerprint"]] = digest(self.norm(normalized, side))
        for mid, row in profiles.items():
            profile = {
                k: row[k]
                for k in (
                    "schema_version",
                    "memory_class",
                    "modality",
                    "retention",
                    "importance",
                    "confidence",
                )
            }
            profile.update(
                {k: json.loads(row[k + "_json"]) for k in ("attributes", "related_memory_ids")}
            )
            assert row["fingerprint"] == digest(profile), ("bad profile fingerprint", side, mid)
            self.maps[side][row["fingerprint"]] = digest(self.norm(profile, side))
        for row in tables.get("associative_engrams", []):
            if row["source_kind"] == "LOCAL_MEMORY":
                m = memories[row["source_id"]]
                related = json.loads(
                    profiles.get(row["source_id"], {}).get("related_memory_ids_json", "[]")
                )
                from turnbook.associative_memory import AssociativeMemoryIndex

                related = sorted(set(AssociativeMemoryIndex._source_to_engram(r) for r in related))
                text = m["title"] + "\n" + m["content"]
            else:
                from turnbook.packing import unpack

                turn = next(
                    t for t in tables["conversation_turns"] if t["turn_id"] == row["source_id"]
                )
                text, related = unpack(turn["content_redacted"], turn["content_z"]), []
            normalized = {
                k: row[k]
                for k in (
                    "engram_id",
                    "source_kind",
                    "source_id",
                    "scope",
                    "happened_at",
                    "strength",
                )
            }
            normalized.update(
                text=text.strip(),
                signature=json.loads(row["signature_json"]),
                related_engram_ids=related,
            )
            assert row["fingerprint"] == digest(normalized), (
                "bad engram fingerprint",
                side,
                row["engram_id"],
            )
            self.maps[side][row["fingerprint"]] = digest(self.norm(normalized, side))

    def check(self, expected, actual, label):
        assert mcp_server.wait_for_index(60), "index timeout"
        if self.native is not None:
            until = time.monotonic() + 60
            while self.native.ask(op="maintenance_status").get("busy"):
                assert time.monotonic() < until, "native index timeout"
                time.sleep(.05)
        tables = [raw_tables(PYDB), raw_tables(RSDB)]
        assert tables[0].keys() == tables[1].keys(), (
            "table names",
            tables[0].keys(),
            tables[1].keys(),
        )
        for left, right in zip(*(t.get("local_brain_memories", []) for t in tables)):
            if left["memory_id"].startswith("brain-"):
                self.bind(left["memory_id"], right["memory_id"], f"@memory:{left['revision']}")
            self.bind(left["known_at"], right["known_at"], f"@saved:{left['revision']}")
        for left, right in zip(
            *(
                sorted(t.get("work_items", []), key=lambda r: (r["workspace"], r["task_id"]))
                for t in tables
            )
        ):
            stamp = f"@work:{left['workspace']}:{left['task_id']}:{left['revision']}"
            self.bind(left["updated_at"], right["updated_at"], stamp)
            packets = [json.loads(r["packet"]) for r in (left, right)]
            if "taken_over" in packets[0]:
                self.bind(
                    packets[0]["taken_over"]["at"],
                    packets[1]["taken_over"]["at"],
                    stamp + ":takeover",
                )
        for name in ("associative_edges", "associative_pending_edges"):

            def sort(r):
                return (r["source_engram_id"], r["target_engram_id"], r["relation"])

            for left, right in zip(*(sorted(t.get(name, []), key=sort) for t in tables)):
                self.bind(
                    left["reinforced_at"],
                    right["reinforced_at"],
                    f"@indexed:{self.n}:{left['source_engram_id']}",
                )
        for side, t in enumerate(tables):
            self.fingerprints(t, side)
        normed = [self.norm(t, side) for side, t in enumerate(tables)]
        for name in tables[0]:
            rows = [sorted(t[name], key=lambda r: json.dumps(r, sort_keys=True)) for t in normed]
            if rows[0] != rows[1]:
                (HOME / "table-diff.json").write_text(
                    json.dumps(
                        {"table": name, "python": rows[0], "rust": rows[1]},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf8",
                )
                raise AssertionError(f"{label}: table {name} differs; {HOME / 'table-diff.json'}")
            self.rows += len(rows[0])
        for side, result in enumerate((expected, actual)):
            structured = result.get("structuredContent")
            if structured is not None:
                assert result["content"][0]["text"] == json.dumps(
                    structured, ensure_ascii=False, indent=2
                ), ("SDK text mismatch", side)
        if self.norm(expected, 0) != self.norm(actual, 1):
            (HOME / "result-diff.json").write_text(
                json.dumps({"python": expected, "rust": actual}, ensure_ascii=False, indent=2),
                encoding="utf8",
            )
            raise AssertionError(f"{label}: CallToolResult differs; {HOME / 'result-diff.json'}")
        self.n += 1
        print(f"ok {self.n}: {label} (all {len(tables[0])} tables)", flush=True)


def main():
    # Keep the redaction snapshot honest, including the callable Luhn replacement.
    import re

    patterns = []
    for pattern, replacement in SECRET_PATTERNS:
        p = pattern.pattern
        if pattern.flags & re.DOTALL:
            p = "(?s)" + p
        if pattern.flags & re.IGNORECASE and "(?i)" not in p:
            p = "(?i)" + p
        patterns.append([p, replacement if isinstance(replacement, str) else "LUHN"])
    assert patterns == json.loads(
        (ROOT / "native/core/src/secret_patterns.json").read_text(encoding="utf8")
    )
    seed()
    embedder = default_embedder(PYDB)
    service = BrainService(PYDB, embedder=embedder).start()
    # Drain identical startup backlogs before comparing serialized writes.
    mcp_server.index_in_background(PYDB)
    assert mcp_server.wait_for_index(60)
    mcp_server._EMBEDDER[str(RSDB)] = embedder
    model = chosen_model()
    tokenizer, onnx = model_paths(model)
    env = {
        **os.environ,
        "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
        "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi/onnxruntime.dll"),
    }
    core = subprocess.Popen(
        [
            str(EXE),
            "--db",
            str(RSDB),
            "--model",
            model,
            "--tokenizer",
            tokenizer,
            "--onnx",
            onnx,
            "--utc-offset",
            str(int(datetime.now().astimezone().utcoffset().total_seconds())),
        ],
        stdin=subprocess.PIPE,
        env=env,
    )
    compare = Compare()
    python = rust = None
    try:
        until = time.monotonic() + 60
        while not (HOME / "core.json").exists():
            if core.poll() is not None or time.monotonic() > until:
                raise RuntimeError("core did not start")
            time.sleep(0.05)
        python, rust = FreshClient(), FreshClient(path=HOME / "core.json")
        compare.native = rust
        while rust.ask(op="maintenance_status").get("busy"):
            assert time.monotonic() < until, "native startup maintenance timeout"
            time.sleep(0.05)

        def run(name, args, label=None, rid=None):
            extra = {"id": rid} if rid else {}
            expected = python.ask(op="tool", db=str(PYDB), name=name, args=args, **extra)
            assert expected["ok"], expected
            assert mcp_server.wait_for_index(60)
            actual = rust.ask(op="tool", db=str(RSDB), name=name, args=args, **extra)
            assert actual["ok"], (name, args, actual)
            compare.check(expected["result"], actual["result"], label or f"{name} {args}")
            return expected["result"].get("structuredContent", {})

        def remember(content, **extra):
            return run(
                "brain_remember",
                dict(content=content, **extra),
                f"remember {extra.get('memory_id', 'generated-id')}",
            )

        remember(
            "콩이는 골든 리트리버야",
            memory_id="kongi",
            entities=["콩이"],
            tags=["강아지", "강아지"],
        )
        immediate = rust.ask(op="tool", name="brain_recall", args={"query": "콩이"})
        assert any(
            m["memory_id"] == "kongi" for m in immediate["result"]["structuredContent"]["matches"]
        )
        remember(
            "I live in Seoul",
            memory_id="city-old",
            about="Ｍｅ",
            attribute="home_city",
            effective_at="2025-01-01",
        )
        remember(
            "부산에 살고 있어",
            memory_id="city-new",
            about="me",
            attribute="HOME CITY",
            effective_at="2026-09-01T09:00:00+09:00",
        )
        remember(
            "I lived in Daejeon",
            memory_id="city-late",
            about="me",
            attribute="home_city",
            effective_at="2025-06-01",
        )
        remember(
            "항상 한국어로 답해",
            memory_id="rule-old",
            memory_type="rule",
            about="me",
            attribute="reply_language",
        )
        remember(
            "Answer in English",
            memory_id="rule-new",
            memory_type="rule",
            about="me",
            attribute="reply_language",
            supersedes_memory_id="rule-old",
        )
        remember(
            "Reply language is flexible",
            memory_id="rule-withdrawn",
            memory_type="fact",
            about="me",
            attribute="reply_language",
        )
        remember(
            "Decision: use Rust because startup is faster",
            memory_id="decision",
            memory_type="decision",
            memory_class="DECISION",
            modality="CODE",
            retention="PINNED",
            importance=0.93,
            confidence=0.8,
            attributes={"reason": "startup", "number": 1e-7},
            related_memory_ids=["kongi", "kongi"],
        )
        remember(
            "password: hunter2 비밀번호는 1234야 token=xyz sk-proj-abcdefghijklmnop123456",
            memory_id="secrets",
            title="<private>hidden title</private>",
            source_ref="postgres://u:secret@host",
            tags=["token=abc", "<private>hidden</private>"],
            entities=["Kongi"],
            attributes={"password": "very secret", "nested": ["api_key=abcdef", {"token": "x"}]},
        )
        for i, content in enumerate(
            (
                '"password": "x y" authorization: Bearer abc',
                "sk-ant-abcdefghijklmnop1234 key_abcdefghijk ghp_" + "a" * 32,
                "AKIAABCDEFGHIJKLMNOP AIza" + "a" * 35 + " xoxb-1234567890123456",
                "eyJabcdefghijk.eyJabcdefghijk.abcdefghijkl",
                "-----BEGIN RSA PRIVATE KEY-----\na secret\n-----END RSA PRIVATE KEY-----",
                "비번=abcd1234 my password is foo99 900101-1234567 4111 1111 1111 1111",
                "UUID 12345678-abcd-abcd-abcd-123456789abc token R7vB2xQ9nL3zW5aC8dF1pT6y",
                "public <private>outer <private>nested</private> hidden</private> end `<private>`",
                "<environment_context>hidden</environment_context> retained "
                "<INSTRUCTIONS>hidden</INSTRUCTIONS>",
            )
        ):
            remember(content, memory_id=f"mask-{i}")
        remember("<private>all hidden</private>", memory_id="skipped")
        remember("generated memory id example")
        for _ in range(2):
            run(
                "brain_remember",
                {"content": "a replayed write runs once"},
                "same request id is answered once",
                rid="write-replay",
            )
        remember("collision", memory_id="kongi")
        remember("missing supersession", memory_id="bad-super", supersedes_memory_id="missing")
        remember(
            "cross scope", memory_id="cross", scope="project:other", supersedes_memory_id="kongi"
        )
        found = run("brain_forget", {"query": "삭제후보 여행계획"}, "forget: Korean masked listing")
        assert found["candidates"]
        found_en = run(
            "brain_forget", {"query": "Delete candidate launch"}, "forget: English listing"
        )
        assert found_en["candidates"]
        run("brain_forget", {}, "forget: arguments required")
        run("brain_forget", {"ids": []}, "forget: empty ids")
        run("brain_forget", {"ids": ["not-there"]}, "forget: unknown ids")
        remember(
            "derived deletion copy", memory_id="derived", attributes={"from_turns": ["turn-0"]}
        )
        for db in (PYDB, RSDB):
            with sqlite3.connect(db) as conn:
                conn.execute("CREATE TABLE semantic_ingestion_audit(turn_id TEXT,memory_id TEXT)")
                conn.execute("INSERT INTO semantic_ingestion_audit VALUES('turn-0','city-late')")
        run(
            "brain_forget",
            {"ids": ["turn-0", "turn-3", "secrets", "not-there", "turn-0"]},
            "forget: selected ids, compressed turn, derived copies",
        )
        remember("must not resurrect", memory_id="secrets")
        remember(
            "forgotten turn citation",
            memory_id="forgotten-citation",
            attributes={"from_turns": ["turn-0"]},
        )
        remember("replace forgotten source", memory_id="dangling", supersedes_memory_id="secrets")
        run("brain_forget", {"query": "삭제후보"}, "search refresh after delete")

        base = dict(workspace="C:/scratch/board", agent="codex:one")

        def work(action, revision, **patch):
            return run(
                "brain_work",
                dict(base, action=action, expected_revision=revision, **patch),
                f"work {action} r{revision} {patch.get('task', 'main')}",
            )

        work(
            "assign",
            0,
            objective="한국어 작업",
            assigned_to="codex",
            checks=["not run"],
            references=["token=abc"],
        )
        work("assign", 1, assigned_to="claude")
        work("claim", 0)
        work("claim", 1, agent="claude:two")
        work("claim", 1)
        work("claim", 2, agent="claude:two")
        work("claim", 2, agent="claude:two", takeover="사용자가 이어서 진행하라고 요청")
        work("checkpoint", 2, summary="password: hunter2 진행 완료", checks=["tests pending"])
        work("checkpoint", 2, summary="stale")
        work("complete", 3, agent="claude:two")
        work("clear", 3)
        work("pause", 3)
        work("pause", 3, next_action="검증 실행", assigned_to="claude")
        work("claim", 4)
        work("claim", 4, agent="claude:two")
        work("complete", 5, agent="claude:two")
        work("clear", 6)
        work("claim", 7)
        work("claim", 7, objective="restart")
        work("complete", 8, checks=["passed"])
        work(
            "assign",
            0,
            task="dependent",
            objective="review",
            assigned_to="any",
            depends_on=["main", "main"],
        )
        work("claim", 1, task="dependent")
        work("checkpoint", 2, task="dependent", depends_on=[])
        work("complete", 2, task="dependent", checks=["dependency reviewed"])
        work("claim", 9, objective="new main")
        work("claim", 0, task="stale-review", objective="review", depends_on=["dependent"])
        work("claim", 0, task="blocked", objective="blocked", depends_on=["main"])
        work(
            "assign",
            0,
            task="missing-dep",
            objective="missing",
            assigned_to="any",
            depends_on=["missing"],
        )
        work("claim", 0, task="cycle-a", objective="cycle", depends_on=["cycle-b"])
        work(
            "assign",
            0,
            task="cycle-b",
            objective="cycle",
            assigned_to="any",
            depends_on=["cycle-a"],
        )
        # Build an actual cycle using a paused stored dependency, then check refusal.
        for db in (PYDB, RSDB):
            with sqlite3.connect(db) as conn:
                packet = dict(
                    objective="cycle",
                    summary="",
                    next_action="next",
                    references=[],
                    checks=[],
                    depends_on=["cycle-new"],
                    dependency_revisions={},
                    assigned_to="any",
                    workspace=base["workspace"],
                    task="cycle-seed",
                    revision=1,
                    state="PAUSED",
                    owner="codex:one",
                    updated_at="2026-01-01T00:00:00+00:00",
                )
                conn.execute(
                    "INSERT INTO work_items VALUES(?,?,?,?,?,?)",
                    (
                        "windows:c:/scratch/board",
                        "cycle-seed",
                        1,
                        json.dumps(packet, ensure_ascii=False),
                        1,
                        packet["updated_at"],
                    ),
                )
        work("claim", 0, task="cycle-new", objective="cycle", depends_on=["cycle-seed"])
        # Takeover evidence: actual source file mtime, last captured turn and checkpoint.
        work("claim", 0, task="takeover", objective="inherit progress", agent="codex:old-owner")
        work("claim", 1, task="takeover", agent="claude:new", takeover="사용자가 이어서 수행 요청")
        for db in (PYDB, RSDB):
            with sqlite3.connect(db) as conn:
                packet = json.loads(
                    conn.execute(
                        "SELECT packet FROM work_items WHERE task_id='takeover'"
                    ).fetchone()[0]
                )
                packet["updated_at"] = (
                    datetime.now(timezone.utc) - timedelta(minutes=10)
                ).isoformat(timespec="microseconds")
                # Same old evidence in both stores; this timestamp is a generated fixture.
                packet["updated_at"] = "2026-01-01T00:00:00.000000+00:00"
                conn.execute(
                    "UPDATE work_items SET packet=?,updated_at=? WHERE task_id='takeover'",
                    (json.dumps(packet, ensure_ascii=False), packet["updated_at"]),
                )
        work(
            "claim",
            1,
            task="takeover",
            agent="claude:new",
            takeover="사용자가 이어서 수행 요청",
            objective="replaced",
        )
        work("claim", 1, task="takeover", agent="claude:new", takeover="사용자가 이어서 수행 요청")
        work("claim", 2, task="takeover", agent="codex:new", takeover="continue")
        for action, opts in (
            ("pause", {"agent": ""}),
            ("claim", {"task": "bad task"}),
            ("claim", {"objective": ""}),
            ("claim", {"depends_on": ["main"]}),
            ("claim", {"takeover": ""}),
        ):
            work(action, 0, **opts)

        # Stage 4 owns sharing, so configured destinations no longer make writes unsupported.
        # Folder/PG publication, failure queues, tombstones and retries are compared by
        # rust_sharing_core_check.py, rust_sharing_native_check.py and rust_sharing_pg_check.py
        # with separate disposable hubs. Keep this model-loading gate on the local store.
        config = HOME / "config.json"
        config.write_text(json.dumps({"mask_secrets": False}), encoding="utf8")
        remember(
            "password: intentionally public <private>still hidden</private>",
            memory_id="mask-off",
            attributes={"password": "still masked"},
        )
        config.unlink()
        remember("İ token=secret", memory_id="unicode-native-mask")
        for name, args in (
            ("brain_remember", {"content": "x", "new_argument": True}),
            ("brain_remember", {"content": "raw id spelling", "memory_id": " secrets "}),
            ("brain_work", dict(base, action="claim", expected_revision=True)),
            ("brain_forget", {"ids": [1]}),
        ):
            before = raw_tables(RSDB)
            answer = rust.ask(op="tool", db=str(RSDB), name=name, args=args)
            assert answer.get("error") == "unsupported_tool", answer
            assert raw_tables(RSDB) == before
        assert (
            rust.ask(
                op="tool",
                db=str(HOME / "other.sqlite"),
                name="brain_remember",
                args={"content": "x"},
            )["error"]
            == "other_store"
        )
        print(
            f"{compare.n}/{compare.n} write sequences passed; {compare.rows} rows compared, "
            "all tables including FTS shadows",
            flush=True,
        )
        print(
            "Mapped only generated ids/save+work+index timestamps/store paths; "
            "all fingerprints independently verified and rehashed after mapping."
        )
        print(f"Artifacts: {HOME}")
    finally:
        for client in (python, rust):
            if client:
                client.close()
        core.stdin.close()
        try:
            core.wait(10)
        except subprocess.TimeoutExpired:
            core.kill()
            core.wait()
        mcp_server.wait_for_index(60)
        service.listener.close()


if __name__ == "__main__":
    main()
