from contextlib import closing
import json
import sqlite3

from diagnostics import measures
from rewrite import context_query, resolve, retrieve
from snapshot import MODEL, copy_vectors, read_only
import pytest


@pytest.mark.parametrize(
    ("question", "prior", "expected", "reason"),
    [
        (
            "그걸 2026-10-01 Turnbook 1.1.0에서 어떻게 썼어?",
            "먼저 `검색기`를 검토했어.",
            "검색기를 2026-10-01 Turnbook 1.1.0에서 어떻게 썼어?",
            "deictic",
        ),
        (
            "How did it behave in Turnbook 1.1.0 on 2026-10-01?",
            "We were discussing `SQLite`.",
            "How did SQLite behave in Turnbook 1.1.0 on 2026-10-01?",
            "deictic",
        ),
        ("그 설정은 언제 적용돼?", "`분석` 경로를 확인 중이야.", "분석은 언제 적용돼?", "deictic"),
        ("그거로 비교했어?", "`서울`로 얘기하자.", "서울로 비교했어?", "deictic"),
        ("그래서 왜 썼어?", "`FTS5`를 확인하자.", "FTS5 그래서 왜 썼어?", "ellipsis"),
        (
            "What did the former handle?",
            "Compare `SQLite` and `Postgres`.",
            "What did SQLite handle?",
            "ordered",
        ),
        (
            "What did the latter handle?",
            "Compare `SQLite` and `Postgres`.",
            "What did Postgres handle?",
            "ordered",
        ),
        ("How did it work?", "Compare `SQLite` and `Postgres`.", "How did it work?", "ambiguous"),
        ("그건 어떻게 했어?", "다음 얘기로 넘어가자.", "그건 어떻게 했어?", "insufficient"),
        (
            "Where is FTS5 configured?",
            "We discussed `WAL`.",
            "Where is FTS5 configured?",
            "standalone",
        ),
        (
            "Where is it configured?",
            "Earlier we saw `a@example.com`.",
            "Where is it configured?",
            "insufficient",
        ),
    ],
)
def test_resolve(question, prior, expected, reason):
    result = resolve(question, prior)
    assert (result.query, result.reason) == (expected, reason)


def test_context_concat_bounds():
    assert context_query("Question?", "a" * 1800) == "Question?\n\n" + "a" * 1200
    assert context_query("Question?", "") == "Question?"


def test_snapshot_source_is_read_only(tmp_path):
    path = tmp_path / "source.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE data(value)")
    with closing(read_only(path)) as db, pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.execute("INSERT INTO data VALUES (1)")


def test_copy_published_vectors_ignores_unpublished_tail(tmp_path):
    committed = bytes(range(256)) * 12
    index = {"model": MODEL, "dim": 768, "keys": {"entry": 0}, "blob": "vectors-12-345.f32"}
    (tmp_path / index["blob"]).write_bytes(committed + b"tail")
    raw = json.dumps(index).encode()
    dest = tmp_path / "snapshot.vec"
    assert copy_vectors(tmp_path, dest, raw) == 1
    assert (dest / index["blob"]).read_bytes() == committed
    assert (dest / "index.json").read_bytes() == raw


def test_snapshot_rejects_incomplete_published_vectors(tmp_path):
    index = {"model": MODEL, "dim": 768, "keys": {"entry": 0}, "blob": "vectors-12-345.f32"}
    (tmp_path / index["blob"]).write_bytes(b"short")
    with pytest.raises(OSError, match="shorter"):
        copy_vectors(tmp_path, tmp_path / "snapshot.vec", json.dumps(index).encode())


def test_rank_and_visible_excerpt_are_independent():
    label = {"primary": "gold", "alternatives": ["alternate"], "evidence": r"(?=.*reliable)"}
    items = [{"id": "alternate", "content": "excerpt without the relevant claim"}]
    scores = measures([{"turn_id": "alternate"}, {"turn_id": "gold"}], {"items": items}, label)
    assert (scores["rank"], scores["primary_rank"]) == (1, 2)
    assert scores["packet"]
    assert not scores["packet_span"]


def test_installed_scope_and_packet_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TURNBOOK_HOME", str(tmp_path))
    from turnbook import mcp_server
    from turnbook.conversation_memory import ConversationMemoryStore

    database = tmp_path / "development.sqlite"
    monkeypatch.setattr(mcp_server, "semantic_turns", lambda *args, **kwargs: [])
    monkeypatch.setattr(mcp_server, "memory_meaning", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mcp_server, "shared_sync", lambda _: pytest.fail("Evaluation invoked live sync")
    )
    with ConversationMemoryStore(database) as store:
        for scope, tid in (("project:fixture", "proof"), ("global", "out-of-scope")):
            store.record(
                {
                    "turn_id": tid,
                    "client": "fixture",
                    "client_session_id": tid,
                    "scope": scope,
                    "role": "user",
                    "happened_at": "2026-01-01T00:00:00",
                    "known_at": "2026-01-01T00:00:00",
                    "content_redacted": "Zebraport stores the ledger.",
                    "raw_sha256": tid,
                    "source_path": "fixture.txt",
                    "source_ordinal": 1,
                }
            )
    query = resolve("What did it store?", "Earlier we covered `Zebraport`.").query
    turns, packet = retrieve(
        database,
        query,
        scopes=["project:fixture"],
        as_of="2026-12-01T00:00:00",
        embedder=object(),
        about_assistant=False,
    )
    assert [turn["turn_id"] for turn in turns] == ["proof"]
    assert [item["id"] for item in packet["items"]] == ["proof"]
