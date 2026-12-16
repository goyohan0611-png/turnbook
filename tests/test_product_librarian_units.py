import _isolate  # noqa: F401  (product tests; distinct from the research suite)
import json
from pathlib import Path
import sqlite3
import tempfile
from unittest import mock

from turnbook import librarian_units as units
from turnbook.conversation_memory import ConversationMemoryStore


class Characters:
    def pieces(self, text):
        return list(text)


def test_research_format_speaker_budget_and_links():
    history = {
        "sessions": [
            {
                "date": "2026-11-09",
                "turns": [
                    {"role": "assistant", "text": "orphan"},
                    {"role": "user", "text": "u" * 500},
                    {"role": "assistant", "text": "answer\nDid: edited main.rs"},
                    {"role": "user", "text": "next"},
                ],
            }
        ]
    }
    found, refs = units.build_prepared_units(history, "h", Characters())
    assert refs == {(0, 1): "h:s0:u1", (0, 2): "h:s0:u1", (0, 3): "h:s0:u3"}
    assert found[0]["header"]["files_changed"] == ["main.rs"]
    assert found[0]["next_id"] == found[1]["id"]
    assert found[1]["previous_id"] == found[0]["id"]
    assert "\nAssistant: answer" in found[0]["prepared_text"]
    assert len(found[0]["prepared_text"]) <= 96
    assert len(found[0]["prepared_save_text"]) <= 62


def test_old_writer_queue_rebuild_and_forget():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "brain.sqlite"
        with ConversationMemoryStore(path) as store:
            db = store.db
            # The legacy writer knows no unit table and still queues atomically.
            for i, role in enumerate(("user", "assistant")):
                db.execute(
                    "INSERT INTO conversation_turns(turn_id,client,client_session_id,scope,"
                    "happened_at,known_at,role,content_redacted,raw_sha256,redaction_count,"
                    "source_path,source_ordinal,fingerprint) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        str(i),
                        "app",
                        "session",
                        "s",
                        "2026-11-09",
                        "2026-11-09",
                        role,
                        role,
                        str(i),
                        0,
                        "fake",
                        i,
                        str(i),
                    ),
                )
            db.commit()
            assert db.execute("SELECT count(*) FROM librarian_unit_jobs").fetchone()[0] == 1
            indexed = db.execute(
                "SELECT rowid,content_redacted FROM conversation_turns_fts"
            ).fetchall()

            def embed(texts):
                return [[1.0, 0.5] for _ in texts]

            assert units.backfill(db, Characters(), "fixture", embed, "model", paced=False) == 1
            assert (
                db.execute("SELECT rowid,content_redacted FROM conversation_turns_fts").fetchall()
                == indexed
            )
            row = db.execute("SELECT unit_json,vector FROM librarian_units").fetchone()
            assert json.loads(row[0])["assistant"] == "assistant"
            assert len(row[1]) == 8
            assert units.backfill(db, Characters(), "fixture", embed, "model", paced=False) == 0
            db.execute("DELETE FROM conversation_turns WHERE turn_id='1'")
            db.commit()
            assert db.execute("SELECT count(*) FROM librarian_units").fetchone()[0] == 0
            assert units.backfill(db, Characters(), "fixture", embed, "model", paced=False) == 1
            assert (
                json.loads(db.execute("SELECT unit_json FROM librarian_units").fetchone()[0])[
                    "assistant"
                ]
                == ""
            )


def test_prepared_lookup_never_assembles_or_tokenizes():
    with sqlite3.connect(":memory:") as db:
        assert units.prepared_texts(db, [{"turn_id": "missing"}]) is None


def test_recall_reads_prepared_text_and_pending_store_falls_back():
    from turnbook import librarian

    with tempfile.TemporaryDirectory() as tmp, ConversationMemoryStore(Path(tmp) / "b.sqlite") as s:
        turns = [{"turn_id": "t1"}, {"turn_id": "t2"}]
        for i, turn in enumerate(turns):
            s.db.execute(
                "INSERT INTO librarian_units VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(i),
                    "a",
                    "s",
                    "source",
                    turn["turn_id"],
                    None,
                    None,
                    None,
                    "sha",
                    "tok",
                    "{}",
                    "prepared" + str(i),
                    "save",
                    b"1234",
                    "model",
                ),
            )
        s.db.commit()
        with (
            mock.patch.object(librarian, "scores", return_value=[0.0, 1.0]) as score,
            mock.patch.object(librarian, "text_of", side_effect=AssertionError("assembled")),
        ):
            assert librarian.reorder("q", turns, db=s.db) == list(reversed(turns))
            score.assert_called_once_with("q", ["prepared0", "prepared1"])
        s.db.execute("INSERT INTO librarian_unit_jobs VALUES(?,?,?,?)", ("a", "s", "source", 1))
        with mock.patch.object(librarian, "scores", side_effect=AssertionError("pending")):
            assert librarian.reorder("q", turns, db=s.db) == turns


def test_seed_resumes_in_small_chunks():
    with tempfile.TemporaryDirectory() as tmp, ConversationMemoryStore(Path(tmp) / "b.sqlite") as s:
        for i in range(70):
            s.db.execute(
                "INSERT INTO conversation_turns(turn_id,client,client_session_id,scope,"
                "happened_at,known_at,role,content_redacted,raw_sha256,redaction_count,"
                "source_path,source_ordinal,fingerprint) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (str(i), "a", "s", "s", "d", "d", "user", "text", "hash", 0, "src", i, "f"),
            )
        s.db.commit()
        assert [units.seed(s.db) for _ in range(4)] == [32, 32, 6, 0]


def test_model_error_keeps_resumable_job():
    with tempfile.TemporaryDirectory() as tmp, ConversationMemoryStore(Path(tmp) / "b.sqlite") as s:
        s.db.execute("INSERT INTO librarian_unit_jobs VALUES(?,?,?,?)", ("a", "s", "src", 1))
        s.db.commit()
        with mock.patch.object(units, "build_prepared_units", side_effect=RuntimeError("offline")):
            try:
                units.backfill(s.db, Characters(), "fixture", lambda t: [], "model", paced=False)
            except RuntimeError:
                pass
        assert s.db.execute("SELECT count(*) FROM librarian_unit_jobs").fetchone()[0] == 1


def test_interrupted_source_resumes_completed_vectors():
    with tempfile.TemporaryDirectory() as tmp, ConversationMemoryStore(Path(tmp) / "b.sqlite") as s:
        for i in range(3):
            s.db.execute(
                "INSERT INTO conversation_turns(turn_id,client,client_session_id,scope,"
                "happened_at,known_at,role,content_redacted,raw_sha256,redaction_count,"
                "source_path,source_ordinal,fingerprint) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(i),
                    "a",
                    "s",
                    "s",
                    "d",
                    "d",
                    "user",
                    "text" + str(i),
                    "hash",
                    0,
                    "src",
                    i,
                    "f",
                ),
            )
        s.db.commit()
        embed = mock.Mock(side_effect=[[[1.0]], RuntimeError("interrupted")])
        try:
            units.backfill(s.db, Characters(), "fixture", embed, "model", paced=False)
        except RuntimeError:
            pass
        assert s.db.execute("SELECT count(*) FROM librarian_units").fetchone()[0] == 1
        assert units.prepared_texts(s.db, [{"turn_id": "0"}]) is None
        embed = mock.Mock(return_value=[[1.0]])
        assert units.backfill(s.db, Characters(), "fixture", embed, "model", paced=False) == 3
        assert embed.call_count == 2


def test_python_worker_is_not_duplicated_when_core_owns_it(tmp_path):
    from turnbook.local_embedder import LocalEmbedder

    core = mock.Mock()
    core.alive.return_value = True
    with mock.patch.object(LocalEmbedder, "CORE", core), mock.patch("threading.Thread") as thread:
        units.start(tmp_path / "b.sqlite", mock.Mock())
        thread.assert_not_called()
