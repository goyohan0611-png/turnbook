import _isolate  # noqa: F401
import math
import sqlite3
from unittest import mock

import pytest

from turnbook import librarian_shelving as shelves


def test_save_setting_off_never_calls_the_model():
    with (
        sqlite3.connect(":memory:") as db,
        mock.patch("turnbook.sharing._config", return_value={"librarian_save": False}),
        mock.patch.object(shelves, "scorer", side_effect=AssertionError("model loaded")),
    ):
        score = mock.Mock(side_effect=AssertionError("model called"))
        assert shelves.shelve(db, score, "model") == 0
        score.assert_not_called()


def test_four_way_head_and_stable_ties():
    for i, label in enumerate(shelves.LABELS):
        logits = [-1.0] * 4
        logits[i] = 2.0
        assert shelves.relation(logits) == label
    assert shelves.relation([0.0] * 4) == "newer_value"
    for logits in ([1.0], [0.0, 1.0, 2.0, math.nan], [0.0, 1.0, 2.0, math.inf]):
        with pytest.raises(ValueError):
            shelves.relation(logits)


def populate(db):
    for i in range(5):
        db.execute(
            "INSERT INTO conversation_turns(turn_id,client,client_session_id,scope,"
            "happened_at,known_at,role,content_redacted,raw_sha256,redaction_count,"
            "source_path,source_ordinal,fingerprint) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                str(i),
                "app",
                "s",
                "s",
                "2026-11-09",
                "2026-11-09",
                "user",
                "text",
                "h",
                0,
                "src",
                i,
                "f",
            ),
        )
        db.execute(
            "INSERT INTO librarian_units VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "u" + str(i),
                "app",
                "s",
                "src",
                str(i),
                None,
                None,
                None,
                "sha" + str(i),
                "tok",
                "{}",
                "prepared",
                "save" + str(i),
                b"1234",
                "fixture",
            ),
        )
    db.execute("DELETE FROM librarian_unit_jobs")
    db.commit()


def fixture_score(new, old):
    index = (int(new[-1]) - 1) % 4
    return [10.0 if i == index else -0.5 for i in range(4)]


def test_queue_scoring_and_forget_invalidate_labels(tmp_path):
    from turnbook.conversation_memory import ConversationMemoryStore

    with ConversationMemoryStore(tmp_path / "b.sqlite") as s:
        populate(s.db)
        for _ in range(5):
            shelves.shelve(s.db, fixture_score, "fixture", active=True, paced=False)
        assert s.db.execute("SELECT count(*) FROM librarian_relations").fetchone()[0] == 1
        assert {r[0] for r in s.db.execute("SELECT label FROM librarian_relations")} == {
            "newer_value"
        }
        assert s.db.execute("SELECT count(*) FROM librarian_relation_jobs").fetchone()[0] == 0
        s.db.execute("DELETE FROM conversation_turns WHERE turn_id='1'")
        assert s.db.execute("SELECT count(*) FROM librarian_relations").fetchone()[0] == 0


def test_failed_score_keeps_the_job(tmp_path):
    from turnbook.conversation_memory import ConversationMemoryStore

    with ConversationMemoryStore(tmp_path / "b.sqlite") as s:
        populate(s.db)
        shelves.shelve(
            s.db, fixture_score, "fixture", active=True, paced=False
        )  # first unit: no old one
        with pytest.raises(RuntimeError):
            shelves.shelve(
                s.db,
                mock.Mock(side_effect=RuntimeError("missing")),
                "fixture",
                active=True,
                paced=False,
            )
        assert s.db.execute("SELECT count(*) FROM librarian_relation_jobs").fetchone()[0] == 4
