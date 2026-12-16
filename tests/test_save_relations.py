import _isolate  # noqa: F401
import json
from pathlib import Path
from unittest import mock

from turnbook import librarian_shelving as shelves
from turnbook.conversation_memory import ConversationMemoryStore
from turnbook.librarian_assets import MANIFEST
from test_librarian_shelving import populate, fixture_score


def test_only_high_confidence_newer_value_is_enabled():
    with mock.patch("turnbook.sharing._config", return_value={}):
        assert shelves.enabled()
    for config in ({"librarian_save": False}, {"librarian": False}):
        with mock.patch("turnbook.sharing._config", return_value=config):
            assert not shelves.enabled()
    assert shelves.selected([10., 0., 0., 0.])
    assert not shelves.selected([1., 0., 0., 0.])
    assert not shelves.selected([0., 10., 0., 0.])
    assert not shelves.selected([0., 0., 10., 0.])
    assert not shelves.selected([0., 0., 0., 10.])
    assert not shelves.selected([0.] * 4)


def test_dev_threshold_meets_precision_and_frozen_splits_are_reported():
    report = json.loads((Path(__file__).resolve().parents[1] /
                         "research/librarian_newer_value_metrics.json").read_text("utf-8"))
    assert report["threshold"] == shelves.THRESHOLD
    assert report["splits"]["dev"]["precision"] >= .95
    assert set(report["splits"]) == {"dev", "unseen", "old_heldout", "probe"}
    for row in report["evaluated"]:
        assert shelves.selected(row["logits"]) == (
            row["best"] == 0 and row["confidence"] > shelves.THRESHOLD)


def test_newer_preference_keeps_originals_and_requires_both_candidates(tmp_path):
    with ConversationMemoryStore(tmp_path / "db.sqlite") as store:
        populate(store.db)
        before = list(store.db.execute("SELECT * FROM conversation_turns ORDER BY revision"))
        for _ in range(5):
            shelves.shelve(store.db, fixture_score, MANIFEST["files"][0]["sha256"],
                           active=True, paced=False)
        turns = [{"turn_id": str(i)} for i in (0, 2, 1)]
        with mock.patch("turnbook.sharing._config", return_value={}):
            assert shelves.prefer_newer(store.db, turns) == [turns[i] for i in (1, 2, 0)]
            assert shelves.prefer_newer(store.db, turns[:2]) == turns[:2]
            store.db.execute("UPDATE librarian_relations SET new_source_sha256='stale'")
            assert shelves.prefer_newer(store.db, turns) == turns
        after = list(store.db.execute("SELECT * FROM conversation_turns ORDER BY revision"))
        assert after == before


def test_off_setting_ignores_existing_newer_labels(tmp_path):
    with ConversationMemoryStore(tmp_path / "db.sqlite") as store:
        populate(store.db)
        for _ in range(5):
            shelves.shelve(store.db, fixture_score, MANIFEST["files"][0]["sha256"],
                           active=True, paced=False)
        turns = [{"turn_id": "0"}, {"turn_id": "1"}]
        with mock.patch("turnbook.sharing._config", return_value={"librarian_save": False}):
            assert shelves.prefer_newer(store.db, turns) == turns
