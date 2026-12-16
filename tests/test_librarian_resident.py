import _isolate  # noqa: F401
from unittest import mock
import time
import threading

import pytest

from turnbook import librarian, librarian_shelving as shelves


def test_first_recall_prepares_missing_assets_in_background():
    librarian._loaded.clear()
    began, release = threading.Event(), threading.Event()

    def prepare():
        began.set()
        release.wait(2)

    with (mock.patch("turnbook.librarian_assets.prepare", side_effect=prepare) as download,
          mock.patch.object(librarian, "_session", return_value=None) as load):
        try:
            start = time.monotonic()
            assert librarian._ready() is None
            assert time.monotonic() - start < .5
            assert began.wait(1)
        finally:
            release.set()
            until = time.monotonic() + 2
            while librarian._loaded.get("loading") and time.monotonic() < until:
                time.sleep(.01)
        assert not librarian._loaded.get("loading")
        download.assert_called_once()
        load.assert_called_once()
    librarian._loaded.clear()


@pytest.mark.parametrize("value,expected", [
    (None, 10.), (False, 10.), (-1, 10.), (0, 10.), ("bad", 10.),
    (float("nan"), 10.), (float("inf"), 10.), (1.5, 1.5), (10, 10.),
])
def test_idle_setting_has_safe_default(value, expected):
    with mock.patch("turnbook.sharing._config", return_value={"librarian_idle_minutes": value}):
        assert librarian.idle_minutes() == expected


def test_unneeded_hook_does_not_start_loading():
    with mock.patch.object(librarian, "_ready", side_effect=AssertionError("unneeded load")):
        assert librarian.scores_here("q", []) is None
        with mock.patch("turnbook.sharing._config", return_value={"librarian": False}):
            assert librarian.scores_here("q", ["candidate"]) is None
        try:
            librarian.answer_by(.1)
            assert librarian.scores_here("q", ["candidate"]) is None
        finally:
            librarian._request.until = None


def test_idle_unload_waits_for_active_inference_and_can_reload():
    librarian._loaded.clear()
    librarian._loaded.update(session=("model",), used_at=time.monotonic() - 601)
    try:
        librarian._busy.acquire()
        assert not librarian.expire_idle()
        librarian._busy.release()
        assert librarian.expire_idle()
        assert "session" not in librarian._loaded
        with mock.patch.object(librarian.threading, "Thread") as load:
            assert librarian._ready() is None
            load.assert_called_once()
    finally:
        librarian._loaded.clear()


def test_save_proxy_does_not_retain_session_after_idle(tmp_path):
    model = tmp_path / "model.int8.onnx"
    model.write_bytes(b"fixture")
    shelves.unload()
    with mock.patch.object(librarian, "folder", return_value=tmp_path):
        proxy, _ = shelves.scorer()
    try:
        with mock.patch.object(shelves, "_load_save", side_effect=AssertionError("loaded early")):
            assert callable(proxy)
            assert shelves._save_cache is None
        shelves._save_cache = ("session", "tokenizer")
        shelves._save_used = time.monotonic() - 601
        assert shelves.expire_idle()
        assert shelves._save_cache is None
        # The worker retains this proxy between saves; it must no longer retain the model.
        with mock.patch.object(shelves, "_load_save", side_effect=RuntimeError("reload")) as reload:
            with pytest.raises(RuntimeError, match="reload"):
                proxy("new", "old")
            reload.assert_called_once()
    finally:
        shelves.unload()


def test_empty_save_queue_and_first_unit_need_no_model(tmp_path):
    from turnbook.conversation_memory import ConversationMemoryStore
    from test_librarian_shelving import populate

    with ConversationMemoryStore(tmp_path / "db.sqlite") as store:
        assert not shelves.pending_relations(store.db)
        populate(store.db)
        root = tmp_path / "missing-assets"
        with (mock.patch.object(librarian, "folder", return_value=root),
              mock.patch("turnbook.librarian_assets.folder", return_value=root),
              mock.patch.object(shelves, "_load_save", side_effect=AssertionError("early load"))):
            shelves.unload()
            score, model = shelves.scorer()
            assert not root.exists()
            assert shelves.shelve(store.db, score, model, active=True, paced=False) == 0
            assert not root.exists()  # even a missing model is unnecessary for the first unit
            shelves.unload()
