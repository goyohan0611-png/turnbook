"""Compare native capture save/delete against the Python writers on cloned stores."""

from functools import partial
import hashlib
import sqlite3

from rust_watchers_check import PROFILE, Native, tables

from turnbook.associative_memory import AssociativeMemoryIndex
from turnbook.automatic_capture import AutomaticCaptureService, make_config
from turnbook.brain_service import BrainService
from turnbook.capture_companion import handle
from turnbook.coding_memory import CodingMemoryStore
from turnbook.conversation_memory import ConversationMemoryStore
from turnbook.forget import erase
from turnbook.local_brain import LocalBrainStore
from turnbook.sharing import sync


def main():
    pydb, rsdb = (PROFILE / name for name in ("callbacks-py.sqlite", "callbacks-rs.sqlite"))
    for path in (pydb, rsdb):
        with (
            CodingMemoryStore(path),
            ConversationMemoryStore(path),
            AssociativeMemoryIndex(path),
            LocalBrainStore(path),
        ):
            pass
    with sqlite3.connect(pydb) as py, sqlite3.connect(rsdb) as rs:
        py.backup(rs)
    native = Native()
    checks = rows = 0

    def compare():
        nonlocal checks, rows
        with sqlite3.connect(pydb) as py, sqlite3.connect(rsdb) as rs:
            left, right = tables(py), tables(rs)
        assert left.keys() == right.keys(), (left.keys(), right.keys())
        for name, value in left.items():
            assert value == right[name], (checks, name, value, right[name])
            rows += len(value)
        checks += 1

    try:
        for packing in (False, True):
            for path in (pydb, rsdb):
                with ConversationMemoryStore(path) as store:
                    if packing:
                        store.start_packing()
            for i, text in enumerate(
                ("short 한글", "long 한글 " * 300, " " + "x" * 199 + " ", "é" * 100)
            ):
                turn = dict(
                    turn_id=f"t-{packing}-{i}",
                    client="codex",
                    role="user",
                    client_session_id="s",
                    scope="project:test",
                    cwd=None,
                    happened_at="2026-11-05T12:00:00.000000",
                    known_at="2026-11-05T12:01:00.000000",
                    content_redacted=text,
                    source_path="fixture",
                    source_ordinal=i,
                    raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
                for replay in range(2):
                    with ConversationMemoryStore(pydb) as store:
                        expected = store.record(turn)
                    actual = native.ask(op="capture_record", db=str(rsdb), turn=turn)["plan"]
                    assert actual == expected, (replay, actual, expected)
                    compare()
        # The erase path covers FTS, derived engrams and persistent tombstones.
        for path in (pydb, rsdb):
            with AssociativeMemoryIndex(path) as index:
                index.sync_sources()
        # Match index edge timestamps before comparing capture's deletion effects.
        with sqlite3.connect(pydb) as py, sqlite3.connect(rsdb) as rs:
            py.backup(rs)
        for ids in (
            ["t-False-0", "t-True-1"],
            ["t-False-0"],
            ["t-False-1", "t-False-2", "t-False-3", "t-True-0"],
        ):
            erase(pydb, {"turn_ids": ids})
            native.ask(op="capture_forget", db=str(rsdb), ids=ids)
            compare()
        print(f"capture callbacks: {checks} comparisons, {rows} full table rows equal")
        config = make_config(
            workspace=PROFILE,
            project_id="p",
            session_id="s",
            sessions_root=PROFILE / "sessions",
            db_path=rsdb,
        )
        config["memory_folder"] = str(PROFILE / "shared")
        service = AutomaticCaptureService(config, state_dir=PROFILE / "service")
        brain = BrainService(rsdb)
        brain.capture_companion = partial(handle, service)
        request = {"op": "capture_sharing", "db": str(rsdb)}
        assert brain.handle({**request, "action": "publish", "turn": turn})["ok"]
        other = PROFILE / "other.sqlite"
        sync(config["memory_folder"], other)
        with ConversationMemoryStore(other) as store:
            assert store.db.execute("SELECT count(*) FROM conversation_turns").fetchone()[0] == 1
        assert brain.handle({**request, "action": "forget", "turn_ids": [turn["turn_id"]]})["ok"]
        sync(config["memory_folder"], other)
        with ConversationMemoryStore(other) as store:
            assert store.db.execute("SELECT count(*) FROM conversation_turns").fetchone()[0] == 0
        assert not brain.handle({**request, "db": str(other), "action": "pull"})["ok"]
        print(
            "sharing companion: publish, remote sync, durable deletion and other-store refusal pass"
        )
    finally:
        native.close()


if __name__ == "__main__":
    main()
