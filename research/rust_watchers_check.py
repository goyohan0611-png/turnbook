"""Row-by-row watcher parity in empty homes; Python remains the reference.

The two writers use the same fixture/source/artifact paths and independently cloned
SQLite stores. Restore only this script's temporary state before the reference pass.
"""

from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
import copy
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = Path(tempfile.mkdtemp(prefix="rust-watchers-profile-"))
for name in (
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "TURNBOOK_HOME",
):
    folder = PROFILE / name
    folder.mkdir()
    os.environ[name] = str(folder)
os.environ["TURNBOOK_CONFIG"] = str(PROFILE / "config.json")
sys.path.insert(0, str(ROOT / "src"))
from turnbook import coding_memory as coding  # noqa: E402
from turnbook import documents  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.native_watchers import coding_scan, document_scan  # noqa: E402

EXE = (
    ROOT / "native/core/target/release/examples" / ("capture.exe" if os.name == "nt" else "capture")
)


class Native:
    def __init__(self, *, args=()):
        self.calls = 0
        self.child = subprocess.Popen(
            [str(EXE), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env={
                **os.environ,
                "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
            },
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )

    def ask(self, **args):
        self.calls += 1
        self.child.stdin.write(json.dumps(args) + "\n")
        self.child.stdin.flush()
        answer = json.loads(self.child.stdout.readline())
        assert "plan" in answer, answer
        return answer

    def close(self):
        self.child.stdin.close()
        assert self.child.wait(10) == 0


def tables(db):
    return {
        name: sorted(map(tuple, db.execute(f'SELECT * FROM "{name}"')), key=repr)
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def artifacts(state):
    return {p.relative_to(state): p.read_bytes() for p in state.rglob("*") if p.is_file()}


def restore(state, before):
    assert PROFILE in state.resolve().parents
    for p in state.rglob("*"):
        if p.is_file():
            p.unlink()
    for rel, data in before.items():
        path = state / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def compare(capture, native, *, baseline=False):
    state = (
        capture.state_dir
        if isinstance(capture, coding.CodingMemoryCapture)
        else capture.state_path.parent
    )
    before = artifacts(state)
    clone = copy.copy(capture)
    with type(capture.store)(PROFILE / "native.sqlite") as other:
        capture.store.db.backup(other.db)
        clone.store = other
        if isinstance(capture, coding.CodingMemoryCapture):
            args = (
                {"baseline": True}
                if baseline
                else {"reason": "fixture change", "related_tests": ["fixture"]}
            )
            actual = coding_scan(clone, native, **args)
        else:
            actual = document_scan(clone, native)
        assert actual is not None, "unexpected native fallback"
        actual_rows = tables(other.db)
        actual_files = artifacts(state)
    restore(state, before)
    if isinstance(capture, coding.CodingMemoryCapture):
        expected = (
            capture._baseline_python()
            if baseline
            else capture._scan_python(reason="fixture change", related_tests=["fixture"])
        )
    else:
        expected = capture._scan_python()
    assert actual == expected, (actual, expected)
    expected_rows = tables(capture.store.db)
    assert actual_rows.keys() == expected_rows.keys()
    for name, rows in expected_rows.items():
        assert actual_rows[name] == rows, (name, actual_rows[name], rows)
    assert actual_files == artifacts(state), "state/blob/patch byte mismatch"
    return sum(map(len, expected_rows.values()))


def main():
    native = Native()
    # Exercise the actual CPython datetime conversion, including signed epochs,
    # carries, modern-epoch ULPs and binary-exact .5 microsecond ties (1/128 s).
    rng = random.Random(20261105)
    times = [
        (sec, ns)
        for sec in (
            -2208988800,
            -1,
            0,
            1,
            1700000000,
            1793853673,
            2147483647,
            4294967296,
            253402300798,
        )
        for ns in (
            0,
            1,
            499,
            500,
            501,
            1499,
            1500,
            1501,
            447750400,
            447750500,
            447750600,
            999999499,
            999999500,
            999999999,
        )
    ]
    times += [
        (0, ns + delta) for ns in range(7812500, 1000000000, 15625000) for delta in (-1, 0, 1)
    ]
    times += [
        (rng.randrange(0, 4294967296), rng.randrange(1000000000)) for _ in range(100000)
    ]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    checked = unsupported = 0
    for start in range(0, len(times), 2000):
        batch = times[start : start + 2000]
        actual = native.ask(op="mtimes", times=batch)["plan"]
        for (sec, ns), row in zip(batch, actual):
            try:
                dt = datetime.fromtimestamp(sec + ns * 1e-9, tz=timezone.utc)
            except (OSError, OverflowError, ValueError):
                unsupported += 1  # platform C runtime cannot represent this timestamp
                continue
            delta = dt - epoch
            expected = [delta.days * 86400 + delta.seconds, delta.microseconds]
            assert row == expected, (sec, ns, row, expected)
            checked += 1
    print(f"mtime: {checked} CPython cases equal; {unsupported} unsupported by platform",
          flush=True)
    # Check the actual stat float too; NTFS quantizes writes to 100 ns.
    probe = PROFILE / "mtime.probe"
    probe.write_bytes(b"fixture")
    stat_rng = random.Random(79451)
    samples = [(1793853673, 447750500), (0, 7812500), (1, 999999500)]
    samples += [(stat_rng.randrange(1, 4294967296), stat_rng.randrange(1000000000))
                for _ in range(1021)]
    actual_times, actual_expected = [], []
    for sec, ns in samples:
        stamp = sec * 1000000000 + ns
        os.utime(probe, ns=(stamp, stamp))
        info = probe.stat()
        seconds, nanos = divmod(info.st_mtime_ns, 1000000000)
        assert info.st_mtime == seconds + nanos * 1e-9
        actual_times.append([seconds, nanos])
        dt = datetime.fromtimestamp(info.st_mtime, tz=timezone.utc)
        delta = dt - epoch
        actual_expected.append([delta.days * 86400 + delta.seconds, delta.microseconds])
    assert native.ask(op="mtimes", times=actual_times)["plan"] == actual_expected
    print(f"stat: {len(samples)} actual filesystem mtimes/float/datetime pairs equal", flush=True)
    docs, workspace, ds, cs = (
        PROFILE / n for n in ("notes", "workspace", "documents-state", "coding-state")
    )
    for p in (docs, workspace, ds, cs):
        p.mkdir()
    now = ["2026-11-05T10:00:00.000000"]
    documents.WALK_SECONDS = 0
    count = rows = 0

    def doc(text):
        (docs / "spec.md").write_text(text, encoding="utf-8")
        os.utime(docs / "spec.md", (1700000000.123456, 1700000000.123456))

    try:
        with ConversationMemoryStore(PROFILE / "documents.sqlite") as store:
            capture = documents.DocumentCapture(
                [docs],
                store,
                state_path=ds / "documents.json",
                workspace_scopes={str(docs): "project:test"},
                now=lambda: now[0],
            )
            doc(
                "intro\n# 로그인 ###\n이메일로 접속\n## Kakao\n공개 <private>숨김</private>\n"
                "```\n# fenced\n```\n# Pay\nCard."
            )
            for folder in (".hidden", "node_modules", "venv", "target", "dist", "build"):
                (docs / folder).mkdir()
                (docs / folder / "skip.md").write_text("skip", encoding="utf-8")
            (docs / "large.txt").write_bytes(b"x" * 2_000_001)
            (docs / ".visible.txt").write_bytes(b"\xef\xbb\xbf# BOM\r\nvisible\r\n")
            # The previous worker's exact failing timestamp must always be exercised.
            os.utime(docs / ".visible.txt", ns=(1793853673447750500, 1793853673447750500))
            (docs / "binary.txt").write_bytes(b"a\0b\xff")
            for turn in range(8):
                now[0] = f"2026-11-05T10:0{turn}:00.000000"
                if turn == 2:
                    doc("intro\n# 로그인\n카카오로 접속\n# Pay\nCard.")
                elif turn == 3:
                    doc(
                        "intro\n# 로그인 ###\n이메일로 접속\n## Kakao\n"
                        "공개 <private>숨김</private>\n"
                        "```\n# fenced\n```\n# Pay\nCard."
                    )
                elif turn == 4:
                    (docs / "spec.md").unlink()
                elif turn == 5:
                    doc("# Long\n" + "paragraph 한글 " * 300 + "\n\n" + "next " * 900)
                elif turn == 6:
                    (docs / "nested").mkdir()
                    (docs / "nested/new.MARKDOWN").write_text(
                        "# New\npassword: sensitive123\n", encoding="utf-8"
                    )
                elif turn == 7:
                    (docs / "meeting.txt").write_bytes("# 회의\n점심은 파니니".encode("cp949"))
                with mock.patch(
                    "locale.getpreferredencoding", return_value="cp949" if turn == 7 else "utf-8"
                ):
                    rows += compare(capture, native)
                count += 1
        with coding.CodingMemoryStore(PROFILE / "coding.sqlite") as store:
            capture = coding.CodingMemoryCapture(
                workspace,
                store,
                project_id="project:test",
                session_id="session:test",
                state_dir=cs,
                now=lambda: now[0],
            )
            (workspace / "app.py").write_text(
                "class Box:\n    @property\n    def value(self):\n        return 1\n",
                encoding="utf-8",
            )
            (workspace / "no.py").write_bytes(b"binary\0ignored")
            (workspace / "large.rs").write_bytes(b"x" * (coding.MAX_SOURCE_BYTES + 1))
            for name in ("node_modules", "runs", "external", ".git", "envy"):
                (workspace / name).mkdir()
                (workspace / name / "skip.py").write_text("skip = 1\n", encoding="utf-8")
            rows += compare(capture, native, baseline=True)
            count += 1
            (workspace / "envy/pyvenv.cfg").write_text("home = x", encoding="utf-8")
            rng = random.Random(20261105)
            for turn in range(15):
                now[0] = f"2026-11-05T11:{turn:02}:00.000000"
                if turn == 0:
                    (workspace / "app.py").write_text(
                        "class Box:\n    @property\n    def value(self):\n        return 2\n\n"
                        "async def greet():\n    return '한글'\n",
                        encoding="utf-8",
                    )
                    (workspace / "new.yaml").write_text(
                        "password: secret123\r\nhost: db\r\n", encoding="utf-8"
                    )
                elif turn == 1:
                    (workspace / "app.py").unlink()
                elif turn == 2:
                    (workspace / "new.yaml").write_bytes(b"binary\0now")
                elif turn > 3:
                    (workspace / "fuzz.py").write_text(
                        "def f():\n"
                        + "".join(f"    x = {rng.randrange(5)}\n" for _ in range(250))
                        + "    return x",
                        encoding="utf-8",
                    )
                rows += compare(capture, native)
                count += 1
        print(
            f"watchers: {count} paired scans, {rows} complete table rows and "
            f"byte-equal manifests/blobs/patches; {native.calls} native calls",
            flush=True,
        )
    finally:
        native.close()


if __name__ == "__main__":
    main()
