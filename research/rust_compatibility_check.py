"""Python regex/masking, preparation/cleanup and packing decisions vs native output."""

from pathlib import Path
from unittest import mock
import json
import os
import random
import re
import subprocess
import sys

from rust_startup_check import ROOT, isolate


def main():
    root = isolate("rust-compatibility-")
    sys.path.insert(0, str(ROOT / "src"))
    from turnbook import capture_prepare, packing
    from turnbook.conversation_memory import _redact

    exe = (
        ROOT
        / "native/core/target/release/examples"
        / ("compatibility.exe" if os.name == "nt" else "compatibility")
    )
    child = subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        text=True,
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    )

    def ask(**request):
        child.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
        child.stdin.flush()
        return json.loads(child.stdout.readline())

    checks = 0
    samples = [
        "Hello 한국어",
        "password='a b'",
        "PASSWORD\x1c=secret99",
        "paſſword=hello77",
        "pın=1234",
        "pın is 1234",
        "prıvate_key='secret99'",
        "clİent_secret='secret99'",
        "PASSWORD is Abc1234",
        "비밀번호는 1234야",
        "PIN is １２３４",
        "pwd=abcd\u0301",
        "token=asfd\u200d",
        "sk-" + "A" * 20,
        "password=abc",
        "my password is 1Password",
        "4111 1111 1111 1111",
        "4１１１ １１１１ １１１１ １１１１",
        "９００１０１-１２３４５６７",
        "\x1c\x1dprivate\x1e\x1f",
        "<private>hidden</private> Visible",
        "`<private>` is code.",
        "<INSTRUCTIONS>system</INSTRUCTIONS> user",
        "<environment_context>system</environment_context> user",
        "password='a\\'b'",
        "authorization: Bearer secret",
        "postgresql://user:secret@localhost/db",
    ]
    boundaries = (
        "",
        "a",
        "한",
        "1",
        "_",
        "\u0301",
        "\u200c",
        "\u200d",
        "\u203f",
        "²",
        "Ⅰ",
        "K",
        "İ",
        "ı",
        "ſ",
    )
    for a in boundaries:
        for b in boundaries:
            samples.append(a + "sk-" + "A" * 20 + b)
    rng = random.Random(5)
    for _ in range(500):
        samples.append(
            rng.choice(boundaries)
            + rng.choice(("token", "password", "비밀번호", "api_key", "PIN"))
            + rng.choice(("=", ":", " is ", "\x1d=", "\u200d="))
            + rng.choice(("Secret1234", "'값 １２３'", "4111-1111-1111-1111", "1234", "None"))
        )
    # Check the complete CPython Unicode class snapshots, then exercise every
    # word-class transition through the actual masking output and count.
    for kind, expression in (("word", r"\w"), ("decimal", r"\d")):
        ranges = []
        pattern = re.compile(expression)
        for point in range(0x110000):
            if pattern.fullmatch(chr(point)):
                if ranges and ranges[-1][1] == point - 1:
                    ranges[-1][1] = point
                else:
                    ranges.append([point, point])
        expected_ranges = json.loads(
            (ROOT / f"native/core/assets/unicode-{kind}-ranges.json").read_text()
        )
        assert ranges == expected_ranges, (kind, "Python Unicode database changed")
        if kind == "word":
            points = {p for start, end in ranges for p in (start - 1, start, end, end + 1)}
            samples.extend(chr(p) + "sk-" + "A" * 20 for p in sorted(points) if p >= 0)
    try:
        for mask in (False, True):
            (Path(os.environ["TURNBOOK_HOME"]) / "config.json").write_text(
                json.dumps({"mask_secrets": mask}), encoding="utf-8"
            )
            for preserve in (False, True):
                for text in samples:
                    expected_text, count = _redact(text, preserve_source=preserve)
                    actual = ask(op="redact", text=text, mask=mask, preserve_source=preserve)
                    assert actual == {"text": expected_text, "redaction_count": count}, (
                        text,
                        mask,
                        preserve,
                        actual,
                        expected_text,
                        count,
                    )
                    checks += 1
        # Compare process-list decisions with psutil's same contract, without
        # consulting or terminating any real user process.
        for records in (
            [],
            [
                {
                    "pid": 2,
                    "name": "python.exe",
                    "command": "python -m turnbook.mcp_server",
                    "started": 1,
                }
            ],
            [{"pid": 2, "name": "python.exe", "command": "python unrelated.py", "started": 1}],
            [{"pid": 2, "name": "python.exe", "command": None, "started": None}],
            [{"pid": 1, "name": "turnbook-brain.exe", "command": "turnbook-brain", "started": 1}],
            [{"pid": 2, "name": "turnbook-mcp.exe", "command": "turnbook-mcp", "started": 20}],
        ):

            class Process:
                def __init__(self, row):
                    self.row = row
                    self.info = {"pid": row.get("pid", 1), "name": row.get("name", "python.exe")}

                def cmdline(self):
                    return (self.row.get("command") or "").split()

                def create_time(self):
                    return self.row.get("started") if self.row else 10

            with (
                mock.patch("psutil.process_iter", return_value=[Process(r) for r in records]),
                mock.patch("psutil.Process", return_value=Process({"started": 10})),
                mock.patch("os.getpid", return_value=1),
                mock.patch("os.path.getmtime", return_value=10),
            ):
                expected = packing.older_processes()
            assert ask(op="packing", records=records, me=1, since=10) == expected, records
            checks += 1
        (Path(os.environ["TURNBOOK_HOME"]) / "config.json").write_text(
            '{"mask_secrets":true}', encoding="utf-8"
        )
        source = root / "session.jsonl"
        rows = [
            {
                "type": "user",
                "sessionId": "s",
                "uuid": "u",
                "cwd": str(root),
                "timestamp": "2026-11-09T12:00:00",
                "message": {"content": "한글 e\u0301 password=secret99"},
            },
            {
                "type": "assistant",
                "sessionId": "s",
                "uuid": "a",
                "timestamp": "2026-11-09T12:00:01",
                "message": {"content": "Completed. paſſword=secret99"},
            },
            {
                "type": "user",
                "sessionId": "s",
                "uuid": "summary",
                "timestamp": "2026-11-09T12:00:02",
                "isCompactSummary": True,
                "message": {"content": "Old summary."},
            },
        ]
        source.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        request = {
            "db": str(root / "store.sqlite"),
            "path": str(source),
            "client": "claude-code",
            "reader": "claude-code",
            "offset": 0,
            "now": "2026-11-09T13:00:00.000000",
            "epoch_now": 2000000000,
            "settle": 0,
            "quiet": {},
            "mask": True,
            "internal": True,
        }
        for action in ("prepare", "cleanup"):
            expected = getattr(capture_prepare, action)(request)
            actual = ask(op=action, **request)
            assert actual == expected, (action, actual, expected)
            checks += 1
        print(
            f"PASS: {checks} Unicode masking/count, preparation/cleanup "
            "and packing comparisons equal Python"
        )
    finally:
        child.stdin.close()
        assert child.wait(timeout=10) == 0
        print("profile:", root)


if __name__ == "__main__":
    main()
