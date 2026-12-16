"""Installed OpenCode plugin: native front vs the preserved missing-binary fallback."""

import json
import os
import shutil
import subprocess

from rust_startup_check import ROOT, isolate


def main():
    node = shutil.which("node")
    assert node, "Node is needed to exercise the OpenCode host interface"
    root = isolate("rust-opencode-")
    source = (ROOT / "src/turnbook/opencode_plugin.js").read_text(encoding="utf-8")
    front = (
        ROOT
        / "native/core/target/release/examples"
        / ("opencode_front.exe" if os.name == "nt" else "opencode_front")
    )
    packet = "The user's rules: Korean.\n\nTurnbook memory: planted cobalt hydrangeas."
    program = root / "driver.mjs"
    program.write_text(
        """
import { readFileSync } from 'node:fs';
const RealDate = Date;
globalThis.Date = class extends RealDate {
  constructor(...args) { super(...(args.length ? args : ['2026-11-09T12:00:00Z'])); }
};
const plugin = await import(process.argv[2]);
const handlers = await plugin.GraphMindPlugin({ directory: process.argv[3] });
await handlers['chat.message']({sessionID:'session',messageID:'u'}, {
  message:{id:'u'},parts:[{type:'text',text:'Garden <private>hidden</private> question'}]
});
const system = {system:[]};
await handlers['experimental.chat.system.transform']({sessionID:'session'},system);
await handlers.event({event:{type:'message.part.updated',properties:{
  part:{id:'part',messageID:'a',type:'text',text:'Answered.'}
}}});
await handlers.event({event:{type:'message.updated',properties:{
  info:{id:'a',sessionID:'session',role:'assistant',time:{completed:1794225600000}}
}}});
console.log(JSON.stringify(system));
""",
        encoding="utf-8",
    )
    observed = []
    for native in (False, True):
        folder = root / ("native" if native else "fallback")
        folder.mkdir()
        transcript = folder / "transcripts"
        module = folder / "plugin.mjs"
        module.write_text(
            source.replace("__PYTHON__", json.dumps(str(front)))
            .replace("__HOOK__", json.dumps(str(front)) if native else "null")
            .replace("__TRANSCRIPTS__", json.dumps(str(transcript))),
            encoding="utf-8",
        )
        trace = folder / "trace.json"
        result = subprocess.run(
            [node, str(program), module.as_uri(), str(root / "workspace")],
            env={
                **os.environ,
                "TURNBOOK_PLUGIN_TRACE": str(trace),
                "TURNBOOK_PLUGIN_PACKET": packet,
                "TURNBOOK_PLUGIN_ALLOW_FALLBACK": "0" if native else "1",
            },
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        output = json.loads(result.stdout)
        assert output == {"system": [packet]}, output
        invocation = json.loads(trace.read_text(encoding="utf-8"))
        assert invocation["args"][:2] == (
            ["opencode", "recall"] if native else ["-c", invocation["args"][1]]
        )
        rows = [
            json.loads(line)
            for line in (transcript / "session.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert "hidden" not in json.dumps(rows) and len(rows) == 2
        observed.append((output, rows, invocation["input"]))
    assert observed[0] == observed[1]
    print(
        "PASS: OpenCode native packet/rules, transcript privacy and assistant capture "
        "equal fallback behavior; installed native path cannot execute Python inject"
    )
    print("profile:", root)


if __name__ == "__main__":
    main()
