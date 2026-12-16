"""Compare every supported app config with the Python installer in disposable profiles."""

from pathlib import Path
from unittest import mock
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile

from rust_sharing_native_check import ROOT, isolate


def main():
    with tempfile.TemporaryDirectory(prefix="turnbook-install-native-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        from turnbook import install

        home = Path(os.environ["USERPROFILE"])
        bin_dir = root / "native bin 한글"
        bin_dir.mkdir()
        for name in ("turnbook-mcp", "turnbook-hook"):
            (bin_dir / (name + ".exe")).write_bytes(b"fixture")
        # No discovery of installed applications outside this temporary profile.
        os.environ["PATH"] = (
            str(Path(sys.base_prefix) / "DLLs")
            + os.pathsep
            + str(Path(os.environ["SystemRoot"]) / "System32")
        )
        for name, folder, path, _, _ in install._other_apps(home):
            folder.mkdir(parents=True, exist_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            key = "servers" if name == "VS Code" else "mcpServers"
            path.write_text(
                json.dumps(
                    {
                        "keep": "한글",
                        key: {
                            "other": {"command": "foreign", "env": {"F": "stay"}},
                            "graph-mind-memory": {"command": "old", "env": {"MINE": "old"}},
                            "turnbook": {"env": {"MINE": "new", "CUSTOM": "keep"}},
                        },
                    }
                ),
                encoding="utf-8",
            )
        for folder in (
            home / ".claude",
            home / ".codex",
            *install._desktop_roots(home),
            home / "AppData/Local/Packages/Claude_fixture/LocalCache/Roaming/Claude",
            install._opencode_dir(home),
        ):
            folder.mkdir(parents=True, exist_ok=True)
        (home / ".claude.json").write_text('{"keep": 1}')
        (home / ".claude/settings.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "UserPromptSubmit": [
                            {"hooks": [{"command": "foreign hook"}]},
                            {"hooks": [{"command": "python -m graph_mind.hook old"}]},
                        ]
                    }
                }
            )
        )
        if os.name == "nt":
            import ctypes

            other = bin_dir / "turnbook-helper.exe"
            other.write_bytes(b"foreign fixture")
            entries = json.loads((home / ".claude/settings.json").read_text())
            for program in (bin_dir / "turnbook-hook.exe", other):
                buffer = ctypes.create_unicode_buffer(32768)
                if ctypes.windll.kernel32.GetShortPathNameW(str(program), buffer, len(buffer)):
                    entries["hooks"]["UserPromptSubmit"].append(
                        dict(hooks=[dict(command=buffer.value.replace("\\", "/") + " old event")])
                    )
            (home / ".claude/settings.json").write_text(json.dumps(entries))
        (home / ".codex/config.toml").write_text(
            "model='keep'\n[mcp_servers.'graph-mind-memory']\ncommand='old'\n"
            "[mcp_servers.'graph-mind-memory'.'env']\nOLD='x'\n"
            "[mcp_servers.\"graph-mind-memory.env\"]\ncommand='foreign-dot'\n"
            "[mcp_servers.other]\nurl='stay'\n",
            encoding="utf-8",
        )
        opencode = install._opencode_dir(home)
        (opencode / "opencode.json").write_text(
            json.dumps(
                dict(instructions=["foreign.md", "graph-mind.md"], mcp={"other": {"enabled": True}})
            )
        )
        (opencode / "plugins").mkdir()
        (opencode / "plugins/foreign.js").write_text("// stay")
        (opencode / "plugins/graph-mind.js").write_text("// old")

        def snapshot():
            return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

        def restore(files, dirs):
            resolved = root.resolve()
            assert resolved.parent == Path(tempfile.gettempdir()).resolve()
            assert resolved.name.startswith("turnbook-install-native-")
            assert not any(p.is_symlink() for p in root.rglob("*"))
            shutil.rmtree(resolved)
            resolved.mkdir()
            for relative in dirs:
                (resolved / relative).mkdir(parents=True, exist_ok=True)
            for relative, data in files.items():
                (resolved / relative).parent.mkdir(parents=True, exist_ok=True)
                (resolved / relative).write_bytes(data)

        finder = shutil.which

        def reference(remove=False, discover=False):
            locate = lambda name: bin_dir / f"{name}.exe"  # noqa: E731
            with (
                mock.patch.object(install, "native", side_effect=locate),
                mock.patch.object(
                    install.shutil,
                    "which",
                    side_effect=lambda name: finder(name) if discover and name == "codex" else None,
                ),
                mock.patch.object(install, "_stop_service", return_value=False),
                mock.patch("builtins.print"),
            ):
                if remove:
                    install.uninstall([])
                else:
                    install.agent_hooks(home)
                    install.claude_code(home)
                    install.claude_desktop(home)
                    install.codex(home)
                    install.opencode(home)
                    install.other_apps(home)

        def native(remove=False, extra=(), success=True):
            executable = ROOT / "native/core/target/release/turnbook-install.exe"
            command = [
                str(executable),
                "--home",
                str(home),
                "--bin-dir",
                str(bin_dir),
                "--python",
                sys.executable,
                "--yes",
                "--no-start",
                "--apps-only",
            ]
            if remove:
                command.append("--uninstall")
            command.extend(extra)
            result = subprocess.run(
                command,
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=45,
                creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            )
            if not success:
                assert result.returncode != 0
                return None
            assert result.returncode == 0, (result.stdout, result.stderr)
            return json.loads(result.stdout)

        baseline = snapshot()
        dirs = [p.relative_to(root) for p in root.rglob("*") if p.is_dir()]
        reference()
        expected = snapshot()
        reference()
        repeated = snapshot()
        assert repeated == expected, [str(p) for p in repeated if repeated[p] != expected.get(p)]
        restore(baseline, dirs)
        native()
        actual = snapshot()
        assert actual.keys() == expected.keys(), (
            actual.keys() - expected.keys(),
            expected.keys() - actual.keys(),
        )
        for path in expected:
            assert actual[path] == expected[path], (
                f"app file bytes differ: {path}",
                "\n".join(
                    list(
                        difflib.unified_diff(
                            expected[path].decode("utf-8").splitlines(),
                            actual[path].decode("utf-8").splitlines(),
                        )
                    )[:30]
                ),
            )
        native()
        assert snapshot() == actual, "native install is not idempotent"
        installed_dirs = [p.relative_to(root) for p in root.rglob("*") if p.is_dir()]
        reference(remove=True)
        removed = snapshot()
        restore(actual, installed_dirs)
        native(remove=True)
        after_remove = snapshot()
        assert after_remove == removed, {
            str(p): (after_remove.get(p), removed.get(p))
            for p in after_remove.keys() | removed.keys()
            if after_remove.get(p) != removed.get(p)
        }
        assert (opencode / "plugins/foreign.js").read_text() == "// stay"
        assert "foreign hook" in (home / ".claude/settings.json").read_text()
        restore(baseline, dirs)
        before = snapshot()
        native(extra=("--join", "gm1.e30"), success=False)
        assert snapshot() == before, "invalid join changed app files"
        # A discovered CLI changes only the generated guide, using the source's same text.
        (bin_dir / "codex.CMD").write_text("@exit /b 0\n")
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
        dynamic_baseline = snapshot()
        reference(discover=True)
        dynamic = snapshot()
        restore(dynamic_baseline, dirs)
        native()
        assert snapshot() == dynamic, "discovered-agent guide differs"
        print(
            f"PASS: {len(expected)} exact files across all supported apps; installs are "
            "idempotent, invalid joins write nothing, discovered guides agree and uninstall "
            "preserves foreign MCP entries, hooks, short-name executables and plugins"
        )


if __name__ == "__main__":
    main()
