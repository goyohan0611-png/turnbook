"""Native login registration/removal and default capture configuration vs Python."""

from pathlib import Path
from unittest import mock
import argparse
import json
import os
import plistlib
import subprocess
import sys

from rust_startup_check import ROOT, isolate


def main():
    parser = argparse.ArgumentParser()
    for name in ("tokenizer", "onnx", "ort"):
        parser.add_argument("--" + name, required=True, type=Path)
    opts = parser.parse_args()
    root = isolate("rust-install-bootstrap-")
    sys.path.insert(0, str(ROOT / "src"))
    from turnbook import install
    from turnbook.automatic_capture import default_config_path

    binary = (
        ROOT
        / "native/core/target/release"
        / ("turnbook-install.exe" if os.name == "nt" else "turnbook-install")
    )

    def run(*args, skip_model=True):
        result = subprocess.run(
            [
                str(binary),
                "--service-only",
                "--no-start",
                *(["--skip-model"] if skip_model else []),
                *args,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=45,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    def link(path):
        if os.name == "nt":
            literal = "'" + str(path).replace("'", "''") + "'"
            script = (
                "$s=(New-Object -ComObject WScript.Shell).CreateShortcut("
                + literal
                + "); @{target=$s.TargetPath;args=$s.Arguments;"
                "cwd=$s.WorkingDirectory}|ConvertTo-Json -Compress"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
                timeout=15,
            )
            return json.loads(result.stdout)
        if sys.platform == "darwin":
            return plistlib.loads(path.read_bytes())
        return path.read_text(encoding="utf-8")

    with mock.patch.object(install, "native", return_value=None):
        install.capture_service(start=False)
    config = json.loads(default_config_path().read_text(encoding="utf-8"))
    item = install._login_item()
    expected = link(item)
    item.unlink()
    default_config_path().unlink()
    first = run()
    native_config = json.loads(default_config_path().read_text(encoding="utf-8"))
    assert native_config == config, (native_config, config)
    actual = link(item)
    if os.name == "nt":
        assert Path(actual["target"]).name.lower() == "turnbook-brain.exe"
        assert "--service run" in actual["args"] and "--turnbook-home" in actual["args"]
        assert actual["cwd"] == expected["cwd"]
    elif sys.platform == "darwin":
        for field in ("Label", "RunAtLoad", "WorkingDirectory"):
            assert actual[field] == expected[field]
        assert actual["ProgramArguments"][-2:] == ["--service", "run"]
    else:
        assert "turnbook-brain" in actual and "--service run" in actual
        for line in expected.splitlines():
            if not line.startswith("Exec="):
                assert line in actual
    assert first["native_service"]["service"]["status"] == "NOT_STARTED"
    assert not (Path(os.environ["TURNBOOK_HOME"]) / "automatic-capture/service.pid").exists()
    run()
    assert link(item) == actual
    removed = run("--uninstall")
    assert removed["removed"] and not item.exists()
    assert default_config_path().exists(), "uninstall preserves memory/configuration"
    from turnbook.local_embedder import GEMMA, model_files

    model = root / "model"
    for source, name in (
        (opts.tokenizer, "tokenizer.json"),
        (opts.onnx, "onnx/model_q4.onnx"),
        (Path(str(opts.onnx) + "_data"), "onnx/model_q4.onnx_data"),
    ):
        target = model / name
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source.resolve(strict=True), target)
    os.environ["TURNBOOK_MODEL"] = "gemma"
    os.environ["TURNBOOK_MODEL_DIR"] = str(model)
    os.environ["ORT_DYLIB_PATH"] = str(opts.ort.resolve(strict=True))
    prepared = run(skip_model=False)["native_service"]
    assert prepared["status"] == "READY" and prepared["model"] == GEMMA, prepared
    _, filenames = model_files(GEMMA)
    assert [Path(prepared[k]) for k in ("tokenizer", "onnx")] == [model / p for p in filenames]
    assert Path(prepared["runtime"]) == opts.ort.resolve()
    assert prepared["service"]["status"] == "NOT_STARTED"
    assert item.is_file()
    run("--uninstall")
    assert not item.exists()
    print(
        "PASS: native login registration, Python-equivalent capture config, "
        "repeated install, full model/ORT preparation, no-start and removal"
    )
    print("profile:", root)


if __name__ == "__main__":
    main()
