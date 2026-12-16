"""Pip launchers select the native supervisor when core is enabled and installed."""

import _isolate  # noqa: F401
from pathlib import Path
import tempfile
from unittest import mock

from turnbook import automatic_capture, capture_cli


def test_ensure_service_starts_native_supervisor():
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory) / "state"
        binary = Path(directory) / "turnbook-brain.exe"
        with (
            mock.patch("turnbook.core.enabled", return_value=True),
            mock.patch("turnbook.core.binary", return_value=binary),
            mock.patch.object(automatic_capture, "default_service_state_dir", return_value=state),
            mock.patch.object(automatic_capture, "running_service", return_value=None),
            mock.patch("subprocess.Popen") as popen,
        ):
            popen.return_value.pid = 123
            assert automatic_capture.ensure_service()
            assert popen.call_args.args[0] == [str(binary), "--service", "run"]
            assert (state / "service.pid").read_text().strip() == "123"


def test_capture_console_script_forwards_native_lifetime_options():
    with (
        mock.patch("turnbook.core.enabled", return_value=True),
        mock.patch("turnbook.core.binary", return_value=Path("native-brain")),
        mock.patch("subprocess.call", return_value=0) as call,
    ):
        assert (
            capture_cli.main(["--config", "selected.json", "--state-dir", "selected-state", "run"])
            == 0
        )
        assert call.call_args.args[0] == [
            "native-brain",
            "--service",
            "run",
            "--state-dir",
            "selected-state",
            "--capture-config",
            "selected.json",
        ]
