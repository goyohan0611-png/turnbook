"""Imported first by every test module: Turnbook's per-user home (config, stores, Postgres hub)
becomes an empty temporary folder, so a test run never reads or writes a developer's own memory.

Once a developer's PC joined a shared hub, the tests' saves went into it and its 4,600 real lines
came back into the tests' answers: config.json under the real home was read by every test.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))   # this checkout, first

os.environ["TURNBOOK_HOME"] = tempfile.mkdtemp(prefix="graph-mind-test-home-")

# The apps' own folders too (~/.claude, ~/.codex, %APPDATA%/Claude, ...): with only TURNBOOK_HOME
# replaced, a capture test looked for the developer's real transcripts (2026-11-05). The user
# profile becomes an empty one; the public model cache and Python's user packages stay readable
# (models are not user data, and a re-download or a missing package would only break the run).
import site  # noqa: E402
import uuid  # noqa: E402

# initdb drops an elevated Windows runner's token. A mkdtemp profile has a
# user-only ACL there, so that token cannot load the cached PostgreSQL DLLs.
# Use the temp directory's inherited ACL for this synthetic app/runtime profile.
_profile = Path(tempfile.gettempdir()) / ("turnbook-test-profile-" + uuid.uuid4().hex)
_profile.mkdir()
os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
os.environ.setdefault("PYTHONUSERBASE", site.getuserbase())
for _name, _sub in (("HOME", ""), ("USERPROFILE", ""), ("APPDATA", "AppData/Roaming"),
                    ("LOCALAPPDATA", "AppData/Local"), ("XDG_CONFIG_HOME", ".config"),
                    ("XDG_DATA_HOME", ".local/share"), ("XDG_CACHE_HOME", ".cache"),
                    ("XDG_STATE_HOME", ".local/state"), ("XDG_RUNTIME_DIR", ".runtime"),
                    ("XDG_CONFIG_DIRS", ".config-dirs"), ("XDG_DATA_DIRS", ".data-dirs")):
    (_profile / _sub).mkdir(parents=True, exist_ok=True)
    os.environ[_name] = str(_profile / _sub)
# Tests opt into immutable local model files; never fetch a future release asset implicitly.
os.environ["TURNBOOK_LIBRARIAN_SOURCE"] = str(_profile / "librarian-source")
for _name in ("CODEX_HOME", "COPILOT_HOME", "CLAUDE_CONFIG_DIR", "GEMINI_CLI_HOME"):
    os.environ.pop(_name, None)
for _prefix in ("TURNBOOK_", "GRAPH_MIND_"):
    for _suffix in ("CONFIG", "FOLDER", "DB", "HOME"):
        if _prefix + _suffix != "TURNBOOK_HOME":
            os.environ.pop(_prefix + _suffix, None)
