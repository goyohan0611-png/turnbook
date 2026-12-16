"""Audit native runtime boundaries and the remaining optional Python inventory.

This static check complements rust_no_python_check.py; executing that acceptance
 test is required to establish behavior with an unreachable Python runtime.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = {
    "research-training": ("research/rust_no_python_check.py", "def main():"),
    "fallback": ("native/src/mcp.rs", 'command.args(["-m", "turnbook.capture_cli", "run"])'),
}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def main():
    doc = read("docs/design/rust.md")
    current = doc.split("<!-- python-runtime-inventory:start -->", 1)[1].split(
        "<!-- python-runtime-inventory:end -->", 1
    )[0]
    for category, (path, marker) in DEPENDENCIES.items():
        assert f"`{category}`" in current and f"`{path}`" in current, category
        assert marker in read(path), (category, path)
    front = read("native/src/mcp.rs")
    native_first = front.split('let python = match std::env::var("TURNBOOK_PYTHON")', 1)[0]
    assert 'c.args(["--service","start"])' in native_first
    assert 'v["core"]==true' in native_first and "return;" in native_first
    for path in (
        "native/core/src/service.rs",
        "native/core/src/bootstrap.rs",
        "native/core/src/ort_runtime.rs",
        "native/core/src/metadata.rs",
    ):
        assert "turnbook.capture_cli" not in read(path), path
    writes = read("native/core/src/writes.rs")
    for removed in ('"op":"write_support"', '"op":"write_maintenance"'):
        assert removed not in writes, removed
    for path in ("native/core/src/redact.rs", "native/core/src/capture_loop.rs"):
        assert "capture_compat" not in read(path), path
        assert "capture_sharing" not in read(path), path
    ort = read("native/core/src/ort_runtime.rs")
    assert 'const VERSION:&str="1.23.2"' in ort
    assert "ORT_CHECKSUM_MISMATCH" in ort and "onnxruntime.__file__" not in ort
    lib = read("native/core/src/lib.rs")
    for module in (
        "service",
        "bootstrap",
        "ort_runtime",
        "metadata",
        "code_activity",
        "python_regex",
        "json_compat",
        "packing",
        "autostart",
        "install_bootstrap",
    ):
        assert f"pub mod {module};" in lib, module
    assert "pub mod capture_compat;" not in lib
    assert "crate::install_bootstrap::complete" in read("native/core/src/installer.rs")
    plugin = read("src/turnbook/opencode_plugin.js")
    assert "if (HOOK && existsSync(HOOK))" in plugin and "if (!PYTHON)" in plugin
    assert plugin.index('execFile(HOOK, ["opencode", "recall"]') < plugin.index("execFile(PYTHON")
    workflow = read(".github/workflows/publish.yml")
    for binary in (
        "turnbook-brain",
        "turnbook-hub",
        "turnbook-install",
        "turnbook-uninstall",
        "turnbook-view",
    ):
        assert f"--bin {binary}" in workflow and f"release/{binary}*" in workflow, binary
    assert 'os.environ.get("TURNBOOK_UNDERSTAND")' in read("src/turnbook/mcp_server.py")
    assert '"name": "brain_understand"' not in read("native/tools.json")
    assert "rust_no_python_check.py" in current
    print(
        "PASS: native startup/bootstrap/maintenance/compatibility/install/OpenCode boundaries; "
        "remaining Python inventory is research/training and optional fallback/pip entrypoints; "
        "runtime behavior is checked separately by rust_no_python_check.py"
    )


if __name__ == "__main__":
    main()
