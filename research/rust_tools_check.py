"""Compare core MCP results with BrainService on disposable stores (never user memory)."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
HOME = Path(tempfile.mkdtemp(prefix="rust-tools-check-"))
os.environ.update(TURNBOOK_HOME=str(HOME), TURNBOOK_DB=str(HOME / "brain.sqlite"))
for key in ("TURNBOOK_FOLDER", "TURNBOOK_CONFIG"):
    os.environ.pop(key, None)
import onnxruntime  # noqa: E402
from turnbook.brain_service import BrainService, Client  # noqa: E402
from turnbook.local_embedder import chosen_model, model_paths  # noqa: E402
from turnbook.work_state import WorkState  # noqa: E402

EXE = ROOT / "native/core/target/release" / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
FOLDER = "C:/Work/Calc"


def main():
    db = HOME / "brain.sqlite"
    service = BrainService(db).start()
    python = Client()
    python.ask(op="tool", name="brain_work_status", args={"workspace": FOLDER})
    python.close()
    model = chosen_model()
    tokenizer, onnx = model_paths(model)
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi/onnxruntime.dll")}
    core = subprocess.Popen([str(EXE), "--db", str(db), "--model", model,
                             "--tokenizer", tokenizer, "--onnx", onnx], stdin=subprocess.PIPE, env=env)
    rust = None
    checks = []

    def compare(label, **args):
        request = dict(op="tool", db=str(db), name="brain_work_status", args=args)
        expected = python.ask(**request)["result"]
        actual = rust.ask(**request)["result"]
        # Includes byte equality of the SDK's text JSON, as well as all structured fields.
        same = actual == expected
        checks.append(same)
        print(label, "same" if same else "DIFF", flush=True)
        if not same:
            print("Python:", json.dumps(expected, ensure_ascii=False))
            print("Rust:", json.dumps(actual, ensure_ascii=False))

    try:
        began = time.monotonic()
        while not (HOME / "core.json").exists():
            if core.poll() is not None or time.monotonic() - began > 60:
                raise RuntimeError("core did not start")
            time.sleep(.05)
        rust = Client(path=HOME / "core.json")
        python = Client()
        compare("empty board", workspace=FOLDER)
        with WorkState(db) as work:
            for task in ("impl", "docs"):
                work.change("assign", FOLDER, task=task, agent="codex", expected_revision=0,
                            objective="한국어 " + task, next_action="run tests")
        compare("folder tasks", workspace=FOLDER)
        compare("normalized workspace", workspace="c:\\work\\other\\..\\calc\\")
        compare("open elsewhere", workspace="C:/Other")
        compare("task found", workspace=FOLDER, task="impl")
        compare("task missing", workspace=FOLDER, task="missing")
        for task in ("bad name", "", "한글", "a" * 81, "-bad"):
            compare("invalid task " + repr(task), workspace=FOLDER, task=task)
        compare("relative workspace", workspace="relative/path")
        python.ask(op="tool", name="brain_remember", args={
            "content": "모든 답변은 한국어로 해.", "memory_type": "rule"})
        compare("with rules", workspace=FOLDER)
        with WorkState(db) as work:
            for task in ("impl", "docs"):
                work.change("clear", FOLDER, task=task, agent="codex", expected_revision=1)
            work.change("assign", "C:/Other", agent="codex", expected_revision=0,
                        objective="elsewhere", next_action="continue")
        compare("none open in folder", workspace=FOLDER)
        # The read-only core cannot migrate an old/missing board. Do not claim it is empty.
        with WorkState(db) as work:
            work.db.execute("DROP TABLE work_items")
        answer = rust.ask(op="tool", name="brain_work_status", args={"workspace": FOLDER})
        checks.append(answer.get("error") == "unsupported_tool")
        print("board schema delegated", "same" if checks[-1] else "DIFF", flush=True)
    finally:
        python.close()
        if rust:
            rust.close()
        core.stdin.close()
        core.wait(10)
        service.listener.close()
    print(f"{sum(checks)}/{len(checks)} equal")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
