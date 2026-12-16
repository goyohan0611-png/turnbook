"""The core's session start and rules (native/core session.rs, stage 2) against Python's
hook.left_off and mcp_server.user_rules on a throwaway store: rules replaced, withdrawn and
project-scoped; tasks on the board in one folder; the last sessions of two apps in it; events
from a new session, /clear, a resumed one, other spellings of the folder, a POSIX path.

    python research/rust_session_check.py
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
HOME = Path(tempfile.mkdtemp(prefix="session-check-"))
os.environ.update(TURNBOOK_HOME=str(HOME), TURNBOOK_DB=str(HOME / "brain.sqlite"))
import onnxruntime  # noqa: E402
from turnbook.brain_service import BrainService, Client  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.hook import left_off  # noqa: E402
from turnbook.local_embedder import chosen_model, model_paths  # noqa: E402
from turnbook.mcp_server import user_rules  # noqa: E402
from turnbook.work_state import WorkState  # noqa: E402

EXE = ROOT / "native" / "core" / "target" / "release" / ("turnbook-brain" + (".exe" if os.name == "nt" else ""))
FOLDER = "C:\\Work\\Calc"


def main():
    db = Path(os.environ["TURNBOOK_DB"])
    service = BrainService(db).start()
    client = Client()
    tool = lambda name, **args: client.ask(op="tool", name=name, args=args)
    tool("brain_remember", content="모든 답변은 한국어로 해.", memory_type="rule")
    tool("brain_remember", content="Answer briefly.", memory_type="rule", about="user",
         attribute="reply length")
    time.sleep(0.01)
    tool("brain_remember", content="Answer in detail now.", memory_type="preference",
         about="user", attribute="reply length")        # a newer non-rule version: no longer a rule
    tool("brain_remember", content="Start every reply with [턴북].   Always.", memory_type="rule")
    tool("brain_remember", content="Only in this project: use tabs.", memory_type="rule",
         scope="project:calc")
    with WorkState(db) as work:
        work.change("assign", FOLDER, agent="claude-code", expected_revision=0, task="impl",
                    objective="calc.py: add and sub", next_action="write sub(a, b)",
                    checks=["python -m unittest"], references=["calc.py", "test_calc.py"])
        work.change("assign", FOLDER, agent="claude-code", expected_revision=0, task="docs",
                    objective="README usage", next_action="")
    with ConversationMemoryStore(db) as store:
        for i, (app, session, role, text) in enumerate([
                ("claude-code", "A", "user", "add 함수 만들어줘"),
                ("claude-code", "A", "assistant", "calc.py에 add를 썼어요.\n\n다음은   sub."),
                ("codex", "B", "user", "이어서 해줘 " + "긴 메시지 " * 80),
                ("codex", "B", "assistant", "sub 추가 완료, 테스트 통과")]):
            when = f"2026-11-04T1{i}:00:00"
            store.record({"turn_id": f"t{i}", "client": app, "client_session_id": session,
                          "scope": "global", "role": role, "content_redacted": text,
                          "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
                          "source_path": "s.jsonl", "source_ordinal": i, "happened_at": when,
                          "known_at": when, "cwd": FOLDER if i != 3 else "c:/work/calc/"})
    client.close()
    service.listener.close()
    model = chosen_model()
    tokenizer, onnx = model_paths(model)
    env = {**os.environ, "PATH": str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"],
           "ORT_DYLIB_PATH": str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll")}
    core = subprocess.Popen([str(EXE), "--db", str(db), "--model", model, "--tokenizer", tokenizer,
                             "--onnx", onnx], stdin=subprocess.PIPE, env=env)
    info = HOME / "core.json"
    began = time.monotonic()
    while not info.exists():
        if core.poll() is not None or time.monotonic() - began > 60:
            sys.exit(f"the core did not start (exit {core.poll()})")
        time.sleep(0.05)
    rust = Client(path=info)
    events = [{"cwd": FOLDER, "session_id": "new", "source": "startup"},
              {"cwd": "c:/work/calc", "session_id": "new", "source": "clear"},
              {"cwd": "C:\\Work\\.\\Other\\..\\Calc\\", "session_id": "new"},
              {"cwd": FOLDER, "session_id": "B", "source": "startup", "_turnbook_client": "codex"},
              {"cwd": FOLDER, "session_id": "new", "source": "resume"},
              {"cwd": "/home/u/calc", "session_id": "new", "source": "startup"},
              {"cwd": "relative/path", "session_id": "x"}, {"session_id": "x"}]
    same = 0
    for event in events:
        try:
            python = left_off(event, db)
        except ValueError:          # the hook adds nothing then (its error is swallowed)
            python = ""
        native = rust.ask(op="session", event=event, db=str(db))["text"]
        same += python == native
        print(f"{json.dumps(event, ensure_ascii=False)[:70]:72} {'same' if python == native else 'DIFF'}"
              f" ({len(python)} chars)")
        if python != native:
            print("  python:", python[:400].replace(chr(10), " | "))
            print("  rust:  ", native[:400].replace(chr(10), " | "))
    rules_same = user_rules(db) == rust.ask(op="rules", db=str(db))["text"]
    print("rules", "same" if rules_same else "DIFF", repr(user_rules(db))[:200])
    other = rust.ask(op="session", event=events[0], db=str(HOME / "other.sqlite"))
    print("another store refused:", other.get("error"))
    rust.close()
    # the native hook itself, with no Python service running: straight from the core
    hook = ROOT / "native" / "target" / "release" / ("turnbook-hook" + (".exe" if os.name == "nt" else ""))
    hook_env = {**env, "TURNBOOK_DB": str(db), "USERPROFILE": str(HOME), "HOME": str(HOME)}
    started = subprocess.run([str(hook), "claude-code", "SessionStart"], env=hook_env, timeout=10,
                             input=json.dumps(events[0]).encode(), capture_output=True)
    given = json.loads(started.stdout or b"{}").get("hookSpecificOutput", {}).get("additionalContext")
    hook_ok = given == left_off(events[0], db)
    # Keep this the first context request: warming the core from this checker would hide
    # a cold-index regression that makes the real hook miss its three-second deadline.
    hook_began = time.monotonic()
    asked = subprocess.run([str(hook), "claude-code", "UserPromptSubmit"], env=hook_env, timeout=10,
                           input=json.dumps({"prompt": "add 함수 어디까지 했지?"}).encode(),
                           capture_output=True)
    memory = json.loads(asked.stdout or b"{}").get("hookSpecificOutput", {}).get("additionalContext", "")
    hook_ok &= "calc.py" in memory
    print("native hook from the core alone:", "ok" if hook_ok else "BAD",
          f"({len(memory)} chars of memory, {time.monotonic() - hook_began:.2f} s)")
    core.stdin.close()
    core.wait(10)
    ok = same == len(events) and rules_same and other.get("error") == "other_store" and hook_ok
    print(f"{same}/{len(events)} session packets the same" + ("" if ok else "  DIFFERENT"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
