"""The Rust hook (native/, turnbook-hook) does what turnbook.hook does: the same records (with
<private> left out, a reply once, the forget marker), the same answers per app, from the brain
service. Skipped when the binary is not built."""
import _isolate  # noqa: F401  (first: never touch the real ~/.turnbook)
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "native" / "target" / "release" / (
    "turnbook-hook.exe" if os.name == "nt" else "turnbook-hook")


@unittest.skipUnless(BINARY.exists(), "native hook not built")
class NativeHookTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.user = Path(tempfile.mkdtemp())             # a user profile with no settings
        self.env = {**os.environ, "TURNBOOK_HOME": str(self.home), "USERPROFILE": str(self.user),
                    "HOME": str(self.user)}
        self.service = None

    def tearDown(self):
        if self.service:
            self.service.listener.close()

    def run_hook(self, *args, event=None):
        began = time.monotonic()
        done = subprocess.run([str(BINARY), *args], input=json.dumps(event or {}).encode(),
                              capture_output=True, env=self.env, timeout=10)
        return json.loads(done.stdout or b"{}"), time.monotonic() - began

    def records(self, agent, session):
        path = self.home / "hooks" / agent / f"{session}.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]

    def serve(self):
        from turnbook import brain_service
        os.environ["TURNBOOK_HOME"] = str(self.home)
        self.service = brain_service.BrainService(self.home / "brain.sqlite").start()
        self.service.lend(object(), lambda message: "MEMORY for " + message)

    def test_opencode_gets_the_rules_and_the_memory_as_plain_text(self):
        self.serve()
        from turnbook import brain_service
        client = brain_service.Client()
        client.ask(op="tool", name="brain_remember",
                   args={"content": "Answer in Korean.", "memory_type": "rule"})
        client.close()
        done = subprocess.run([str(BINARY), "opencode", "recall"], input="배포 언제?".encode(),
                              capture_output=True, env=self.env, timeout=10)
        text = done.stdout.decode("utf-8")
        self.assertIn("Answer in Korean.", text)
        self.assertTrue(text.endswith("MEMORY for 배포 언제?"))

    def test_a_slow_memory_never_holds_the_message_past_the_deadline(self):
        """The 3 s hold while the answer is awaited too, not only while connecting."""
        self.serve()
        self.service.lend(object(), lambda message: time.sleep(5) or "late")
        answer, took = self.run_hook("claude-code", "UserPromptSubmit",
                                     event={"prompt": "what did we decide?"})
        self.assertEqual(answer, {})
        self.assertLess(took, 4.0)

    def test_what_gemini_says_is_recorded_as_the_python_hook_does(self):
        said = {"session_id": "s/1", "cwd": "C:/p",
                "prompt": "launch Friday <private>card 1234</private> confirmed"}
        self.run_hook("gemini-cli", "BeforeAgent", event=said)
        reply = {"session_id": "s/1", "prompt_response": "Noted: Friday."}
        self.run_hook("gemini-cli", "AfterAgent", event=reply)
        self.run_hook("gemini-cli", "AfterAgent", event=reply)       # fired again: once
        self.run_hook("gemini-cli", "AfterTool", event={"session_id": "s/1",
                                                        "tool_name": "mcp_turnbook_brain_forget"})
        lines = self.records("gemini-cli", "s1")                       # the "/" left out
        self.assertEqual([r["type"] for r in lines], ["user", "assistant", "assistant"])
        self.assertEqual(lines[0]["message"]["content"], "launch Friday \n confirmed")
        self.assertNotIn("1234", json.dumps(lines))
        self.assertEqual(lines[1]["message"]["content"], "Noted: Friday.")
        self.assertEqual(lines[2]["message"]["content"][0]["name"], "mcp_turnbook_brain_forget")
        self.assertTrue(lines[0]["timestamp"].endswith("Z"))
        self.assertEqual(len(lines[0]["uuid"]), 36)

    def test_each_app_gets_the_memory_in_its_own_shape(self):
        self.serve()
        answer, took = self.run_hook("claude-code", "UserPromptSubmit",
                                     event={"prompt": "where were we?"})
        self.assertEqual(answer["hookSpecificOutput"]["additionalContext"],
                         "MEMORY for where were we?")
        self.assertLess(took, 1.5)
        copilot, _ = self.run_hook("copilot-cli", "userPromptTransformed",
                                   event={"prompt": "q", "transformedPrompt": "Q!"})
        self.assertEqual(copilot["modifiedTransformedPrompt"], "Q!\n\nMEMORY for q")
        gemini, _ = self.run_hook("gemini-cli", "BeforeAgent", event={"prompt": "hi"})
        self.assertEqual(gemini["hookSpecificOutput"]["hookEventName"], "BeforeAgent")
        self.assertEqual(self.run_hook("gemini-cli", "AfterAgent",
                                       event={"prompt_response": "ok"})[0], {})

    def test_no_service_means_nothing_added_and_no_wait(self):
        answer, took = self.run_hook("codex", "UserPromptSubmit", event={"prompt": "hello"})
        self.assertEqual(answer, {})
        self.assertLess(took, 1.0)

    def test_the_plugins_copy_is_silent_when_the_installer_hook_is_there(self):
        self.serve()
        settings = self.user / ".claude"
        settings.mkdir()
        command = '"C:/tb/turnbook-hook.exe" claude-code UserPromptSubmit'
        (settings / "settings.json").write_text(json.dumps({"hooks": {"UserPromptSubmit": [
            {"hooks": [{"type": "command", "command": command}]}]}}), encoding="utf-8")
        plugin, _ = self.run_hook("claude-code", "UserPromptSubmit", "plugin",
                                  event={"prompt": "hi"})
        self.assertEqual(plugin, {})
        installer, _ = self.run_hook("claude-code", "UserPromptSubmit", event={"prompt": "hi"})
        self.assertIn("hookSpecificOutput", installer)


if __name__ == "__main__":
    unittest.main()
