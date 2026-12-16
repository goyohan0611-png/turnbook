import _isolate  # noqa: F401  (first: never touch the real ~/.turnbook)
from unittest import mock
import os
import tempfile
import unittest

from turnbook import librarian, local_embedder


def turn(n, text):
    return {"turn_id": f"t{n}", "role": "user", "content": text,
            "happened_at": f"2026-05-0{n}T10:00:00"}


class LibrarianTests(unittest.TestCase):
    def test_the_first_candidates_go_in_its_order_the_rest_stay(self):
        turns = [turn(n, f"text {n}") for n in range(1, 6)]
        with mock.patch.object(librarian, "scores", lambda q, texts: [0.1, 0.9, 0.5]):
            got = librarian.reorder("q", turns, top=3)
        self.assertEqual([t["turn_id"] for t in got], ["t2", "t3", "t1", "t4", "t5"])
        self.assertIn("[2026-05-02] user: text 2", librarian.text_of(turns[1]))

    def test_no_librarian_leaves_the_search_order(self):
        """No model files, an older service, an error or a wrong count: the order as found."""
        turns = [turn(n, f"text {n}") for n in range(1, 4)]
        for answer in (None, [1.0], RuntimeError("broken")):
            fake = (mock.Mock(side_effect=answer) if isinstance(answer, Exception)
                    else mock.Mock(return_value=answer))
            with mock.patch.object(librarian, "scores", fake):
                self.assertEqual(librarian.reorder("q", turns), turns)
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.dict(os.environ, {"TURNBOOK_HOME": home}):
            librarian._loaded.clear()
            self.assertIsNone(librarian.scores_here("q", ["a", "b"]))     # no files there
            # The nonblocking first request can still be preparing its isolated cache.
            import time
            until = time.monotonic() + 2
            while librarian._loaded.get("loading") and time.monotonic() < until:
                time.sleep(.01)
            self.assertFalse(librarian._loaded.get("loading"))
            librarian._loaded.clear()

    def test_a_question_never_waits_for_the_model(self):
        """Still loading (the lock held) or slower than LOCAL_WAIT: None at once, so the hook
        keeps its packet in the search's order; and the excerpt search found is what it reads,
        not the start of a long turn."""
        import time
        librarian._loaded.clear()
        with librarian._lock:                       # a load in progress
            began = time.monotonic()
            self.assertIsNone(librarian.scores_here("q", ["a"]))
            self.assertLess(time.monotonic() - began, 0.5)
        librarian._loaded["session"] = ("model",)
        with mock.patch.object(librarian, "_score", lambda *a: time.sleep(0.5) or [1.0]), \
                mock.patch.object(librarian, "LOCAL_WAIT", 0.2):
            self.assertIsNone(librarian.scores_here("q", ["a"]))
            time.sleep(0.6)                         # its worker done: the slot free again
        librarian._loaded["session"] = ("model",)
        calls = []
        with mock.patch.object(librarian, "_score",
                               lambda *a: calls.append(1) or time.sleep(1) or [1.0]), \
                mock.patch.object(librarian, "LOCAL_WAIT", 0.1):
            for _ in range(5):                      # the first is still running: no others
                self.assertIsNone(librarian.scores_here("q", ["a"]))
            self.assertEqual(len(calls), 1)
            time.sleep(1.2)
        librarian._loaded.clear()
        long_turn = {"role": "user", "happened_at": "2026-05-01", "content": "the answer",
                     "full": "intro " * 300 + "the answer"}
        self.assertIn("the answer", librarian.text_of(long_turn))

    def test_scoring_waits_only_what_is_left_of_the_hooks_time(self):
        """A slow search used most of the 2.5 s: no scoring that would push the packet past it."""
        import time
        librarian._loaded["session"] = ("model",)
        try:
            librarian.answer_by(0.1)                # 0.1 s left, less than the 0.2 to send
            with mock.patch.object(librarian, "_score",
                                   side_effect=AssertionError("scored past the deadline")):
                self.assertIsNone(librarian.scores_here("q", ["a"]))
            librarian.answer_by(5)
            with mock.patch.object(librarian, "_score", lambda *a: [2.0]):
                self.assertEqual(librarian.scores_here("q", ["a"]), [2.0])
            time.sleep(0.05)
        finally:
            librarian._request.until = None
            librarian._loaded.clear()

    def test_a_model_installed_later_is_found(self):
        """No files when the service started: looked for again after RETRY, not never."""
        import time
        librarian._loaded.clear()
        librarian._loaded["failed_at"] = time.monotonic()
        with mock.patch.object(librarian.threading, "Thread") as started:
            self.assertIsNone(librarian._ready())
            started.assert_not_called()                     # too soon
            librarian._loaded["failed_at"] = time.monotonic() - librarian.RETRY - 1
            self.assertIsNone(librarian._ready())
            started.assert_called_once()                    # looked for again
        librarian._loaded.clear()

    def test_off_in_the_config(self):
        with mock.patch("turnbook.sharing._config", return_value={"librarian": False}):
            self.assertIsNone(librarian.scores("q", ["a"]))

    def test_memory_servers_ask_the_services_librarian(self):
        """One copy in the capture service; an older service (no "ranks") is never sent it:
        it would hang up, and take the embedding line down with it."""
        lender = mock.Mock(model_name=local_embedder.LOCAL_MODEL)
        lender.embed.return_value = [[0.5]]
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.dict(os.environ, {"TURNBOOK_HOME": home}), \
                mock.patch.object(local_embedder.LocalEmbedder, "USE_SERVICE", True), \
                mock.patch.object(librarian, "scores_here", lambda q, texts: [len(t) for t in
                                                                               texts]):
            local_embedder.serve(lender)
            librarian.IN_SERVICE = False          # the test plays the memory server too
            client = local_embedder._Service()
            self.assertEqual(client.rank("q", ["a", "bbb"]), [1, 3])
            import json
            info = json.loads(local_embedder.service_file().read_text(encoding="utf-8"))
            info.pop("ranks")
            local_embedder.service_file().write_text(json.dumps(info), encoding="utf-8")
            older = local_embedder._Service()
            self.assertIsNone(older.rank("q", ["a"]))
            self.assertEqual(older.encode(local_embedder.LOCAL_MODEL, ["x"]), [[0.5]])  # up


if __name__ == "__main__":
    unittest.main()
