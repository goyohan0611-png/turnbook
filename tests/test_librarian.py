import _isolate  # noqa: F401
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import unittest

from turnbook import librarian, librarian_assets


class LibrarianTests(unittest.TestCase):
    def test_absent_or_invalid_assets_keep_the_hybrid_order(self):
        turns = [{"turn_id": "first"}, {"turn_id": "second"}]
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"TURNBOOK_LIBRARIAN": "1"}):
            root = Path(directory)
            with (patch.object(librarian_assets, "folder", return_value=root),
                  patch.object(librarian, "_failed", None)):
                self.assertIs(librarian.reorder("question", turns), turns)
                for name in librarian_assets.FILES:
                    (root / name).write_bytes(b"invalid")
                self.assertFalse(librarian_assets.verified(root))
                self.assertIs(librarian.reorder("question", turns), turns)

    def test_only_the_head_is_reranked_and_ties_preserve_order(self):
        turns = [{"turn_id": i} for i in range(librarian.TOP + 1)]
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"TURNBOOK_LIBRARIAN": "1"}):
            root = Path(directory)
            for name in librarian_assets.FILES:
                (root / name).touch()
            with (patch.object(librarian_assets, "folder", return_value=root),
                  patch.object(librarian, "_loaded", None),
                  patch.object(librarian, "_failed", None),
                  patch.object(librarian, "WAIT", 10),
                  patch.object(librarian, "Librarian") as model):
                model.return_value.scores.return_value = [1, 2, 2] + [0] * (librarian.TOP - 3)
                result = librarian.reorder("question", turns)
                self.assertEqual(result, [turns[1], turns[2], turns[0], *turns[3:]])
                model.return_value.scores.assert_called_once_with("question", turns[:librarian.TOP])
                model.return_value.scores.return_value = [float("nan")] * librarian.TOP
                self.assertIs(librarian.reorder("question", turns), turns)
