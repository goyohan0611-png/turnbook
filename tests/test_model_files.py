import _isolate  # noqa: F401  (first: never touch the real ~/.turnbook)
from pathlib import Path
from unittest import mock
import os
import tempfile
import unittest

from turnbook import local_embedder


class ModelFilesTests(unittest.TestCase):
    def test_a_link_made_meanwhile_by_another_process_is_used(self):
        """Two apps starting at once both link the model beside its weights: the second saw no
        file, then found it made (FileExistsError) and fell to a copy onto the same file
        (SameFileError): the model never loaded in that process (2026-11-04)."""
        with tempfile.TemporaryDirectory() as folder:
            graph, data = Path(folder) / "model.onnx", Path(folder) / "model.onnx_data"
            graph.write_bytes(b"graph")
            data.write_bytes(b"weights")
            real = os.link

            def racing(source, target):
                real(source, target)            # the other process wins the race
                raise FileExistsError(target)
            with mock.patch.dict(os.environ, {"TURNBOOK_HOME": folder}), \
                    mock.patch("os.link", racing):
                path = Path(local_embedder._beside(str(graph), str(data)))
            self.assertEqual(path.read_bytes(), b"graph")
            self.assertEqual((path.parent / "model.onnx_data").read_bytes(), b"weights")


if __name__ == "__main__":
    unittest.main()
