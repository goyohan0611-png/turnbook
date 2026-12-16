"""Model filenames, HTTP download/cache/retry and split tensors vs the Python contract."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import os
import subprocess
import sys
import threading

from rust_startup_check import ROOT, isolate


def main():
    root = isolate("rust-model-bootstrap-")
    sys.path.insert(0, str(ROOT / "src"))
    from turnbook.local_embedder import GEMMA, model_files

    requested = []
    fail = set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested.append(self.path)
            if self.path in fail:
                self.send_error(404)
                return
            body = ("downloaded " + self.path).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    os.environ["TURNBOOK_MODEL_BASE_URL"] = f"http://127.0.0.1:{server.server_port}"
    os.environ.pop("TURNBOOK_MODEL_DIR", None)
    exe = (
        ROOT
        / "native/core/target/release"
        / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
    )

    def run(model, success=True):
        result = subprocess.run(
            [str(exe), "--model-paths", model],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        assert (result.returncode == 0) == success, (result.stdout, result.stderr)
        return json.loads(result.stdout) if success else None

    try:
        for model in ("custom/repo", "custom/empty@", "custom/repo@exports/int8.onnx", GEMMA):
            repo, files = model_files(model)
            before = len(requested)
            actual = run(model)
            for key, name in zip(("tokenizer", "onnx"), files):
                path = Path(actual[key])
                assert (
                    root in path.parents
                    and path.read_bytes() == (f"downloaded /{repo}/resolve/main/{name}").encode()
                )
            expected = [f"/{repo}/resolve/main/{f}" for f in files]
            if model == GEMMA:
                expected.append(f"/{repo}/resolve/main/{files[1]}_data")
                assert Path(actual["onnx"] + "_data").exists()
            assert requested[before:] == expected, requested
            before = len(requested)
            assert run(model) == actual and len(requested) == before
        missing = "/custom/retry/resolve/main/onnx/model.onnx"
        fail.add(missing)
        run("custom/retry", success=False)
        assert not list(Path(os.environ["TURNBOOK_HOME"]).rglob("*.partial-*"))
        fail.remove(missing)
        assert Path(run("custom/retry")["onnx"]).is_file()
        for model in (
            "../escape@onnx/model.onnx",
            "custom/repo@../outside.onnx",
            "custom/repo@/absolute.onnx",
        ):
            before = len(requested)
            run(model, success=False)
            assert len(requested) == before
        # Hugging Face snapshots symlink each external tensor to a separate blob.
        # ORT follows the graph link, so prepare real adjacent graph/weight files.
        cached = root / "snapshot"
        (cached / "onnx").mkdir(parents=True)
        (cached / "tokenizer.json").write_bytes(b"tokenizer")
        for name in ("model_q4.onnx", "model_q4.onnx_data"):
            blob = root / (name + ".blob")
            blob.write_bytes(name.encode())
            (cached / "onnx" / name).symlink_to(blob)
        os.environ["TURNBOOK_MODEL_DIR"] = str(cached)
        prepared = Path(run(GEMMA)["onnx"])
        assert not prepared.is_symlink() and prepared.read_bytes() == b"model_q4.onnx"
        assert prepared.with_name(prepared.name + "_data").read_bytes() == b"model_q4.onnx_data"
        print(
            "PASS: Python model file mapping, native download/cache/retry, "
            "split tensor adjacency and traversal rejection"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        print("profile:", root)


if __name__ == "__main__":
    main()
