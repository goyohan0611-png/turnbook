"""Compare native/Python cached runtime layout and ZIP extraction in an empty profile."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile

from rust_sharing_native_check import ROOT, isolate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-reference", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="turnbook-runtime-native-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        from turnbook import sharing
        cache = root / "runtime"
        os.environ["TURNBOOK_RUNTIME"] = str(cache)
        os.environ.pop("TURNBOOK_LIBPQ", None)
        os.environ.pop("TURNBOOK_POSTGRES_BIN", None)
        suffix = "-portable" if sys.platform == "linux" else ""
        programs = cache / f"postgresql-{sharing.POSTGRES}{suffix}" / "bin"
        programs.mkdir(parents=True)
        (programs / ("postgres.exe" if os.name == "nt" else "postgres")).write_bytes(b"fixture")
        library = programs / "libpq.dll" if os.name == "nt" else programs.parent / "lib" / (
            "libpq.dylib" if sys.platform == "darwin" else "libpq.so.5")
        library.parent.mkdir(exist_ok=True)
        library.write_bytes(b"fixture")
        exe = ROOT / "native/core/target/release/examples" / (
            "runtime.exe" if os.name == "nt" else "runtime")

        def native(**request):
            result = subprocess.run([str(exe)], input=json.dumps(request) + "\n", text=True,
                                    encoding="utf-8", capture_output=True, timeout=650,
                                    creationflags=getattr(
                                        subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        assert native(op="programs") == dict(ok=True, result=str(sharing.postgres_bin()))
        located = native(op="library")
        assert located["ok"] and os.path.samefile(located["result"], library), located
        source = (ROOT / "native/core/src/runtime.rs").read_text(encoding="utf-8")
        assert sharing.POSTGRES in source
        assert all(digest in source for _, digest in sharing._POSTGRES_BUILDS.values())
        archive = root / "fixture.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as writer:
            for name, data in {"bin/postgres.exe": b"fixture", "lib/한글 name.dat": b"\x00\x01",
                               "share/nested/a.txt": "한글 🧠".encode()}.items():
                writer.writestr(name, data)
        py, rs = root / "python", root / "rust"
        rs.mkdir()
        with zipfile.ZipFile(archive) as reader:
            reader.extractall(py)
        assert native(op="extract", archive=str(archive), out=str(rs))["ok"]
        snapshot = lambda path: {p.relative_to(path): p.read_bytes() for p in path.rglob("*")  # noqa: E731
                                 if p.is_file()}
        assert snapshot(py) == snapshot(rs)
        bad = root / "bad.zip"
        with zipfile.ZipFile(bad, "w") as writer:
            writer.writestr("../escaped.txt", "must not leave extraction root")
        unsafe = root / "unsafe"
        unsafe.mkdir()
        assert not native(op="extract", archive=str(bad), out=str(unsafe))["ok"]
        assert not (root / "escaped.txt").exists()
        if args.download_reference:
            fresh = root / "fresh-runtime"
            os.environ["TURNBOOK_RUNTIME"] = str(fresh)
            installed = native(op="programs")
            assert installed["ok"], installed
            installed = Path(installed["result"])
            for name in ("postgres.exe", "pg_ctl.exe", "initdb.exe", "libpq.dll",
                         "libcrypto-3-x64.dll"):
                assert hashlib.sha256((installed / name).read_bytes()).digest() == hashlib.sha256(
                    (args.download_reference / name).read_bytes()).digest(), name
            print("PASS: fresh native download/extraction; required binaries match the "
                  "independent Python-installed pinned runtime", flush=True)
        print("PASS: cached program/libpq layout, all pinned hashes, ZIP bytes and "
              "rejected archive escape; no model loaded")


if __name__ == "__main__":
    main()
