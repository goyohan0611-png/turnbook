"""Native ORT bootstrap compared with an independently checked official archive."""

from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import tarfile
import urllib.request
import zipfile

from rust_startup_check import ROOT, isolate


def main():
    root = isolate("rust-ort-")
    os.environ.pop("ORT_DYLIB_PATH", None)
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    artifacts = {
        ("Windows", "x64"): (
            "win-x64",
            "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd",
        ),
        ("Windows", "arm64"): (
            "win-arm64",
            "1cfe88b6435df3b5fb0e9f6bd7d6f5df1e887b6174de7f6e2a47bab956f3f168",
        ),
        ("Linux", "x64"): (
            "linux-x64",
            "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b",
        ),
        ("Linux", "arm64"): (
            "linux-aarch64",
            "7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c",
        ),
        ("Darwin", "arm64"): (
            "osx-arm64",
            "b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856",
        ),
        ("Darwin", "x64"): (
            "osx-x86_64",
            "d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6",
        ),
    }
    artifact, digest = artifacts[(platform.system(), arch)]
    ext = "zip" if os.name == "nt" else "tgz"
    name = f"onnxruntime-{artifact}-1.23.2"
    url = f"https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/{name}.{ext}"
    archive = root / ("reference." + ext)
    urllib.request.urlretrieve(url, archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    library = (
        "onnxruntime.dll"
        if os.name == "nt"
        else "libonnxruntime.dylib"
        if platform.system() == "Darwin"
        else "libonnxruntime.so"
    )
    member = f"{name}/lib/{library}"
    if ext == "zip":
        with zipfile.ZipFile(archive) as bundle:
            expected = bundle.read(member)
    else:
        with tarfile.open(archive) as bundle:
            expected = bundle.extractfile(member).read()
    exe = (
        ROOT
        / "native/core/target/release"
        / ("turnbook-brain.exe" if os.name == "nt" else "turnbook-brain")
    )
    command = [str(exe), "--ort-path"]
    first = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    )
    assert first.returncode == 0, (first.stdout, first.stderr)
    actual = Path(json.loads(first.stdout)["runtime"])
    assert root in actual.parents and actual.read_bytes() == expected
    before = actual.stat().st_mtime_ns
    second = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert (
        second.returncode == 0
        and second.stdout == first.stdout
        and actual.stat().st_mtime_ns == before
    )
    print(
        "PASS: pinned official ORT download, exact extracted library, "
        "isolated cache and repeat reuse without Python onnxruntime"
    )
    print("profile:", root)


if __name__ == "__main__":
    main()
