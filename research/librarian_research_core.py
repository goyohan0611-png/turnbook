"""Build an isolated Rust research core with TOP 10/30, touching no native/ files.

Snapshot the Stage-2 checkpoint once, change only TOP's research configuration, and
keep all build products under research/runs. Build is gated on complete Step A.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import librarian_gap_eval as common

OUT = common.HERE / "runs/librarian-round3/core-prototype"
BASE = "7597389"


@contextmanager
def environment(args, home):
    """Use the isolated Rust build; never silently fall back to Python packets."""
    build_report = json.loads((OUT / "build.json").read_text(encoding="utf-8"))
    source = Path(build_report["binary"])
    if not build_report.get("complete") or common.sha(source) != build_report["binary_sha256"]:
        raise RuntimeError("VALIDATED_RESEARCH_CORE_BUILD_REQUIRED")
    binary = home / "native/turnbook-brain.exe"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.exists():
        shutil.copyfile(source, binary)
    if common.sha(binary) != build_report["binary_sha256"]:
        raise RuntimeError("PINNED_RESEARCH_CORE_BINARY_CHANGED")
    os.environ.update(TURNBOOK_HOME=str(home), TURNBOOK_DB=str(home / "question.sqlite"),
                      TURNBOOK_MODEL="gemma", TURNBOOK_INJECT="4,1200", TURNBOOK_LIBRARIAN_WAIT="1.5",
                      TURNBOOK_RESEARCH_TOP=str(args.top), TURNBOOK_NATIVE_DIR=str(binary.parent),
                      TURNBOOK_CONFIG=str(home / "config.json"))
    os.environ.pop("TURNBOOK_FOLDER", None)
    os.environ["PATH"] = str(Path(sys.base_prefix) / "DLLs") + os.pathsep + os.environ["PATH"]
    common.write_json(home / "config.json", {"core": True, "librarian": True})
    yield build_report


def vectors(db, seed_home=None):
    """Reuse public-corpus vectors byte-for-byte; index writes are atomic replacements."""
    from turnbook.local_embedder import default_embedder
    embedder = default_embedder(db)
    if not len(embedder.cache) and seed_home:
        source = Path(seed_home) / embedder.cache.dir.name
        if source.exists():
            shutil.copytree(source, embedder.cache.dir, dirs_exist_ok=True, copy_function=os.link)
            embedder = default_embedder(db)
    return embedder


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    report = OUT / "source.json"
    if report.exists():
        result = json.loads(report.read_text(encoding="utf-8"))
        for name, digest in result["patched_source_sha256"].items():
            if common.sha(OUT / "source" / name) != digest:
                raise RuntimeError("FROZEN_RESEARCH_CORE_SOURCE_CHANGED")
        return result
    commit = subprocess.check_output(["git", "rev-parse", BASE], cwd=common.ROOT,
                                      text=True).strip()
    archive = OUT / "stage2-source.tar"
    subprocess.run(["git", "archive", "--format=tar", f"--output={archive}", commit,
                    "native/core/Cargo.toml", "native/core/Cargo.lock", "native/core/src",
                    "native/src/brain.rs", "native/src/private.rs"], cwd=common.ROOT, check=True)
    destination = OUT / "source"
    destination.mkdir(exist_ok=True)
    with tarfile.open(archive) as packed:
        for member in packed.getmembers():
            if not (destination / member.name).resolve().is_relative_to(destination.resolve()):
                raise RuntimeError("SOURCE_ARCHIVE_PATH_ESCAPES_RESEARCH")
        packed.extractall(destination, filter="data")
    files = [p for p in destination.rglob("*") if p.is_file()]
    before = {str(p.relative_to(destination)): common.sha(p) for p in files}
    patch_text = []
    for path in files:
        if path.suffix != ".rs":
            continue
        original = path.read_text(encoding="utf-8")
        changed = original.replace("librarian::TOP", "librarian::top()")
        if path.name == "librarian.rs":
            marker = "pub const TOP: usize = 10;"
            if marker not in changed:
                raise RuntimeError("EXPECTED_STAGE2_TOP_CONSTANT_MISSING")
            changed = changed.replace(marker, '''pub fn top() -> usize {
    match std::env::var("TURNBOOK_RESEARCH_TOP").as_deref() {
        Ok("30") => 30,
        _ => 10,
    }
}''').replace("min(TOP)", "min(top())")
        if changed != original:
            path.write_text(changed, encoding="utf-8")
            patch_text.extend(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
                              fromfile=str(path.relative_to(destination)),
                              tofile=str(path.relative_to(destination))))
    (OUT / "research-top.patch").write_text("".join(patch_text), encoding="utf-8")
    result = {"base_commit": commit, "source_snapshot": "Stage-2 checkpoint before Step A",
              "native_working_tree_modified": False, "research_change": "TOP only: environment 10/30, default 10",
              "original_source_sha256": before,
              "patched_source_sha256": {str(p.relative_to(destination)): common.sha(p) for p in files}}
    common.write_json(report, result)
    return result


def build():
    gate = json.loads((common.HERE / "runs/librarian-round3/step-a/report.json").read_text(encoding="utf-8"))
    if not gate.get("complete") or gate.get("step_b") != "run_new_synthetic_only":
        raise RuntimeError("COMPLETE_STEP_A_TRAINING_GATE_REQUIRED_BEFORE_BUILD")
    source = prepare()
    common.wait_for_cpu(OUT)
    import psutil
    process = psutil.Process()
    affinity = process.cpu_affinity()
    process.cpu_affinity(affinity[:2])
    env = dict(os.environ)
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo.exe")
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc.exe")
    sysroot = subprocess.check_output([rustc, "--print", "sysroot"], text=True).strip()
    tool = OUT / "llvm-dlltool.exe"
    if not tool.exists():
        shutil.copyfile(Path(sysroot) / "lib/rustlib/x86_64-pc-windows-gnu/bin/llvm-ar.exe", tool)
    env.update(SQLITE3_LIB_DIR=str(Path(sys.base_prefix) / "DLLs"),
               RUSTFLAGS=f"-C dlltool={tool} -C codegen-units=2", CARGO_BUILD_JOBS="1",
               CARGO_TARGET_DIR=str(OUT / "target"))
    try:
        # Inherited two-CPU affinity and BelowNormal priority also constrain rustc children.
        with (OUT / "build.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen([cargo, "build", "--release", "--locked", "--offline", "-j", "1",
                                      "--bin", "turnbook-brain"], env=env,
                                     cwd=OUT / "source/native/core", stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            while child.poll() is None:
                if common.competing_jobs():
                    paused = []
                    try:
                        for worker in psutil.Process(child.pid).children(recursive=True) + [psutil.Process(child.pid)]:
                            try:
                                worker.suspend()
                                paused.append(worker)
                            except psutil.NoSuchProcess:
                                pass
                        common.wait_for_cpu(OUT)
                    finally:
                        for worker in reversed(paused):
                            try:
                                worker.resume()
                            except psutil.NoSuchProcess:
                                pass
                time.sleep(5)
        binary = OUT / "target/release/turnbook-brain.exe"
        result = {"complete": child.returncode == 0 and binary.exists(), "exit_code": child.returncode,
                  "base_commit": source["base_commit"], "binary": str(binary),
                  "binary_sha256": common.sha(binary) if binary.exists() else None,
                  "cpu_affinity": 2, "cargo_jobs": 1, "priority": "below_normal"}
        common.write_json(OUT / "build.json", result)
        if not result["complete"]:
            raise RuntimeError("RESEARCH_CORE_BUILD_FAILED_SEE_LOCAL_BUILD_LOG")
        return result
    finally:
        process.cpu_affinity(affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "build"))
    args = parser.parse_args()
    with common.limits():
        result = prepare() if args.stage == "prepare" else build()
    print(json.dumps({"stage": args.stage, "complete": result.get("complete"),
                      "base_commit": result["base_commit"]}))


if __name__ == "__main__":
    main()
