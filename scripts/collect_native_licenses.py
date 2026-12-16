"""Bundle resolved Cargo dependency notices without recording machine paths."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packages = {}
    host = next(line.split(": ", 1)[1] for line in subprocess.check_output(
        ["rustc", "-vV"], text=True).splitlines() if line.startswith("host: "))
    for manifest in ("native/Cargo.toml", "native/core/Cargo.toml"):
        features = ["--features", "bundled"] if "core/" in manifest else []
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--format-version", "1", "--manifest-path",
             str(ROOT / manifest), "--filter-platform", host, *features], cwd=ROOT))
        nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
        active = set()
        pending = [metadata["resolve"]["root"]]
        while pending:
            package_id = pending.pop()
            if package_id in active:
                continue
            active.add(package_id)
            pending.extend(nodes[package_id]["dependencies"])
        for package in metadata["packages"]:
            if package.get("source") and package["id"] in active:
                packages[(package["name"], package["version"])] = package
    index = []
    missing = []
    args.output.mkdir(parents=True, exist_ok=True)
    for (name, version), package in sorted(packages.items()):
        crate = Path(package["manifest_path"]).parent
        files = {p for pattern in ("LICENSE*", "LICENCE*", "COPYING*", "COPYRIGHT*", "NOTICE*",
                                  "UNLICENSE*") for p in crate.rglob(pattern) if p.is_file()}
        if package.get("license_file"):
            files.add(crate / package["license_file"])
        if not files:
            # Some workspace crates omit the repository's root license from
            # their registry archive. Reviewed upstream texts are pinned here.
            fallback = ROOT / "native/licenses"
            if name.startswith("rustpython-"):
                files = set(fallback.glob("RustPython-LICENSE*"))
            elif name.startswith("unic-"):
                files = set(fallback.glob("UNIC-LICENSE*"))
            elif name.startswith("winapi-"):
                sibling = next((p for p in packages.values() if p["name"] == "winapi"), None)
                if sibling:
                    files = set(Path(sibling["manifest_path"]).parent.glob("LICENSE*"))
        if not files:
            missing.append(name + "-" + version)
            continue
        target = args.output / (name + "-" + version)
        target.mkdir(exist_ok=True)
        names = []
        for source in sorted(files):
            filename = ("__".join(source.relative_to(crate).parts)
                        if source.is_relative_to(crate) else source.name)
            shutil.copyfile(source, target / filename)
            names.append(filename)
        index.append({"package": name, "version": version, "license": package.get("license"),
                      "source": package["source"], "notices": names})
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(ROOT / "native/licenses/provenance.json",
                    args.output / "upstream-license-provenance.json")
    if missing:
        raise RuntimeError("Dependency notices require review: " + ", ".join(missing))
    print(f"Bundled license/notice files for {len(index)} resolved dependency versions")


if __name__ == "__main__":
    main()
