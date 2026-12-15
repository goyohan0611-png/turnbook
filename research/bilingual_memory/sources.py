"""Download only the public files used by this experiment, pinned where possible."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from urllib.request import Request, urlopen
import argparse
import json
import shutil
import time

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
DATA = LOCAL / "source"
BASE = LOCAL / "e5-base"
MIRACL = "21ad00eb467639e927b5badb7c49f4947c6c24ca"
MIRACL_ORIGINAL = "5be20db9509754dadad47689368639fcec739c00"
CANARD = "da8639cee97a50b3c62dc4d7e800c93675731186"
E5 = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
PARQUET_URL = f"https://huggingface.co/datasets/hotchpotch/miracl-hf-unified/resolve/{MIRACL}"
MIRACL_URL = f"https://huggingface.co/datasets/miracl/miracl/resolve/{MIRACL_ORIGINAL}"
CANARD_URL = f"https://raw.githubusercontent.com/aagohary/canard/{CANARD}/data/release"
E5_URL = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{E5}"
PINNED_SHA256 = {
    "quac-train.json": "ff5cca5a2e4b4d1cb5b5ced68b9fce88394ef6d93117426d6d4baafbcc05c56a",
    "quac-test.json": "09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
}


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def download(entry):
    path, url, license_id, revision = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        pending = path.with_suffix(path.suffix + ".download")
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "Turnbook-local-retrieval-study/1.0"})
                with urlopen(request, timeout=90) as response, pending.open("wb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
                if path.name in PINNED_SHA256 and sha256(pending) != PINNED_SHA256[path.name]:
                    raise OSError(f"Unexpected SHA-256 from {url}")
                pending.replace(path)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    digest = sha256(path)
    if path.name in PINNED_SHA256 and digest != PINNED_SHA256[path.name]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}; move it before downloading again")
    row = dict(
        path=path.relative_to(ROOT).as_posix(),
        url=url,
        license=license_id,
        revision=revision,
        bytes=path.stat().st_size,
        sha256=digest,
    )
    print(f"{row['path']} {row['bytes']} bytes {row['sha256']}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("data", "model"))
    args = parser.parse_args()
    entries = []
    if args.kind == "data":
        for lang in ("ko", "en"):
            for split in ("train", "dev"):
                parquet = f"{lang}_queries/{split}-00000-of-00001.parquet"
                entries.append(
                    (
                        DATA / f"miracl-{lang}-{split}.parquet",
                        f"{PARQUET_URL}/{parquet}",
                        "Apache-2.0; Wikipedia text attribution applies",
                        MIRACL,
                    )
                )
                for column in ("topics", "qrels"):
                    filename = f"{column}.miracl-v1.0-{lang}-{split}.tsv"
                    entries.append(
                        (
                            DATA / filename,
                            f"{MIRACL_URL}/miracl-v1.0-{lang}/{column}/{filename}",
                            "Apache-2.0",
                            MIRACL_ORIGINAL,
                        )
                    )
        for split, quac_file in (("train", "train"), ("test", "val")):
            entries.append(
                (
                    DATA / f"canard-{split}.json",
                    f"{CANARD_URL}/{split}.json",
                    "CC-BY-SA-4.0",
                    CANARD,
                )
            )
            filename = f"{quac_file}_v0.2.json"
            entries.append(
                (
                    DATA / f"quac-{split}.json",
                    f"https://s3.amazonaws.com/my89public/quac/{filename}",
                    "CC-BY-SA-4.0",
                    "v0.2",
                )
            )
        entries.append(
            (DATA / "canard-readme.txt", f"{CANARD_URL}/readme.txt", "CC-BY-SA-4.0", CANARD)
        )
    else:
        for filename in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "model.safetensors",
        ):
            entries.append((BASE / filename, f"{E5_URL}/{filename}", "MIT", E5))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(download, entries))
    (LOCAL / f"sources-{args.kind}.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
