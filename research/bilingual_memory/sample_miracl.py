"""Fetch judged MIRACL passages by row index without downloading either corpus."""

from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
import io
import json
import random
import struct
import time

from sources import DATA, LOCAL, MIRACL, PARQUET_URL
import pyarrow.parquet as pq

DATASET = "hotchpotch/miracl-hf-unified"
HUB_API = f"https://huggingface.co/api/datasets/{DATASET}"
SEED = 1107
COUNTS = {"train": 36, "dev": 24}
NEGATIVES = {"train": 2, "dev": 5}


def fetch(url, byte_range=None):
    for attempt in range(4):
        try:
            headers = {"User-Agent": "Turnbook-local-retrieval-study/1.0"}
            if byte_range:
                headers["Range"] = f"bytes={byte_range}"
                url = url.split("?", 1)[0] + f"?range={byte_range}"
            request = Request(url, headers=headers)
            with urlopen(request, timeout=35) as response:
                if byte_range and response.status != 206:
                    raise OSError(f"Range request returned {response.status} for {url}")
                content = response.read()
                if byte_range:
                    span, size = response.headers["Content-Range"].split()[1].split("/")
                    start, end = map(int, span.split("-"))
                    if not byte_range.startswith("-") and span != byte_range:
                        raise OSError(f"Unexpected Content-Range {span} for {url}")
                    if end - start + 1 != len(content):
                        raise OSError(f"Incomplete Content-Range for {url}")
                    return content, start, int(size)
                return json.loads(content)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def read_judgments(lang, split):
    topics = dict(
        line.split("\t", 1)
        for line in (DATA / f"topics.miracl-v1.0-{lang}-{split}.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    judgments = defaultdict(dict)
    for line in (
        (DATA / f"qrels.miracl-v1.0-{lang}-{split}.tsv").read_text(encoding="utf-8").splitlines()
    ):
        query, _, docid, relevance = line.split()
        judgments[query][docid] = int(relevance)
    return topics, judgments


def read_footer(file):
    url = f"{PARQUET_URL}/{file['path']}"
    tail, start, size = fetch(url, "-2097152")
    if tail[-4:] != b"PAR1" or size != file["size"]:
        raise RuntimeError(f"Invalid parquet footer for {url}")
    (footer_size,) = struct.unpack("<I", tail[-8:-4])
    if len(tail) < footer_size + 8:
        tail, start, _ = fetch(url, f"{size - footer_size - 8}-{size - 1}")
    metadata = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-(footer_size + 8) :]))
    footer_range = f"{start}-{size - 1}"
    return file, metadata, footer_range


class RowGroupStream(io.RawIOBase):
    """A seekable view over one downloaded byte window of a remote parquet file."""

    def __init__(self, content, start, size):
        self.content = content
        self.start = start
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        self.position = origin + offset
        return self.position

    def read(self, size=-1):
        offset = self.position - self.start
        if offset < 0 or size < 0 or offset + size > len(self.content):
            raise OSError(f"Read outside the downloaded row group: {self.position}, {size}")
        self.position += size
        return self.content[offset : offset + size]


def fetch_row_group(spec):
    lang, file, meta, group_id, global_start, indices = spec
    group = meta.row_group(group_id)
    starts, ends = [], []
    for col_id in range(group.num_columns):
        col = group.column(col_id)
        start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        starts.append(start)
        ends.append(start + col.total_compressed_size)
    start, end = min(starts), max(ends) - 1
    url = f"{PARQUET_URL}/{file['path']}"
    content, _, size = fetch(url, f"{start}-{end}")
    if size != file["size"]:
        raise RuntimeError(f"Unexpected parquet size for {url}")
    stream = RowGroupStream(content, start, size)
    parquet = pq.ParquetFile(stream, metadata=meta, pre_buffer=False)
    local_rows = [i - global_start for i in indices]
    table = parquet.read_row_group(group_id, use_threads=False).take(local_rows)
    return (
        lang,
        dict(path=file["path"], group=group_id, byte_range=f"{start}-{end}", bytes=len(content)),
        dict(zip(indices, table.to_pylist())),
    )


def corpus_requests(lang, indices, pool):
    files = fetch(f"{HUB_API}/tree/{MIRACL}/{lang}_corpus?limit=100")
    footers = list(pool.map(read_footer, sorted(files, key=lambda row: row["path"])))
    offsets = [0]
    groups = []
    for file, meta, window in footers:
        for group_id in range(meta.num_row_groups):
            groups.append((file, meta, group_id, offsets[-1]))
            offsets.append(offsets[-1] + meta.row_group(group_id).num_rows)
    selected = defaultdict(list)
    for index in sorted(indices):
        group_id = bisect_right(offsets, index) - 1
        selected[group_id].append(index)
    manifests = [
        dict(
            path=row["path"],
            url=f"{PARQUET_URL}/{row['path']}",
            file_bytes=row["size"],
            lfs_sha256=row["lfs"]["oid"],
            footer_range=window,
        )
        for row, _, window in footers
    ]
    return [(lang, *groups[key], indices) for key, indices in selected.items()], manifests


def main():
    rng = random.Random(SEED)
    indices = defaultdict(set)
    selections = []
    for lang in ("ko", "en"):
        for split, count in COUNTS.items():
            topics, judgments = read_judgments(lang, split)
            rows = pq.read_table(DATA / f"miracl-{lang}-{split}.parquet").to_pylist()
            eligible = [
                row
                for row in rows
                if row["positives"] and len(row["negatives"]) >= NEGATIVES[split]
            ]
            for row in rng.sample(eligible, count):
                assert row["query"] == topics[row["query_id"]]
                row.update(lang=lang, split=split)
                row["negatives"] = rng.sample(row["negatives"], NEGATIVES[split])
                indices[lang].update(row["positives"] + row["negatives"])
                selections.append(row)
    passages = defaultdict(dict)
    windows = []
    files = []
    requests = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for lang, keys in indices.items():
            needed, manifest = corpus_requests(lang, keys, pool)
            requests.extend(needed)
            files.extend(manifest)
        print(
            f"Selected {len(selections)} queries and {sum(map(len, indices.values()))} corpus rows "
            f"in {len(requests)} parquet row groups",
            flush=True,
        )
        for completed, (lang, window, rows) in enumerate(pool.map(fetch_row_group, requests), 1):
            windows.append(window)
            passages[lang].update(rows)
            if completed % 75 == 0:
                print(f"Downloaded {completed}/{len(requests)} windows", flush=True)
    for lang in ("ko", "en"):
        for split in COUNTS:
            _, judgments = read_judgments(lang, split)
            for row in (r for r in selections if r["lang"] == lang and r["split"] == split):
                for field, label in (("positives", 1), ("negatives", 0)):
                    found = []
                    for index in row[field]:
                        if index not in passages[lang]:
                            continue
                        doc = passages[lang][index]
                        if judgments[row["query_id"]].get(doc["docid"]) != label:
                            raise RuntimeError(
                                f"Parquet corpus does not match qrels: "
                                f"{row['query_id']}, {doc['docid']}"
                            )
                        found.append(dict(doc, row_index=index))
                    row[field] = found
    provenance = dict(
        revision=MIRACL,
        files=files,
        row_groups=windows,
        license="Apache-2.0; Wikipedia text attribution applies",
    )
    for name, value in (("miracl-sample", selections), ("miracl-row-requests", provenance)):
        (LOCAL / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    verified = sum(len(row["positives"]) + len(row["negatives"]) for row in selections)
    print(f"Verified {verified} judgments", flush=True)


if __name__ == "__main__":
    main()
