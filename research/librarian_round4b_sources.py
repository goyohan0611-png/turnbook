"""Pinned public source acquisition. No auth tokens and no private source uploads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import requests

from librarian_round4b_extract import OUT, lower, write, keyshape

RAW = OUT / 'raw'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def get(url, **kwargs):
    error = None
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=(30, 180), **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            error = type(exc).__name__
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError('PUBLIC_DOWNLOAD_FAILED_' + str(error))


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        temp = path.with_suffix(path.suffix + '.part')
        with temp.open('wb') as f:
            for chunk in get(url, stream=True).iter_content(1024*1024):
                f.write(chunk)
        temp.replace(path)
    return {'url': url, 'path': str(path.relative_to(OUT)), 'sha256': digest(path), 'bytes': path.stat().st_size}


def taskmaster():
    path = OUT / 'taskmaster-source.json'
    if path.is_file():
        return
    commit = get('https://api.github.com/repos/google-research-datasets/Taskmaster/commits/master').json()['sha']
    prefix = f'https://raw.githubusercontent.com/google-research-datasets/Taskmaster/{commit}/'
    card = get(prefix + 'TM-1-2019/README.md').text
    assert 'CC BY 4.0' in card or 'CC-BY 4.0' in card or 'creativecommons.org/licenses/by/4.0' in card
    files = [download(prefix+'TM-1-2019/'+name, RAW/'taskmaster'/name)
             for name in ('woz-dialogs.json', 'self-dialogs.json')]
    schemas, counts = {}, {}
    for item in files:
        obj = json.loads((OUT/item['path']).read_text(encoding='utf-8'))
        schemas[item['path']] = keyshape(obj[0])
        counts[item['path']] = len(obj)
    write(path, {'source': 'google-research-datasets/Taskmaster TM-1-2019', 'revision': commit,
                 'license': 'CC-BY-4.0', 'license_url': 'https://creativecommons.org/licenses/by/4.0/',
                 'card_url': prefix+'TM-1-2019/README.md', 'card_sha256': hashlib.sha256(card.encode()).hexdigest(),
                 'files': files, 'schemas': schemas, 'counts': counts,
                 'attribution': 'Taskmaster-1, Google Research; structural filtering and templated questions added.'})


def coding():
    repo = 'nebius/SWE-rebench-openhands-trajectories'
    path = OUT/'coding-source.json'
    if path.is_file():
        return
    meta = get('https://huggingface.co/api/datasets/'+repo).json()
    rev = meta['sha']
    card_url = f'https://huggingface.co/datasets/{repo}/raw/{rev}/README.md'
    card = get(card_url).text
    assert 'license: cc-by-4.0' in card, 'UNCONFIRMED_CODING_LICENSE_SKIP'
    candidates = [v['rfilename'] for v in meta['siblings'] if v['rfilename'].endswith('.parquet')]
    assert candidates, 'NO_PUBLIC_CODING_PARQUET'
    # Enough trajectories to retain ~4k units after repository holdout and filters.
    files = [download(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}',
                      RAW/'coding'/Path(name).name) for name in sorted(candidates)[:3]]
    import pyarrow.parquet as pq
    schemas, counts = {}, {}
    for item in files:
        p = pq.ParquetFile(OUT/item['path'])
        schemas[item['path']] = keyshape(next(p.iter_batches(batch_size=1)).to_pylist()[0])
        counts[item['path']] = p.metadata.num_rows
    write(path, {'source': repo, 'revision': rev, 'license': 'CC-BY-4.0',
                 'license_url': 'https://creativecommons.org/licenses/by/4.0/',
                 'card_url': card_url, 'card_sha256': hashlib.sha256(card.encode()).hexdigest(),
                 'files': files, 'schemas': schemas, 'counts': counts,
                 'synthetic': True, 'whole_repository_holdout': True,
                 'attribution': 'SWE-rebench-OpenHands-Trajectories, Nebius; agent generated; structural filtering and questions added.'})


if __name__ == '__main__':
    lower()
    parser = argparse.ArgumentParser()
    parser.add_argument('source', choices=['taskmaster', 'coding'])
    args = parser.parse_args()
    globals()[args.source]()
    print(json.dumps({'source': args.source, 'status': 'complete'}), flush=True)
