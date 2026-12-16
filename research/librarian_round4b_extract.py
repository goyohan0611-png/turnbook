"""AI Hub label-only extraction and schema inventory. NEVER print source text.

The tar's .zip.part0 members are complete single-part ZIPs and can be read
through the seekable tar member without extracting any source-data archives.
All AI Hub content stays under the explicitly authorized local dataset root.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import time
import unicodedata
import zipfile

DATA = Path('C:/datasets/aihub-71678').resolve()
DEST = DATA / 'extracted'
OUT = Path(__file__).resolve().parent / 'runs/librarian-round4b-20261110'


def lower():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[key] = '2'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def decode_name(name):
    try:
        name = name.encode('cp437').decode('utf-8')
    except (UnicodeError, LookupError):
        pass
    return unicodedata.normalize('NFC', name.replace('\\', '/'))


def keyshape(value, depth=0):
    if depth > 7:
        return type(value).__name__
    if isinstance(value, dict):
        return {key: keyshape(val, depth+1) for key, val in value.items()}
    if isinstance(value, list):
        return [keyshape(value[0], depth+1)] if value else []
    return type(value).__name__


def main():
    lower()
    OUT.mkdir(parents=True, exist_ok=True)
    # Commit an allowlist, so interrupted jobs cannot accidentally stage raw data.
    (OUT / '.gitignore').write_text('*\n!.gitignore\n!README.md\n!*.json\n!design-note.md\n', encoding='utf-8')
    DEST.mkdir(parents=True, exist_ok=True)
    result = {'status': 'running', 'raw_text_exported': False, 'root': str(DATA),
              'destination': str(DEST), 'priority': 'BelowNormal', 'archives': [],
              'started_unix': time.time()}
    for archive in sorted(DATA.glob('*.tar')):
        entry = {'archive': archive.name, 'archive_bytes': archive.stat().st_size,
                 'zip_members': 0, 'labels': 0, 'label_bytes': 0, 'skipped_nonlabels': 0,
                 'splits': Counter(), 'schemas': {}}
        with tarfile.open(archive, 'r:') as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(('.zip', '.zip.part0')):
                    continue
                entry['zip_members'] += 1
                with tar.extractfile(member) as stream, zipfile.ZipFile(stream) as z:
                    for info in z.infolist():
                        name = decode_name(info.filename)
                        parts = PurePosixPath(name).parts
                        # Some archives put the labeling marker in the tar path.
                        combined = decode_name(member.name) + '/' + name
                        if '02.라벨링데이터' not in combined:
                            entry['skipped_nonlabels'] += 1
                            continue
                        if info.is_dir() or not name.lower().endswith('.json'):
                            continue
                        kind = 'tech' if '전문' in archive.name else 'daily'
                        split = 'validation' if 'Validation' in combined else 'training' if 'Training' in combined else 'unknown'
                        # Filename timestamps can contain Windows-forbidden colons.
                        # Hash such names rather than trusting archive paths.
                        target = DEST / kind / split / (hashlib.sha256(combined.encode()).hexdigest() + '.json')
                        entry['canonical_split_paths'] = True
                        if not target.is_relative_to(DEST.resolve()):
                            raise ValueError('EXTRACTION_OUTSIDE_AUTHORIZED_ROOT')
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not target.exists() or target.stat().st_size != info.file_size:
                            target.write_bytes(z.read(info))
                        entry['labels'] += 1
                        entry['label_bytes'] += info.file_size
                        entry['splits'][split] += 1
                        if split not in entry['schemas']:
                            try:
                                entry['schemas'][split] = keyshape(json.loads(target.read_text(encoding='utf-8-sig')))
                            except (ValueError, UnicodeError):
                                entry['schemas'][split] = {'parse_error': True}
                        if entry['labels'] % 2000 == 0:
                            print(json.dumps({'source': kind, 'extracted_labels': entry['labels']}), flush=True)
        entry['splits'] = dict(entry['splits'])
        result['archives'].append(entry)
        write(OUT / 'aihub-extraction.json', result)
    result.update(status='complete', canonical_split_paths=True, elapsed_seconds=time.time()-result['started_unix'])
    write(OUT / 'aihub-extraction.json', result)
    print(json.dumps({'status': 'complete', 'counts': [a['labels'] for a in result['archives']]}), flush=True)


if __name__ == '__main__':
    main()
