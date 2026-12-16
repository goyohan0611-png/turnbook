"""Frozen round-3 prepared-input comparison; local research only, no model hub cache writes.

Each stage is a separate process. No benchmark sources, applications or user memory
are accessed. All downloaded weights stay below this run's ignored weights/.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'research'
REF = HERE / 'runs/librarian-units-round3-20261109'
OUT = HERE / 'runs/librarian-hindsight-20261110'
HS_REPO = 'hindsight-ai/hs-rerank-1'
SPLITS = ('dev', 'test', 'unseen', 'old_heldout', 'probe')


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def limits():
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[key] = '2'
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as source, path.with_suffix('.tmp').open('wb') as dest:
            import shutil
            shutil.copyfileobj(source, dest, length=1024 * 1024)
        path.with_suffix('.tmp').replace(path)
    return {'path': str(path.relative_to(ROOT)), 'url': url, 'bytes': path.stat().st_size, 'sha256': sha(path)}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / '.gitignore').write_text('weights/\n__pycache__/\n', encoding='utf-8')
    provenance = {'checked_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'files': {}}
    for key, repo, files in (
        ('hs', HS_REPO, ['README.md', 'config.json', 'tokenizer_config.json', 'tokenizer.json', 'onnx/model.onnx']),
        ('hs_base', 'jhu-clsp/mmBERT-small', ['README.md', 'LICENSE', 'tokenizer.model']),
    ):
        api = f'https://huggingface.co/api/models/{repo}'
        metadata = json.load(urllib.request.urlopen(api, timeout=60))
        write(OUT / f'{key}-api.json', metadata)
        rev = metadata['sha']
        entry = {'repo': repo, 'revision': rev, 'api_url': api, 'api_sha256': sha(OUT / f'{key}-api.json'),
                 'license': metadata.get('cardData', {}).get('license'), 'files': [],
                 'missing_requested_files': []}
        available = {x['rfilename'] for x in metadata['siblings']}
        for name in files:
            if name not in available:
                entry['missing_requested_files'].append(name)
                continue
            target = OUT / ('weights' if name.endswith(('.onnx', '.model', '.safetensors')) or name == 'tokenizer.json' else 'sources') / key / name
            entry['files'].append(fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{name}', target))
            print(f'downloaded {key}/{name}', flush=True)
        provenance['files'][key] = entry
        write(OUT / 'provenance.json', provenance)
    # These already downloaded, frozen MiniLM assets are used without touching HF cache.
    source = read(HERE / 'runs/librarian-base-compare/downloads.json')['minilm']
    folder = ROOT / source['folder']
    provenance['files']['minilm'] = {'repo': source['spec']['repo'], 'revision': source['revision'],
        'license': source['license'], 'files': [{ 'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size,
        'sha256': sha(p)} for p in [folder / 'onnx/model_quint8_avx2.onnx', folder / 'tokenizer.json',
                                  folder / 'sentencepiece.bpe.model']]}
    provenance['requested_vectorize_repo'] = {'repo': 'vectorize-io/hs-rerank-1',
        'api_observation': 'HTTP 401 on 2026-11-10; canonical public card links vectorize-io/hindsight and uses hindsight-ai/hs-rerank-1'}
    provenance['reference'] = {name: sha(REF / name) for name in ['README.md', 'manifest.json', 'protocol.json',
        'recall.jsonl', 'save.jsonl', 'report.json', 'evaluation-round3.json', 'speed-round3.json']}
    meta = json.load(urllib.request.urlopen('https://api.github.com/repos/vectorize-io/hindsight/commits/main', timeout=60))
    rev = meta['sha']
    evidence = fetch(f'https://raw.githubusercontent.com/vectorize-io/hindsight/{rev}/LICENSE',
                     OUT / 'sources/hindsight-LICENSE')
    provenance['hindsight_project_license'] = evidence | {'github_revision': rev,
        'scope': 'Project MIT text; model-specific MIT is declared in each pinned HF model/base card; neither HF repo has a LICENSE file'}
    write(OUT / 'provenance.json', provenance)


def data():
    import librarian_units_fit as fit
    recall, saves = fit.verified_data()
    recorded = read(OUT / 'provenance.json')['reference']
    for name, expected in recorded.items():
        assert sha(REF / name) == expected, f'FROZEN_REFERENCE_CHANGED:{name}'
    return recall, saves


def tokenizer(arm):
    if arm == 'hs':
        from librarian_hindsight_tokenizer import CompactHindsightTokenizer
        return CompactHindsightTokenizer(OUT / 'weights/hs/compact.model')
    from librarian_units_data import tokenizer as original
    tok = original()
    tok.enable_truncation(128)
    return tok


def relation_pairs(row, tok):
    import librarian_units_fit as fit
    from librarian_units import prepared_pair
    prompts = fit.RELATION_QUERIES if row['language'] in ('English', 'en') else fit.RELATION_QUERIES_KO
    return [prepared_pair(prompts[label] + (row['first'] if label != 'throwaway' else ''),
             row['second'] if label != 'throwaway' else row['first'], tok) for label in fit.LABELS[:3]]


def parity():
    from tokenizers import Tokenizer
    from librarian_hindsight_tokenizer import reconstruct
    recall, saves = data()
    hs_folder = OUT / 'weights/hs'
    reconstruct(hs_folder / 'tokenizer.json', hs_folder / 'compact.model')
    results = {}
    for arm, path in [('hs', hs_folder / 'tokenizer.json'),
                      ('minilm', HERE / 'runs/librarian-base-compare/models/minilm/tokenizer.json')]:
        compact = tokenizer(arm)
        hf = Tokenizer.from_file(str(path))
        hf.enable_truncation(128)
        pairs = [(c['first'], c['second']) for g in recall if g['split'] in SPLITS for c in g['candidates']]
        save_rows = [r for r in saves if r['split'] in SPLITS]
        pairs += [(r['first'], r['second']) for r in save_rows]
        pairs += [p for r in save_rows for p in relation_pairs(r, compact)]
        errors = []
        pair_hash, pieces_hash = hashlib.sha256(), hashlib.sha256()
        for first, second in pairs:
            expected, actual = hf.encode(first, second), compact.encode(first, second)
            same = (actual.ids == expected.ids and actual.attention_mask == expected.attention_mask
                    and actual.type_ids == expected.type_ids)
            if not same and len(errors) < 10:
                errors.append({'first': first, 'second': second, 'expected': expected.ids, 'actual': actual.ids})
            pair_hash.update(json.dumps(actual.ids).encode())
            # Also check untruncated pieces, used by round2 prepared_pair clipping.
            for text in (first, second):
                expected_pieces = hf.encode(text, add_special_tokens=False).ids
                # Disable truncation for comparison of pieces.
                hf.no_truncation()
                expected_pieces = hf.encode(text, add_special_tokens=False).ids
                hf.enable_truncation(128)
                actual_pieces = compact.pieces(text)
                if actual_pieces != expected_pieces and len(errors) < 10:
                    errors.append({'pieces_text': text, 'expected': expected_pieces, 'actual': actual_pieces})
                pieces_hash.update(json.dumps(actual_pieces).encode())
        results[arm] = {'status': 'pass' if not errors else 'fail', 'pairs': len(pairs),
            'untruncated_text_checks': len(pairs) * 2, 'first_mismatches': errors,
            'ids_sha256': pair_hash.hexdigest(), 'pieces_ids_sha256': pieces_hash.hexdigest(),
            'hf_tokenizer_sha256': sha(path), 'compact_model_sha256': sha(hs_folder / 'compact.model') if arm == 'hs'
            else sha(HERE / 'runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model'),
            'scope': 'All dev/test/unseen/old_heldout recall pairs, all dev/test/unseen/old_heldout/probe save pairs and three relation-query pairs; speed is an exact subset'}
        print(arm, results[arm]['status'], len(pairs), flush=True)
        del compact, hf
        gc.collect()
    write(OUT / 'tokenizer-parity.json', results)
    assert all(r['status'] == 'pass' for r in results.values())


def model_path(arm):
    return (OUT / 'weights/hs/onnx/model.onnx' if arm == 'hs' else
            HERE / 'runs/librarian-base-compare/models/minilm/onnx/model_quint8_avx2.onnx')


class Runtime:
    def __init__(self, arm, threads=2):
        import librarian_units_fit as fit
        fit.require_gate()
        assert read(OUT / 'tokenizer-parity.json')[arm]['status'] == 'pass'
        import onnxruntime as ort
        self.tok = tokenizer(arm)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(model_path(arm)), options, providers=['CPUExecutionProvider'])
        self.names = {i.name for i in self.session.get_inputs()}

    def predict(self, pairs, batch=1):
        import numpy as np
        assert batch == 1
        result = []
        for pair in pairs:
            e = self.tok.encode(*pair)
            assert len(e.ids) <= 128
            feed = {'input_ids': np.asarray([e.ids], dtype=np.int64),
                    'attention_mask': np.asarray([e.attention_mask], dtype=np.int64),
                    'token_type_ids': np.asarray([e.type_ids], dtype=np.int64)}
            result.extend(self.session.run(None, {k: v for k, v in feed.items() if k in self.names})[0])
        values = np.asarray(result)
        assert np.isfinite(values).all()
        return values


def evaluate(arm):
    import librarian_units_fit as fit
    recall, saves = data()
    target = OUT / f'evaluation-{arm}.json'
    record = read(target) if target.exists() else {'complete': False, 'arm': arm, 'model_sha256': sha(model_path(arm)),
        'manifest_sha256': sha(REF / 'manifest.json'), 'script_sha256': sha(Path(__file__)),
        'top': 10, 'max_tokens': 128, 'batch': 1, 'recall_threads': 2, 'save_threads': 1,
        'priority': 'BelowNormal', 'splits': {}, 'raw_recall_scores': {}, 'raw_save_scores': {}}
    assert record['model_sha256'] == sha(model_path(arm))
    assert record['script_sha256'] == sha(Path(__file__))
    majority = Counter(r['label'] for r in saves if r['split'] == 'train').most_common(1)[0][0]
    engine = Runtime(arm, threads=2)
    for split in SPLITS:
        groups = [g for g in recall if g['split'] == split]
        if split not in record['raw_recall_scores']:
            ranked = []
            for i, g in enumerate(groups):
                assert len(g['candidates']) == 10
                ranked.append(engine.predict([(c['first'], c['second']) for c in g['candidates']])[:, 0].tolist())
                if i % 50 == 0:
                    print(arm, split, 'recall', i, '/', len(groups), flush=True)
            record['raw_recall_scores'][split] = ranked
            record['splits'].setdefault(split, {})['recall'] = fit.recall_metrics(groups, ranked)
            write(target, record)
    del engine
    gc.collect()
    engine = Runtime(arm, threads=1)
    for split in SPLITS:
        rows = [r for r in saves if r['split'] == split]
        if split not in record['raw_save_scores']:
            vals = []
            for i, row in enumerate(rows):
                # Call the round-3 round2 reference implementation unchanged.
                vals.extend(fit.round2_relations(engine, [row]))
                if i % 100 == 0:
                    print(arm, split, 'save', i, '/', len(rows), flush=True)
            record['raw_save_scores'][split] = vals
            if split == 'dev':
                record['save_thresholds'] = fit.thresholds_from_dev(rows, vals)
                record['save_calibration'] = 'Only synthetic dev, unchanged round2 relation queries/threshold_fit/margins; unrelated fallback'
            preds = fit.baseline_predictions(vals, record['save_thresholds'])
            record['splits'][split]['save'] = fit.save_metrics(rows, preds, majority)
            write(target, record)
    record['complete'] = True
    write(target, record)


def speed(arm):
    import psutil
    import librarian_units_fit as fit
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    recall, saves = data()
    examples = {lang: [g for g in recall if g['split'] == 'dev' and g['language'] == lang][:3]
                for lang in ('Korean', 'English', 'Korean with English technical terms')}
    save_examples = [r for r in saves if r['split'] == 'dev'][:30]
    del recall, saves
    gc.collect()
    before = process.memory_info().rss
    engine = Runtime(arm, threads=2)
    after_load = process.memory_info().rss
    peak = after_load
    times = {}
    for lang, groups in examples.items():
        engine.predict([(c['first'], c['second']) for c in groups[0]['candidates']])
        measured = []
        for repeat in range(3):
            for group in groups:
                began = time.perf_counter()
                engine.predict([(c['first'], c['second']) for c in group['candidates']])
                measured.append(time.perf_counter() - began)
                peak = max(peak, process.memory_info().rss)
        times[lang] = {'n': len(measured), 'median_seconds': statistics.median(measured),
            'p95_seconds': statistics.quantiles(measured, n=100, method='inclusive')[94], 'raw_seconds': measured}
    idle_cpu, idle_wall = sum(process.cpu_times()[:2]), time.perf_counter()
    time.sleep(3)
    idle = (sum(process.cpu_times()[:2]) - idle_cpu) / (time.perf_counter() - idle_wall)
    del engine
    gc.collect()
    engine = Runtime(arm, threads=1)
    save_times = []
    save_wall, save_cpu = time.perf_counter(), sum(process.cpu_times()[:2])
    for row in save_examples:
        cpu_before, began = sum(process.cpu_times()[:2]), time.perf_counter()
        fit.round2_relations(engine, [row])
        elapsed = time.perf_counter() - began
        save_times.append(elapsed)
        peak = max(peak, process.memory_info().rss)
        used = sum(process.cpu_times()[:2]) - cpu_before
        time.sleep(max(0., used / 0.36 - elapsed))
    save_wall = time.perf_counter() - save_wall
    save_cpu = sum(process.cpu_times()[:2]) - save_cpu
    write(OUT / f'speed-{arm}.json', {'arm': arm, 'model_sha256': sha(model_path(arm)),
        'top': 10, 'max_tokens': 128, 'batch': 1, 'recall_threads': 2, 'save_threads': 1,
        'priority': str(process.nice()), 'resident_before_model_bytes': before,
        'resident_after_load_bytes': after_load, 'resident_peak_bytes': peak,
        'resident_delta_peak_bytes': peak - before, 'resident_total_includes_python_runtime': True,
        'recall': times, 'idle_core_fraction': idle, 'save': {'n': len(save_times),
        'median_seconds': statistics.median(save_times), 'p95_seconds': statistics.quantiles(save_times, n=100, method='inclusive')[94],
        'raw_seconds': save_times, 'pacing_target_core_fraction': 0.36, 'paced_core_fraction': save_cpu / save_wall,
        'paced_seconds_per_pair': save_wall / len(save_examples)}, 'weights_bytes': model_path(arm).stat().st_size,
        'isolated_process_baseline_bytes': baseline_rss, 'versions': {p: version(p) for p in
            ('onnxruntime', 'sentencepiece', 'numpy', 'psutil')}, 'script_sha256': sha(Path(__file__))})


def tokenizer_profile(arm, kind):
    import psutil
    process = psutil.Process()
    before = process.memory_info().rss
    began = time.perf_counter()
    if kind == 'compact':
        tok = tokenizer(arm)
    else:
        from tokenizers import Tokenizer
        path = OUT / 'weights/hs/tokenizer.json' if arm == 'hs' else HERE / 'runs/librarian-base-compare/models/minilm/tokenizer.json'
        tok = Tokenizer.from_file(str(path))
        tok.enable_truncation(128)
    load_seconds = time.perf_counter() - began
    tok.encode('이전 작업에서 수정한 파일을 알려줘.', 'Date: 2026-01-01\nAssistant: Did: parser.py 수정.')
    after = process.memory_info().rss
    write(OUT / f'tokenizer-profile-{arm}-{kind}.json', {'arm': arm, 'path': kind,
        'before_bytes': before, 'total_bytes': after, 'increase_bytes': after - before,
        'load_seconds': load_seconds, 'scope': 'Fresh process, tokenizer only; not model resident RAM'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'parity', 'evaluate', 'speed', 'tokenizer_profile'])
    p.add_argument('--arm', choices=['minilm', 'hs'])
    p.add_argument('--kind', choices=['compact', 'hf'])
    args = p.parse_args()
    limits()
    params = [args.arm, args.kind] if args.stage == 'tokenizer_profile' else [args.arm] if args.stage in ('evaluate', 'speed') else []
    globals()[args.stage](*params)


if __name__ == '__main__':
    main()
