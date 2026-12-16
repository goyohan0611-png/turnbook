"""Bounded round4 data collection; raw conversations remain in ignored run storage.

Only public, coordinator-approved source repositories. No credentials, user memory,
real application folders, or benchmark data. Run downloads at BelowNormal priority.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'runs/librarian-round4-20261110'
RAW = OUT / 'raw'
SOURCES = {
    'wildchat': ('allenai/WildChat-4.8M', 'ODC-BY-1.0'),
    'chronicles': ('jihyoung/ConversationChronicles', 'CC-BY-4.0'),
    'oasst2': ('OpenAssistant/oasst2', 'Apache-2.0'),
    'empathetic_ko': ('Smoked-Salmon-s/empathetic_dialogues_ko', 'Apache-2.0'),
}


def lower_priority():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[name] = '2'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def get_json(url, **kwargs):
    response = requests.get(url, timeout=90, **kwargs)
    response.raise_for_status()
    return response.json()


def download(args):
    RAW.mkdir(parents=True, exist_ok=True)
    (OUT / '.gitignore').write_text('raw/\nprivate/\nweights/\n*.log\n', encoding='utf-8')
    path = OUT / 'sources.json'
    manifest = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'sources': {}}
    for key, (repo, license_name) in SOURCES.items():
        if args.source and key != args.source:
            continue
        if key not in manifest['sources']:
            meta = get_json('https://huggingface.co/api/datasets/' + repo)
            converted = get_json('https://huggingface.co/api/datasets/' + repo + '/revision/refs%2Fconvert%2Fparquet')
            listing = get_json('https://datasets-server.huggingface.co/parquet', params={'dataset': repo})
            files = [p for p in listing['parquet_files'] if p['split'] == 'train']
            manifest['sources'][key] = {'repo': repo, 'license': license_name,
                'revision': meta['sha'], 'parquet_revision': converted['sha'],
                'url': 'https://huggingface.co/datasets/' + repo,
                'available_train_shards': len(files), 'files': []}
            manifest['sources'][key]['inventory'] = files
            write(path, manifest)
        entry = manifest['sources'][key]
        limit = args.wild_shards if key == 'wildchat' else 1
        requested = ([entry['inventory'][int(j)] for j in args.wild_indices.split(',')]
                     if key == 'wildchat' and args.wild_indices else entry['inventory'][:limit])
        for item in requested:
            target = RAW / (key + '-' + item['filename'])
            if any(x['name'] == target.name and x['sha256'] == digest(target)
                   for x in entry['files'] if target.exists()):
                continue
            url = item['url'].replace('refs%2Fconvert%2Fparquet', entry['parquet_revision'])
            print(json.dumps({'downloading': target.name, 'expected_bytes': item['size']}), flush=True)
            response = requests.get(url, stream=True, timeout=(30, 180))
            response.raise_for_status()
            temp = target.with_suffix('.part')
            with temp.open('wb') as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
            assert temp.stat().st_size == item['size'], 'SHARD_LENGTH_MISMATCH'
            temp.replace(target)
            record = {'name': target.name, 'source_path': item['url'].split('/default/')[-1],
                      'url': url, 'bytes': target.stat().st_size, 'sha256': digest(target)}
            entry['files'] = [f for f in entry['files'] if f['name'] != target.name] + [record]
            write(path, manifest)
            print(json.dumps({'downloaded': target.name, 'bytes': record['bytes']}), flush=True)


def inspect(args):
    import pyarrow.parquet as pq
    report = {}
    for file in sorted(RAW.glob('*.parquet')):
        parquet = pq.ParquetFile(file)
        batch = next(parquet.iter_batches(batch_size=1)).to_pylist()[0]
        schema = {k: str(type(v).__name__) for k, v in batch.items()}
        # Private schema exemplars never printed, committed, or sent to a model.
        write(RAW / (file.stem + '-schema-example.json'), batch)
        langs = Counter()
        if 'language' in parquet.schema.names:
            for rows in parquet.iter_batches(columns=['language'], batch_size=1024):
                langs.update(r['language'] for r in rows.to_pylist())
        report[file.name] = {'rows': parquet.metadata.num_rows, 'schema': schema, 'language': dict(langs)}
    write(OUT / 'schema.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def htext(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


PII = re.compile(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\b(?:sk-[A-Za-z0-9_-]{12,}|AKIA[A-Z0-9]{16})\b|'
                 r'\b(?:\+?\d[ .()-]*){10,15}\b|\b\d{1,5}\s+\w+\s+(?:Street|Avenue|Road|Lane)\b', re.I)
FORBIDDEN = re.compile(r'longmemeval|locomo|carecall|seed[ -]?bank|apiary|beekeep|'
                       r'\b(?:wedding|birthday|party|parties|game|games|gaming)\b|'
                       r'event planning|unity|unreal engine|godot|mobile game|'
                       r'결혼식|파티|행사\s*(?:계획|기획|준비)|게임|양봉|종자\s*은행', re.I)
TECH = re.compile(r'\b(?:API|Python|Rust|React|TypeScript|JavaScript|SQL|Docker|Git|GitHub|'
                  r'code|function|server|database|CSS|HTML|JSON|Node|npm|pip|async|def)\b|'
                  r'\w+\.(?:py|rs|tsx|js|json|sql)\b', re.I)


def language(text):
    ko = len(re.findall('[가-힣]', text))
    if ko >= 10:
        return 'Korean with English technical terms' if TECH.search(text) else 'Korean'
    return 'English'


def safe_text(text):
    return not PII.search(text) and not FORBIDDEN.search(text)


def history_units(source, key, sessions, row_ids, tok, minimum_override=None):
    from librarian_units import build_units
    hid = source + '-' + htext(key)[:20]
    units, _ = build_units({'sessions': sessions}, hid)
    # Missing/incomplete assistant messages and excessively long exchanges are excluded,
    # rather than silently extracting a misleading fragment of a real exchange.
    units = [u for u in units if u['user'].strip() and u['assistant'].strip()
             and len(u['user']) + len(u['assistant']) <= 2400]
    raw_language = language('\n'.join(u['user']+'\n'+u['assistant'] for u in units))
    minimum = 2 if source in ('empathetic_ko','oasst2') or (
        source == 'wildchat' and raw_language != 'English') else 4
    if minimum_override is not None:
        minimum = minimum_override
    if len(units) < minimum:
        return None
    if source == 'chronicles':
        # All five sessions retain their order; select at most three exchanges/session.
        by_session = {}
        for u in units:
            by_session.setdefault(u['refs'][0][0], []).append(u)
        units = [u for seq in by_session.values() for u in seq[:3]]
    else:
        units = units[:16]
    text = '\n'.join(u['user'] + '\n' + u['assistant'] for u in units)
    lang = language(text)
    for u in units:
        u['exchange_sha256'] = htext(u['user'] + '\0' + u['assistant'])
    return {'id': hid, 'source': source, 'group_sha256': htext(source + ':' + key),
            'language': lang, 'domain': source, 'units': units, 'source_rows': row_ids,
            'human_origin': source in ('wildchat', 'oasst2'),
            'identity_verified': False if source == 'wildchat' else None}


def extract(args):
    import pyarrow.parquet as pq
    from librarian_units_data import tokenizer
    tok = tokenizer()
    stats = Counter()
    groups = {}
    columns = ['conversation.list.element.' + x for x in
               ('content', 'role', 'toxic', 'redacted', 'language')]
    columns += ['conversation_hash', 'timestamp', 'language', 'toxic', 'redacted',
                'hashed_ip', 'openai_moderation', 'detoxify_moderation']
    for file in sorted(RAW.glob('wildchat-*.parquet')):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=columns):
            stats['wild_rows_scanned'] += batch.num_rows
            langs = batch.column(batch.schema.get_field_index('language')).to_pylist()
            ips = batch.column(batch.schema.get_field_index('hashed_ip')).to_pylist()
            selected_indices = [j for j, (lang, ip) in enumerate(zip(langs, ips))
                                if lang == 'Korean' or (lang == 'English' and
                                    int(htext(ip or '')[:8], 16) % 20 == 0)]
            stats['wild_english_cohort_skipped'] += sum(lang == 'English' for lang in langs) - sum(
                langs[j] == 'English' for j in selected_indices)
            if not selected_indices:
                continue
            batch = batch.take(selected_indices)
            for i, row in enumerate(batch.to_pylist()):
                conv = row['conversation']
                if row['language'] not in ('English', 'Korean') and not any(t.get('language') == 'Korean' for t in conv):
                    continue
                has_ko = row['language'] == 'Korean' or any(t.get('language') == 'Korean' for t in conv)
                if (row['toxic'] or row['redacted'] or
                    any(t.get('toxic') or t.get('redacted') for t in conv) or
                    any(m.get('flagged') or any(v is True for v in (m.get('categories') or {}).values())
                        for m in (row.get('openai_moderation') or [])) or
                    any(max((v or 0 for v in m.values()), default=0) >= .25
                        for m in (row.get('detoxify_moderation') or []))):
                    stats['wild_filtered'] += 1
                    continue
                text = '\n'.join(t['content'] for t in conv)
                if not safe_text(text):
                    stats['wild_filtered'] += 1
                    continue
                key = row.get('hashed_ip')
                if not key:
                    stats['wild_no_group'] += 1
                    continue
                # hashed_ip is a conservative split bucket, never proof of personal identity.
                g = groups.setdefault(key, {})
                cid = row['conversation_hash']
                if cid not in g:
                    g[cid] = {'row_id': cid, 'shard': file.name, 'timestamp': str(row['timestamp']),
                              'turns': [{'role': t['role'], 'text': t['content']}
                                        for t in conv if t['role'] in ('user', 'assistant')]}
        print(json.dumps({'scanned_shard': file.name, 'rows': stats['wild_rows_scanned'],
                          'eligible_ip_buckets': len(groups)}), flush=True)
    histories = []
    for key, conversations in groups.items():
        convs = sorted(conversations.values(), key=lambda c: (c['timestamp'], c['row_id']))
        seen = set()
        sessions = []
        rows = []
        for c in convs:
            # Deduplicate full repeated exchanges caused by conversation continuations.
            turns = []
            for at in range(len(c['turns']) - 1):
                a, b = c['turns'][at:at + 2]
                if a['role'] != 'user' or b['role'] != 'assistant':
                    continue
                sig = htext(a['text'] + '\0' + b['text'])
                if sig in seen:
                    continue
                seen.add(sig)
                turns.extend([a, b])
            if turns:
                sessions.append({'date': c['timestamp'][:10], 'app': 'unknown',
                                 'project_folder': 'unknown', 'turns': turns})
                rows.append({'id': c['row_id'], 'shard': c['shard']})
        h = history_units('wildchat', key, sessions, rows, tok,
                          minimum_override=1 if args.action=='mine_ack' else 2 if args.action=='mine' else None)
        if h:
            h['conversation_count'] = len(sessions)
            histories.append(h)
    stats['wild_eligible_histories'] = len(histories)
    wild_counts = Counter(h['language'] for h in histories)
    if args.action=='mine_ack':
        return mine_ack(histories,tok)
    if args.action=='mine':
        return mine_train(histories,tok)
    # Prefer multiconversation buckets, independently of any model score or label.
    selected = []
    quotas = {'English': 42, 'Korean': 24, 'Korean with English technical terms': 18}
    for lang, quota in quotas.items():
        pool = [h for h in histories if h['language'] == lang]
        pool.sort(key=lambda h: (h['conversation_count'] < 2, htext('91110:' + h['id'])))
        selected.extend(pool[:quota])
    del histories, groups
    # Chronicles is an explicitly marked LLM-created supplemental source.
    for file in RAW.glob('chronicles-*.parquet'):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                text = '\n'.join(t for name in ('first', 'second', 'third', 'fourth', 'fifth')
                                 for t in row[name + '_session_dialogue'])
                if not safe_text(text):
                    continue
                sessions = []
                for name in ('first', 'second', 'third', 'fourth', 'fifth'):
                    texts, speakers = row[name + '_session_dialogue'], row[name + '_session_speakers']
                    # Fixed A/B mapping across every session, no sibling/role splicing.
                    turns = [{'role': 'user' if s.endswith(' A') else 'assistant', 'text': t}
                             for t, s in zip(texts, speakers)]
                    sessions.append({'date': 'unknown', 'app': 'unknown', 'project_folder': 'unknown', 'turns': turns})
                h = history_units('chronicles', row['dataID'], sessions,
                                  [{'id': row['dataID'], 'shard': file.name}], tok)
                if h:
                    h['session_intervals'] = row['time_interval']
                    selected.append(h)
                if sum(h['source'] == 'chronicles' for h in selected) >= 12:
                    break
            if sum(h['source'] == 'chronicles' for h in selected) >= 12:
                break
    # OASST root-to-leaf paths, entire source reserved for selection; no siblings joined.
    nodes = {}
    for file in RAW.glob('oasst2-*.parquet'):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=256):
            for r in batch.to_pylist():
                if (r['lang'] not in ('en', 'ko') or r['deleted'] or r['synthetic'] or
                    r['review_result'] is not True or not safe_text(r['text']) or
                    max((v or 0 for v in (r.get('detoxify') or {}).values()), default=0) >= .25):
                    continue
                labels = dict(zip((r.get('labels') or {}).get('name', []), (r.get('labels') or {}).get('value', [])))
                if any((labels.get(k) or 0) >= .1 for k in ('pii', 'sexual_content', 'hate_speech', 'violence')):
                    continue
                nodes[r['message_id']] = r
    used_trees = set()
    oasst_histories = []
    def path_depth(r):
        n = 1
        while r['parent_id'] in nodes:
            n += 1
            r = nodes[r['parent_id']]
        return n
    for r in sorted(nodes.values(), key=lambda r: (-path_depth(r), htext(r['message_id']))):
        if r['role'] != 'assistant' or r['message_tree_id'] in used_trees:
            continue
        path = [r]
        while path[-1]['parent_id'] in nodes:
            path.append(nodes[path[-1]['parent_id']])
        path.reverse()
        if path[0]['parent_id'] is not None or len(path) < 4:
            continue
        turns = [{'role': 'user' if n['role'] == 'prompter' else 'assistant', 'text': n['text']} for n in path]
        h = history_units('oasst2', r['message_tree_id'], [{'date': 'unknown', 'app': 'unknown',
                          'project_folder': 'unknown', 'turns': turns}],
                          [{'id': n['message_id'], 'shard': 'oasst2-0000.parquet'} for n in path], tok)
        if h:
            used_trees.add(r['message_tree_id'])
            oasst_histories.append(h)
    oasst_histories.sort(key=lambda h: (h['language'] == 'English', h['id']))
    selected.extend(oasst_histories[:24])
    # Small Korean supplement: preserve the original GPT provenance, never call it human.
    for file in RAW.glob('empathetic_ko-*.parquet'):
        rows = pq.read_table(file).to_pylist()
        rows.sort(key=lambda r: htext(r['instruction'] + r['output']))
        count = 0
        for index, row in enumerate(rows):
            if row['type'] != 'multi_3' or not safe_text(row['instruction'] + row['output']):
                continue
            parts = re.split(r'(질문:|답변:)', row['instruction'])
            if len(parts) < 3:
                continue
            turns = [{'role': 'user' if parts[i] == '질문:' else 'assistant', 'text': parts[i+1].strip()}
                     for i in range(1, len(parts) - 1, 2)]
            turns.append({'role': 'assistant', 'text': row['output']})
            h = history_units('empathetic_ko', htext(row['instruction']), [{'date': 'unknown', 'app': 'unknown',
                             'project_folder': 'unknown', 'turns': turns}],
                              [{'id': htext(row['instruction']), 'shard': file.name}], tok)
            if h:
                h['generator'] = row['source']
                selected.append(h)
                count += 1
            if count >= 8:
                break
    # Exact duplicate exchanges connect whole source groups before split assignment.
    parent = {h['id']: h['id'] for h in selected}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owners = {}
    for h in selected:
        for u in h['units']:
            sig = u['exchange_sha256']
            if sig in owners:
                a, b = sorted((find(h['id']), find(owners[sig])))
                parent[b] = a
            owners[sig] = h['id']
    for h in selected:
        component = find(h['id'])
        h['split_group_sha256'] = htext(component)
        h['split'] = ('selection_dev' if h['source'] == 'oasst2' else
                      'real_heldout' if int(htext('split:' + component)[:8], 16) % 5 == 0 else 'train')
        if h['source'] == 'empathetic_ko':
            # This artificial supplement is never part of the real-data heldout.
            h['split'] = 'train'
    # Explicit different-bucket unrelated candidates, never cross split boundaries.
    # The annotators still decide the relation; different IPs are not identity proof.
    cross = []
    for lang in ('English', 'Korean', 'Korean with English technical terms'):
        pool = [h for h in selected if h['source'] == 'wildchat' and h['split'] == 'train'
                and h['language'] == lang]
        for a, b in zip(pool[:4], pool[4:8]):
            pair_units = sorted([a['units'][0], b['units'][-1]], key=lambda u: (u['header']['date'], u['id']))
            hid = 'crossuser-' + htext(a['id']+b['id'])[:20]
            cross.append({'id': hid, 'source': 'wildchat', 'domain': 'wildchat', 'language': lang,
                'split': 'train', 'group_sha256': htext(hid), 'split_group_sha256': htext(hid),
                'cross_group_sha256': [a['group_sha256'], b['group_sha256']],
                'human_origin': True, 'identity_verified': False,
                'source_rows': a['source_rows']+b['source_rows'], 'units': pair_units,
                'conversation_count': 2})
    selected.extend(cross)
    # Small OASST paths still get ten retrieval candidates. Only original path
    # units may be positives or hard negatives; other same-split paths are easy
    # distractors and never become a fabricated chronological save history.
    for h in selected:
        h['core_unit_count'] = len(h['units'])
        if h['id'].startswith('crossuser-') or h['core_unit_count'] >= 10:
            continue
        others = [v for v in selected if v['id'] != h['id'] and v['source'] == h['source']
                  and v['split'] == h['split'] and not v['id'].startswith('crossuser-')]
        others.sort(key=lambda v: (v['language'] != h['language'], htext(h['id']+v['id'])))
        h['units'] = list(h['units'])
        for other in others:
            for u in other['units'][:other.get('core_unit_count', len(other['units']))]:
                if u['id'] not in {x['id'] for x in h['units']}:
                    h['units'].append(u)
                if len(h['units']) >= 10:
                    break
            if len(h['units']) >= 10:
                break
    from librarian_units import prepare
    prepared_cache = {}
    for h in selected:
        for u in h['units']:
            if u['id'] not in prepared_cache:
                prepared_cache[u['id']] = (prepare(u, tok, budget=96), prepare(u, tok, budget=62))
            u['prepared_text'], u['prepared_save_text'] = prepared_cache[u['id']]
        write(OUT / 'private/histories' / (h['id'] + '.json'), h)
    meta = [{k: v for k, v in h.items() if k not in ('units', 'session_intervals')} | {
        'unit_ids_and_hashes': [{'id': u['id'], 'sha256': u['exchange_sha256']} for u in h['units']]}
        for h in selected]
    write(OUT / 'extraction.json', {'complete': True, 'selection_seed': 91110,
        'builder_sha256': digest(HERE / 'librarian_units.py'),
        'extraction_script_sha256': digest(Path(__file__)),
        'sources_sha256': digest(OUT/'sources.json'),
        'filters': {'pii_pattern': PII.pattern, 'forbidden_pattern': FORBIDDEN.pattern,
                    'moderation_score_max_exclusive': .25,
                    'english_ip_cohort_modulus': 20, 'english_ip_cohort_remainder': 0,
                    'source_language_gate': ['English', 'Korean'],
                    'max_exchange_characters': 2400},
        'wild_language_available': dict(wild_counts), 'statistics': dict(stats),
        'selected_counts': dict(Counter(h['source'] + '/' + h['split'] + '/' + h['language'] for h in selected)),
        'oasst_eligible': dict(Counter(h['language'] for h in oasst_histories)),
        'wild_group_caveat': 'hashed_ip buckets do not establish same-person identity',
        'histories': meta})
    print(json.dumps({'histories': len(selected), 'counts': dict(Counter(
        h['source'] + '/' + h['split'] + '/' + h['language'] for h in selected))}), flush=True)


CORRECTION = re.compile(r'\b(?:actually|instead|replace|correction|i meant|change .{0,60} to|'
                        r'switch .{0,40} to|make it|no[,!] )|아니|대신|말고|바꿔|정정|변경',re.I)
ACK = re.compile(r'^(?:thanks?|thank you|ok(?:ay)?|great|got it|understood|안녕|감사|고마워|고맙|네|넵|ㅇㅋ|알겠)',re.I)


def mine_ack(histories,tok):
    """Find genuine short whole-exchange acknowledgement candidates, never synthesize.

    A single-exchange bucket can be annotated with an earlier training-only unit;
    its original standalone source unit remains independently provenance-verifiable.
    """
    from librarian_units import prepare
    assert not (OUT/'train.json').exists()
    path=OUT/'extraction.json'
    extraction=json.loads(path.read_text(encoding='utf-8'))
    assert not extraction.get('ack_candidate_mining'), 'ACK_CANDIDATES_ALREADY_FIXED'
    previous=extraction['histories']
    existing_ids={h['id'] for h in previous}
    used={u['sha256'] for h in previous for u in h['unit_ids_and_hashes']}
    anchors=[]
    for meta in previous:
        if meta['source']=='wildchat' and meta['split']=='train' and not meta['id'].startswith('crossuser-'):
            h=json.loads((OUT/'private/histories'/(meta['id']+'.json')).read_text(encoding='utf-8'))
            anchors += [(h,u) for u in h['units'][:h['core_unit_count']]]
    candidates=[]
    for h in histories:
        if h['id'] in existing_ids or int(htext('split:'+h['id'])[:8],16)%5==0:
            continue
        if any(u['exchange_sha256'] in used for u in h['units']):
            continue
        ack=[i for i,u in enumerate(h['units']) if ACK.search(u['user'].strip())
             and len(u['user'])<=80 and len(u['assistant'])<=400]
        if ack:
            candidates.append((h,ack[0]))
    chosen=[]
    for lang,quota in [('English',16),('Korean',12),('Korean with English technical terms',4)]:
        pool=sorted([(h,i) for h,i in candidates if h['language']==lang],key=lambda item:item[0]['id'])
        chosen+=pool[:quota]
    added=[]
    for h,index in chosen:
        if any(u['exchange_sha256'] in used for u in h['units']):
            continue
        ack=h['units'][index]
        valid=[(owner,u) for owner,u in anchors if owner['language']==h['language']
               and u['header']['date']<ack['header']['date']]
        if index==0 and not valid:
            continue
        used.update(u['exchange_sha256'] for u in h['units'])
        h.update(split='train',split_group_sha256=htext(h['id']),core_unit_count=len(h['units']),
                 collection_phase='train-only-real-acknowledgement-candidates')
        for u in h['units']:
            u['prepared_text']=prepare(u,tok,budget=96)
            u['prepared_save_text']=prepare(u,tok,budget=62)
        added.append(h)
        if index==0:
            owner,old=min(valid,key=lambda item:(item[1]['header']['date'],item[1]['id']))
            hid='crossuser-ack-'+htext(old['id']+ack['id'])[:20]
            added.append({'id':hid,'source':'wildchat','domain':'wildchat','language':h['language'],
                'split':'train','group_sha256':htext(hid),'split_group_sha256':htext(hid),
                'core_unit_count':2,'units':[old,ack],
                'cross_group_sha256':[owner['group_sha256'],h['group_sha256']],
                'source_rows':owner['source_rows']+h['source_rows'],
                'human_origin':True,'identity_verified':False,
                'collection_phase':'train-only-real-acknowledgement-candidates'})
    for h in added:
        write(OUT/'private/histories'/(h['id']+'.json'),h)
        previous.append({k:v for k,v in h.items() if k not in ('units','session_intervals')}|{
            'unit_ids_and_hashes':[{'id':u['id'],'sha256':u['exchange_sha256']} for u in h['units']]})
    extraction['ack_candidate_mining']={'complete':True,'source':'wildchat',
        'candidate_signal':ACK.pattern,'max_user_characters':80,'max_reply_characters':400,
        'before_any_model_selection_or_training':True,'no_heldout_labels_or_predictions_read':True,
        'not_gold_labels':True,'all_pairs_require_independent_and_prepared_audits':True,
        'candidate_histories':dict(Counter(h['language'] for h,_ in candidates)),
        'added_histories':dict(Counter(h['language'] for h in added)),
        'script_sha256':digest(Path(__file__))}
    extraction['selected_counts']=dict(Counter(h['source']+'/'+h['split']+'/'+h['language'] for h in previous))
    write(path,extraction)
    print(json.dumps(extraction['ack_candidate_mining']),flush=True)


def mine_train(histories,tok):
    """Train-only rare-relation candidates, chosen from ORIGINAL text before labels.

    No heldout labels, model scores, old benchmark text or generated replacements
    are consulted. Annotation and blind/input audits still decide every example.
    """
    from librarian_units import prepare
    path=OUT/'extraction.json'
    extraction=json.loads(path.read_text(encoding='utf-8'))
    if extraction.get('rare_candidate_mining'):
        raise RuntimeError('RARE_CANDIDATES_ALREADY_FIXED')
    previous=extraction['histories']
    existing_ids={h['id'] for h in previous}
    previous_hashes={u['sha256'] for h in previous for u in h['unit_ids_and_hashes']}
    candidates=[]
    for h in histories:
        if h['id'] in existing_ids or int(htext('split:'+h['id'])[:8],16)%5==0:
            continue
        if any(u['exchange_sha256'] in previous_hashes for u in h['units']):
            continue
        corrections=sum(bool(CORRECTION.search(u['user'])) for u in h['units'])
        acknowledgements=sum(bool(ACK.search(u['user'].strip())) and len(u['user'])<=80
                             and len(u['assistant'])<=400 for u in h['units'])
        if not corrections and not acknowledgements:
            continue
        h['mining_signals']={'correction_candidates':corrections,'acknowledgement_candidates':acknowledgements}
        candidates.append(h)
    selected=[]
    for lang,quota in [('English',16),('Korean',12),('Korean with English technical terms',8)]:
        pool=[h for h in candidates if h['language']==lang]
        pool.sort(key=lambda h:(-bool(h['mining_signals']['correction_candidates']),
                     -h['mining_signals']['acknowledgement_candidates'],-h['mining_signals']['correction_candidates'],h['id']))
        selected+=pool[:quota]
    training_pool=[]
    for meta in previous:
        if meta['source']=='wildchat' and meta['split']=='train' and not meta['id'].startswith('crossuser-'):
            training_pool.append(json.loads((OUT/'private/histories'/(meta['id']+'.json')).read_text(encoding='utf-8')))
    used=set(previous_hashes)
    committed=[]
    for h in selected:
        if any(u['exchange_sha256'] in used for u in h['units']):
            continue
        used.update(u['exchange_sha256'] for u in h['units'])
        h.update(split='train',split_group_sha256=htext(h['id']),core_unit_count=len(h['units']),
                 collection_phase='train-only-rare-candidate-mining')
        for u in h['units']:
            u['prepared_text']=prepare(u,tok,budget=96)
            u['prepared_save_text']=prepare(u,tok,budget=62)
        if len(h['units'])<10:
            others=sorted(training_pool,key=lambda o:(o['language']!=h['language'],htext(h['id']+o['id'])))
            for other in others:
                for u in other['units'][:other['core_unit_count']]:
                    if u['id'] not in {x['id'] for x in h['units']}:
                        h['units'].append(u)
                    if len(h['units'])>=10:
                        break
                if len(h['units'])>=10:
                    break
        write(OUT/'private/histories'/(h['id']+'.json'),h)
        committed.append({k:v for k,v in h.items() if k not in ('units','session_intervals')}|{
            'unit_ids_and_hashes':[{'id':u['id'],'sha256':u['exchange_sha256']} for u in h['units']]})
    extraction['histories']+=committed
    extraction['rare_candidate_mining']={'complete':True,'source':'wildchat','phase':'before any model selection or training',
        'selection':'literal correction / short acknowledgement signals in unlabelled, train-eligible original histories',
        'not_gold_labels':True,'no_heldout_labels_or_model_scores_used':True,
        'correction_pattern':CORRECTION.pattern,'acknowledgement_pattern':ACK.pattern,
        'eligible_candidates':dict(Counter(h['language'] for h in candidates)),
        'selected':dict(Counter(h['language'] for h in committed)),
        'minimum_original_exchanges':2,'script_sha256':digest(Path(__file__))}
    extraction['selected_counts']=dict(Counter(h['source']+'/'+h['split']+'/'+h['language'] for h in extraction['histories']))
    write(path,extraction)
    print(json.dumps({'new_train_histories':len(committed),'counts':extraction['rare_candidate_mining']['selected']}),flush=True)


def reserve_mixed_heldout(args):
    """Reserve one whole rare-language group before its annotation and any model load.

    This affects only our NEW collection. Prior round3 splits are never modified.
    No labels or model predictions are read; every affected item must be unannotated.
    """
    assert not (OUT/'train.json').exists() and not (OUT/'weights').exists()
    path=OUT/'extraction.json'
    extraction=json.loads(path.read_text(encoding='utf-8'))
    metas=extraction['histories']
    mixed=[h for h in metas if h['source']=='wildchat' and h['language']=='Korean with English technical terms'
           and not h['id'].startswith('crossuser-')]
    if any(h['split']=='real_heldout' for h in mixed):
        print(json.dumps({'mixed_heldout_already_reserved':True}),flush=True)
        return
    components=Counter(h['split_group_sha256'] for h in metas)
    eligible=[h for h in mixed if components[h['split_group_sha256']]==1]
    assert eligible, 'NO_INDEPENDENT_MIXED_COMPONENT'
    chosen=min(eligible,key=lambda h:h['id'])
    records={h['id']:json.loads((OUT/'private/histories'/(h['id']+'.json')).read_text(encoding='utf-8'))
             for h in metas}
    affected={chosen['id']}
    for h in records.values():
        if h['split']=='train' and any(u['history']==chosen['id'] for u in h['units'][h['core_unit_count']:]):
            affected.add(h['id'])
    assert all(not (OUT/'private/primary'/(hid+'.json')).exists() for hid in affected), 'ANNOTATION_ALREADY_BEGUN'
    records[chosen['id']]['split']='real_heldout'
    for hid in affected:
        h=records[hid]
        h['units']=h['units'][:h['core_unit_count']]
        pool=[o for o in records.values() if o['id']!=hid and o['source']==h['source']
              and o['split']==h['split'] and not o['id'].startswith('crossuser-')]
        pool.sort(key=lambda o:(o['language']!=h['language'],htext(hid+o['id'])))
        for other in (pool if len(h['units'])<10 else []):
            for u in other['units'][:other['core_unit_count']]:
                if u['id'] not in {x['id'] for x in h['units']}:
                    h['units'].append(u)
                if len(h['units'])>=10:
                    break
            if len(h['units'])>=10:
                break
        write(OUT/'private/histories'/(hid+'.json'),h)
    for index,h in enumerate(metas):
        if h['id'] in affected:
            raw=records[h['id']]
            metas[index]={k:v for k,v in raw.items() if k not in ('units','session_intervals')}|{
                'unit_ids_and_hashes':[{'id':u['id'],'sha256':u['exchange_sha256']} for u in raw['units']]}
    extraction['rare_language_split_reservation']={'complete':True,'language':'Korean with English technical terms',
        'heldout_history':chosen['id'],'affected_unannotated_histories':sorted(affected),
        'reason':'guarantee a descriptive whole-group heldout denominator for a rare language stratum',
        'before_any_model_selection_or_training':True,'no_labels_or_predictions_read':True,
        'script_sha256':digest(Path(__file__))}
    extraction['selected_counts']=dict(Counter(h['source']+'/'+h['split']+'/'+h['language'] for h in metas))
    write(path,extraction)
    print(json.dumps(extraction['rare_language_split_reservation']),flush=True)


def balance_ack_anchors(args):
    """Vary existing records using only train proposal indices, never test labels."""
    assert not (OUT/'train.json').exists()
    path=OUT/'extraction.json'
    extraction=json.loads(path.read_text(encoding='utf-8'))
    records={m['id']:json.loads((OUT/'private/histories'/(m['id']+'.json')).read_text(encoding='utf-8'))
             for m in extraction['histories']}
    usage=Counter()
    for h in records.values():
        if h['source']!='wildchat' or h['split']!='train' or h['id'].startswith('crossuser-ack-'):
            continue
        p=OUT/'private/primary'/(h['id']+'.json')
        if p.exists():
            primary=json.loads(p.read_text(encoding='utf-8'))
            for pair in primary.get('pairs',[]):
                usage.update(h['units'][pair[k]]['id'] for k in ('old','new'))
    anchors=[(h,u) for h in records.values() if h['source']=='wildchat' and h['split']=='train'
             and not h['id'].startswith('crossuser-') and not h.get('collection_phase')
             for u in h['units'][:h['core_unit_count']]]
    changed=[]
    unavailable=[]
    for h in sorted(records.values(),key=lambda h:h['id']):
        if not h['id'].startswith('crossuser-ack-'):
            continue
        assert not (OUT/'private/primary'/(h['id']+'.json')).exists(), 'ACK_ANNOTATION_ALREADY_BEGUN'
        ack=h['units'][1]
        candidates=[(owner,u) for owner,u in anchors if owner['language']==h['language']
                    and u['header']['date']<ack['header']['date'] and usage[u['id']]<3]
        if not candidates:
            unavailable.append(h['id'])
            continue
        owner,old=min(candidates,key=lambda item:(usage[item[1]['id']],htext(h['id']+item[1]['id'])))
        usage[old['id']]+=1
        base=records[ack['history']]
        h['units']=[old,ack]
        h['cross_group_sha256']=[owner['group_sha256'],base['group_sha256']]
        h['source_rows']=owner['source_rows']+base['source_rows']
        write(OUT/'private/histories'/(h['id']+'.json'),h)
        changed.append(h['id'])
    for i,m in enumerate(extraction['histories']):
        if m['id'] in changed:
            h=records[m['id']]
            extraction['histories'][i]={k:v for k,v in h.items() if k not in ('units','session_intervals')}|{
                'unit_ids_and_hashes':[{'id':u['id'],'sha256':u['exchange_sha256']} for u in h['units']]}
    extraction['ack_anchor_balance']={'complete':True,'changed_histories':changed,
        'without_prior_unused_anchor_capacity':unavailable,'anchor_pair_cap':3,
        'uses_training_proposal_indices_only':True,'no_heldout_labels_or_model_scores_read':True,
        'script_sha256':digest(Path(__file__))}
    write(path,extraction)
    print(json.dumps({'balanced_ack_anchors':len(changed),'no_capacity':len(unavailable)}),flush=True)


def extend_dev(args):
    """Reserve original OASST correction/acknowledgement paths before model selection."""
    import pyarrow.parquet as pq
    from librarian_units_data import tokenizer
    from librarian_units import prepare
    assert not (OUT/'train.json').exists()
    path=OUT/'extraction.json'
    extraction=json.loads(path.read_text(encoding='utf-8'))
    assert not extraction.get('selection_dev_extension'), 'DEV_EXTENSION_ALREADY_FIXED'
    previous=extraction['histories']
    existing={h['id'] for h in previous}
    other_hashes={u['sha256'] for h in previous if h['source']!='oasst2' for u in h['unit_ids_and_hashes']}
    nodes={}
    for file in RAW.glob('oasst2-*.parquet'):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=256):
            for r in batch.to_pylist():
                if (r['lang'] not in ('en','ko') or r['deleted'] or r['synthetic'] or
                    r['review_result'] is not True or not safe_text(r['text']) or
                    max((v or 0 for v in (r.get('detoxify') or {}).values()),default=0)>=.25):
                    continue
                labels=dict(zip((r.get('labels') or {}).get('name',[]),(r.get('labels') or {}).get('value',[])))
                if any((labels.get(k) or 0)>=.1 for k in ('pii','sexual_content','hate_speech','violence')):
                    continue
                nodes[r['message_id']]=r
    tok=tokenizer()
    candidates={}
    for r in nodes.values():
        if r['role']!='assistant':
            continue
        chain=[r]
        while chain[-1]['parent_id'] in nodes:
            chain.append(nodes[chain[-1]['parent_id']])
        chain.reverse()
        if chain[0]['parent_id'] is not None or len(chain)<4:
            continue
        turns=[{'role':'user' if n['role']=='prompter' else 'assistant','text':n['text']} for n in chain]
        h=history_units('oasst2',r['message_tree_id'],[{'date':'unknown','app':'unknown',
            'project_folder':'unknown','turns':turns}],
            [{'id':n['message_id'],'shard':'oasst2-0000.parquet'} for n in chain],tok)
        if not h or h['id'] in existing or any(u['exchange_sha256'] in other_hashes for u in h['units']):
            continue
        ack=any(ACK.search(u['user'].strip()) and len(u['user'])<=100 and len(u['assistant'])<=400
                for u in h['units'][1:])
        correction=any(CORRECTION.search(u['user']) for u in h['units'][1:])
        if not ack and not correction:
            continue
        score=(int(ack),int(correction),len(h['units']))
        if h['id'] not in candidates or score>candidates[h['id']][0]:
            candidates[h['id']]=(score,h)
    pool=sorted(candidates.values(),key=lambda item:(-item[0][0],-item[0][1],-item[0][2],item[1]['id']))
    selected=[h for _,h in pool[:24]]
    old_dev=[json.loads((OUT/'private/histories'/(h['id']+'.json')).read_text(encoding='utf-8'))
             for h in previous if h['source']=='oasst2']
    for h in selected:
        h.update(split='selection_dev',split_group_sha256=htext(h['id']),core_unit_count=len(h['units']),
                 collection_phase='oasst-only-rare-relation-dev-candidates')
        for u in h['units']:
            u['prepared_text']=prepare(u,tok,budget=96)
            u['prepared_save_text']=prepare(u,tok,budget=62)
        for other in sorted(old_dev,key=lambda o:htext(h['id']+o['id'])):
            if len(h['units'])>=10:
                break
            for u in other['units'][:other['core_unit_count']]:
                if u['id'] not in {x['id'] for x in h['units']}:
                    h['units'].append(u)
                if len(h['units'])>=10:
                    break
        write(OUT/'private/histories'/(h['id']+'.json'),h)
        previous.append({k:v for k,v in h.items() if k not in ('units','session_intervals')}|{
            'unit_ids_and_hashes':[{'id':u['id'],'sha256':u['exchange_sha256']} for u in h['units']]})
    extraction['selection_dev_extension']={'complete':True,'before_any_model_selection_or_training':True,
        'selection':'original OASST paths with literal acknowledgement/correction candidates; not forced gold classes',
        'source':'OpenAssistant/oasst2 only','candidate_trees':len(candidates),'added_trees':len(selected),
        'no_heldout_labels_or_predictions_read':True,'script_sha256':digest(Path(__file__))}
    extraction['selected_counts']=dict(Counter(h['source']+'/'+h['split']+'/'+h['language'] for h in previous))
    write(path,extraction)
    print(json.dumps(extraction['selection_dev_extension']),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['download', 'inspect', 'extract', 'mine', 'mine_ack',
                                    'reserve_mixed_heldout','balance_ack_anchors','extend_dev'])
    p.add_argument('--wild-shards', type=int, default=2)
    p.add_argument('--wild-indices', help='Comma separated specific converted shard indices; avoids whole-dataset download')
    p.add_argument('--source', choices=list(SOURCES))
    args = p.parse_args()
    lower_priority()
    (extract if args.action in ('mine','mine_ack') else globals()[args.action])(args)
