"""Frozen-gold-safe targeted real-chat data and a blind train-only diagnostic.

No training. Raw texts, prompts and responses stay in the ignored private tree.
The original round-5 meaning definitions and sequential Codex ledger are reused.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import difflib
import gc
import json
import os
from pathlib import Path
import re
import time

import librarian_round5_data as base

OUT = base.OUT
PRIVATE = base.PRIVATE
WORK = PRIVATE / 'targeted-supersedes'
LIMIT = 700
SEED = 'round5-targeted-20261112'
FROZEN = ('train-3way.jsonl', 'selection-3way.jsonl', 'gold-3way.jsonl')
CHANGE = re.compile(r'아니|정정|수정|바꿔|바꾸|변경|말고|대신|잘못|실수|취소|아까|앞서|이제|다시|actually|instead|correction|replace|I meant|change|rather|make that|switch|no,|not .{1,40} but', re.I)
STRONG = re.compile(r'말고|아니라|정정|대신|바꿔|바꾸|변경|취소|잘못|I meant|instead|correction|replace|make that|switch|not .{1,40} but', re.I)
EXTENDED_KO = re.compile(r'바뀌|바뀐|달라졌|달라진|틀렸|틀린|고쳐|고치|고친|교체|대체|앞으로|원래|이전에는|전에는|지금부터|이번에는|이번엔|이사했|이직했|퇴사했|취직했|결정했|정했|선택했|빼고|빼줘|제외|삭제|없애|지워|반말|존댓말|짧게|간단하게|줄여|늘려|없이|(?:었|였)(?:는데|지만)|(?:을|를) 쓰지|하지 ?마')
ATTRIBUTE_KO = re.compile(r'이름|나이|직업|직장|전공|생일|생년|취향|선호|거주|주소|인원|예산|일정|출발|도착|반말|존댓말')


def lower():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS', 'TOKENIZERS_PARALLELISM'):
        os.environ[key] = 'false' if key == 'TOKENIZERS_PARALLELISM' else '2'
    WORK.mkdir(parents=True, exist_ok=True)


def frozen_hashes():
    return {name: base.digest(PRIVATE / name) for name in FROZEN}


def require_audited_pool():
    """Fail before external labeling when a candidate mutation is unaudited."""
    assert (WORK/'legacy-eval-exclusion.json').is_file(),'LEGACY_NONTRAIN_EXCLUSION_REQUIRED'
    audit=base.read(WORK/'candidate-split-audit.json')
    assert audit['passed'] and audit['frozen_inputs']==frozen_hashes(),'FROZEN_CANDIDATE_AUDIT_INVALID'
    assert audit['candidate_sha256']==base.digest(WORK/'candidate-pool.jsonl'),'CANDIDATE_POOL_REQUIRES_REAUDIT'


def pair_fingerprint(p):
    return 'pair:'+base.h(p['existing']['exchange_sha256']+'\0'+p['new']['exchange_sha256'])


def mining_origin(p):
    """Conservatively mark literal cues, including rows processed before expansion.

    Random means hash-selected from the eligible same-conversation candidate
    pool without any listed literal cue; it does not imply population sampling.
    This metadata is never part of the teacher payload or prepared model input.
    """
    text=p['new']['user']
    return 'cue' if CHANGE.search(text) or STRONG.search(text) or (
        p['language']=='Korean' and (EXTENDED_KO.search(text) or ATTRIBUTE_KO.search(text))) else 'random'


def candidate_order(p):
    cost=sum(len(p[side]['user'])+len(p[side]['assistant']) for side in ('existing','new'))
    bucket=0 if cost<=4000 else 1 if cost<=9000 else 2
    extra_hint=p['language']=='Korean' and EXTENDED_KO.search(p['new']['user']) is not None
    shared_attribute=p['language']=='Korean' and bool(set(ATTRIBUTE_KO.findall(p['new']['user'])) & set(ATTRIBUTE_KO.findall(p['existing']['user'])))
    # English source coverage is handled by the caller. Prefer bounded full
    # exchanges before literal-cue priority, without truncating meaning inputs.
    return (p['language']!='Korean',bucket if p['language']=='English' else 0,
            not shared_attribute,p['candidate_priority'],not extra_hint,bucket,base.h(SEED+p['id']))


def qualify_unit_ids(seq):
    """An OASST prompter node can have several real assistant children.

    Keep the opaque pair/call ID and actual annotation payload unchanged while
    giving the whole user/assistant exchange an unambiguous tokenizer-cache key.
    """
    changed=0
    for p in seq:
        if p['source']!='oasst2':continue
        for side in ('existing','new'):
            u=p[side]
            if 'source_coordinate_id' in u:continue
            original=u['id'];u['source_coordinate_id']=original
            u['id']='oasst2-'+base.h(original+'\0'+u['exchange_sha256']);changed+=1
    return changed


def normalize_pool():
    pool=list(base.rows(WORK/'candidate-pool.jsonl'))
    before={p['id']:base.h(json.dumps(base.payload(p,'A'),ensure_ascii=False)) for p in pool if p['source']=='oasst2'}
    changed=qualify_unit_ids(pool)
    assert all(before[p['id']]==base.h(json.dumps(base.payload(p,'A'),ensure_ascii=False)) for p in pool if p['source']=='oasst2')
    base.jsonl(WORK/'candidate-pool.jsonl',pool)
    audit=base.read(WORK/'lineage-audit.json');audit['oasst2_content_qualified_unit_ids']=True
    base.write(WORK/'lineage-audit.json',audit)
    print(json.dumps({'unit_records_qualified':changed,'annotation_payloads_unchanged':True}),flush=True)


def configure_calls():
    # Only redirect the reusable call/consensus functions; never their old files.
    base.PRIVATE = WORK
    base.LIMIT_CALLS = LIMIT


def protected(graph):
    roots, sigs, ids = set(), set(), set()
    for name in ('gold-3way.jsonl', 'selection-3way.jsonl'):
        for p in base.rows(PRIVATE / name):
            roots.update(graph.find(k) for k in p['component_ids'] + p.get('keys', []))
            for side in ('existing', 'new'):
                u = p[side]
                sigs.add(u['exchange_sha256'])
                if u.get('group_sha256'):
                    roots.update(graph.find(k) for k in base.unit_keys(u))
    for p in base.rows(PRIVATE / 'train-3way.jsonl'):
        ids.add(p['id'])
        ids.add(pair_fingerprint(p))
    return roots, sigs, ids


def quarantine_ids():
    path=WORK/'legacy-eval-exclusion.json'
    return set(base.read(path)['quarantined_pair_ids']) if path.exists() else set()


def prune_legacy_eval():
    state=base.read(PRIVATE/'lineage-final.json');graph=base.Components();graph.parent=state['parent']
    roots=set();sigs=set()
    for path in [base.OLD/'private/units.jsonl',*sorted((base.OLD/'private').glob('*/units.jsonl'))]:
        for u in base.rows(path):
            if u.get('split')!='train':
                roots.update(graph.find(k) for k in base.unit_keys(u));sigs.add(u['exchange_sha256'])
    bad=quarantine_ids();kept=[];counts=Counter()
    for p in base.rows(WORK/'candidate-pool.jsonl'):
        if roots.intersection(p['component_ids']) or any(p[s]['exchange_sha256'] in sigs for s in ('existing','new')):
            bad.add(p['id']);counts[p['source']+'/'+p['language']]+=1
        else:kept.append(p)
    base.jsonl(WORK/'candidate-pool.jsonl',kept)
    base.write(WORK/'legacy-eval-exclusion.json',{'quarantined_pair_ids':sorted(bad),'blocked_components':sorted(roots),
        'blocked_exchange_sha256':sorted(sigs),'raw_text_included':False})
    audit=base.read(WORK/'lineage-audit.json')
    total_counts=Counter(audit.get('legacy_nontrain_quarantine_counts',{}));total_counts.update(counts)
    audit['legacy_nontrain_quarantine_counts']=dict(total_counts)
    audit['candidate_count']=len(kept);audit['counts']=dict(Counter(p['source']+'/'+p['language']+'/'+str(p['candidate_priority']) for p in kept))
    base.write(WORK/'lineage-audit.json',audit)
    print(json.dumps({'legacy_nontrain_quarantined':dict(counts),'candidate_rows':len(kept)}),flush=True)


def allowed(p, graph, roots, sigs, ids):
    p['component_ids'] = sorted({graph.find(k) for k in p['keys']})
    return (p['id'] not in ids and pair_fingerprint(p) not in ids and not roots.intersection(p['component_ids'])
            and all(u['exchange_sha256'] not in sigs for u in (p['existing'], p['new'])))


def mine():
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from librarian_round4_data import safe_text
    pa.set_cpu_count(2)
    state = base.read(PRIVATE / 'lineage-final.json')
    graph = base.Components()
    graph.parent = state['parent']
    roots, sigs, ids = protected(graph)
    # Keep historical selection/dev quarantines; old training roots are allowed.
    # R5's final selection may have joined multiple old components by duplicates.
    for path in [base.OLD / 'private/units.jsonl', *sorted((base.OLD / 'private').glob('*/units.jsonl'))]:
        for u in base.rows(path):
            if u.get('split')!='train':
                roots.update(graph.find(k) for k in base.unit_keys(u))
                sigs.add(u['exchange_sha256'])
    before = frozen_hashes()
    inventory = {p.name: p for root in (base.PILOT / 'raw', base.OLD / 'raw/wildchat') for p in root.glob('wildchat-*.parquet')}
    ledger = base.read(WORK / 'mining-state.json') if (WORK / 'mining-state.json').exists() else {'done': [], 'counts': {}, 'frozen_hashes': before}
    assert ledger['frozen_hashes'] == before, 'FROZEN_INPUT_CHANGED'
    counts = Counter(ledger['counts'])
    known = {p['id'] for path in WORK.glob('candidates-*.jsonl') for p in base.rows(path)}
    def pairs(src, cid, turns, keys):
        units = []
        for at in range(len(turns)-1):
            a, b = turns[at:at+2]
            if a['role'] not in ('user', 'prompter') or b['role'] != 'assistant':
                continue
            lang = a.get('language') or a.get('lang')
            lang = {'en': 'English', 'ko': 'Korean'}.get(lang, lang)
            if lang not in ('Korean', 'English'):
                continue
            u, v = a['content'], b['content']
            if not u.strip() or not v.strip() or len(u)+len(v)>12000 or not safe_text(u+'\n'+v):
                continue
            if a.get('toxic') or a.get('redacted') or b.get('toxic') or b.get('redacted'):
                continue
            sig = base.h(u+'\0'+v)
            if sig in sigs:
                continue
            raw = keys[0].rsplit(':', 1)[-1]
            identity = (a['source_message_id']+':'+b['source_message_id']) if a.get('source_message_id') and b.get('source_message_id') else (str(cid)+':'+str(at))
            unit = {'id': src+'-'+base.h(identity), 'source': src,
                    'user': u, 'assistant': v, 'history': src+'-'+base.h(cid),
                    'refs': [[0,at], [0,at+1]], 'exchange_sha256': sig,
                    'group_sha256': raw, 'domain': src+'-real-conversation',
                    'language': lang, 'header': {}}
            if src == 'wildchat':
                unit['wildchat_evidence'] = {'conversation_id': cid, 'original_turn_index': at,
                    'original_group_sha256': raw, 'official_user_language': lang}
            units.append(unit)
        result = []
        for i, new in enumerate(units):
            if i == 0:
                continue
            # Full explicit corrections first, followed by all weak cues and a
            # deterministic hard-negative sample. Candidate heuristics are hidden.
            strength = 0 if STRONG.search(new['user']) else 1 if CHANGE.search(new['user']) else 2
            if strength == 2 and int(base.h(new['id'])[:8],16)%5:
                continue
            old_options = [units[i-1]]
            if strength < 2 and i>1:
                words = set(re.findall(r'[\w]+', new['user'].lower()))
                match = max(units[max(0,i-8):i], key=lambda u: len(words & set(re.findall(r'[\w]+',u['user'].lower()))))
                if match['id'] != old_options[0]['id']:
                    old_options.append(match)
            for old in old_options:
                if old['language'] != new['language']:
                    continue
                p = base.make_pair(old, new, ('targeted_explicit_change_cue', 'targeted_weak_change_cue', 'targeted_followup_restatement_subtopic')[strength])
                if not p:
                    continue
                p['keys'] = sorted(set(p['keys']+keys))
                p['candidate_priority'] = strength
                p['language'] = new['language']
                p['language_detail'] = new['language']+' (official user-turn metadata)'
                if p['id'] not in known and allowed(p, graph, roots, sigs, ids):
                    known.add(p['id']); result.append(p)
        return result
    for fi, path in enumerate(sorted(inventory.values())):
        if path.name in ledger['done']:
            continue
        shard = []
        # Project metadata first and materialize source text only for eligible
        # public conversations. The frozen full-inventory graph already unions
        # every top/user raw-IP and repeated conversation edge in these shards.
        columns = ['conversation.list.element.'+k for k in ('content','hashed_ip','role','language','toxic','redacted')]
        columns += ['language','conversation_hash','hashed_ip','toxic','redacted']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=columns,use_threads=False):
            conv = batch.column(batch.schema.get_field_index('conversation'))
            flat = conv.flatten(); offsets=conv.offsets.to_pylist(); start=offsets[0]
            ips = pc.struct_field(flat,'hashed_ip').to_pylist()
            langs = pc.struct_field(flat,'language').to_pylist()
            roles = pc.struct_field(flat,'role').to_pylist()
            top = {k:batch.column(batch.schema.get_field_index(k)).to_pylist() for k in ('conversation_hash','hashed_ip','language','toxic','redacted')}
            selected=[]
            for ri,cid in enumerate(top['conversation_hash']):
                counts['wildchat_inventory_rows']+=1
                if top['toxic'][ri] or top['redacted'][ri]:
                    continue
                lo,hi=offsets[ri]-start,offsets[ri+1]-start
                user_langs={langs[j] for j in range(lo,hi) if roles[j]=='user'}
                if not user_langs.intersection({'Korean','English'}):
                    continue
                if sum(roles[j]=='user' for j in range(lo,hi))<2:
                    continue
                # Korean first: no Korean subsampling; English inventory is
                # deterministic and broad enough for the 700-call annotation cap.
                if 'Korean' not in user_langs and int(base.h(cid)[:8],16)%3:
                    continue
                raw_ips={top['hashed_ip'][ri]}|{ips[j] for j in range(lo,hi) if roles[j]=='user'}
                keys=['wildchat:raw:'+base.h('wildchat:'+ip) for ip in sorted(x for x in raw_ips if x)]
                if not keys:
                    continue
                # Unknown provenance cannot be silently admitted to this run.
                if any(k not in graph.parent for k in keys):
                    counts['unknown_inventory_provenance']+=1;continue
                if roots.intersection(graph.find(k) for k in keys):
                    counts['protected_conversations']+=1;continue
                selected.append((ri,cid,keys))
            actual=batch.take(pa.array([x[0] for x in selected],type=pa.int64())).to_pylist() if selected else []
            for r,(_,cid,keys) in zip(actual,selected):
                if any(t.get('toxic') or t.get('redacted') for t in r['conversation']):
                    continue
                shard.extend(pairs('wildchat',cid,r['conversation'],keys))
        target=WORK/('candidates-'+path.stem+'.jsonl')
        base.jsonl(target,shard)
        counts.update(p['source']+'/'+p['language']+'/'+str(p['candidate_priority']) for p in shard)
        ledger['done'].append(path.name);ledger['counts']=dict(counts)
        base.write(WORK/'mining-state.json',ledger)
        print(json.dumps({'stage':'mine','shard':fi+1,'of':len(inventory),'new_pairs':len(shard),'counts':dict(counts)}),flush=True)
    if 'oasst2' not in ledger['done']:
        nodes={}
        for path in sorted((base.PILOT/'raw').glob('oasst2-*.parquet')):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256,use_threads=False):
                for r in batch.to_pylist():
                    if r['lang']=='en' and not r['deleted'] and not r['synthetic'] and r['review_result'] is True and safe_text(r['text']):
                        nodes[r['message_id']]=r
        shard=[]
        # Each candidate is a real ancestor path; never join sibling replies.
        for r in sorted(nodes.values(),key=lambda r:base.h(r['message_id'])):
            if r['role']!='assistant':continue
            path=[r]
            while path[-1]['parent_id'] in nodes:path.append(nodes[path[-1]['parent_id']])
            path.reverse()
            if len(path)<4 or path[0]['parent_id'] is not None:continue
            cid=r['message_tree_id']
            keys=['oasst2:group:'+base.h('oasst2:'+cid),'oasst2:history:oasst2-'+base.h(cid)[:20]]
            if roots.intersection(graph.find(k) for k in keys):continue
            shard.extend(pairs('oasst2',cid,[{'role':t['role'],'content':t['text'],'lang':t['lang'],'source_message_id':t['message_id']} for t in path],keys))
        base.jsonl(WORK/'candidates-oasst2.jsonl',shard)
        counts.update(p['source']+'/'+p['language']+'/'+str(p['candidate_priority']) for p in shard)
        ledger['done'].append('oasst2');ledger['counts']=dict(counts);base.write(WORK/'mining-state.json',ledger)
    reservoir=defaultdict(list)
    caps={0:14000,1:6000,2:2000}
    for path in sorted(WORK.glob('candidates-*.jsonl')):
        for p in base.rows(path):
            cell=(p['source'],p['language'],p['candidate_priority'])
            reservoir[cell].append(p)
            cap=caps[p['candidate_priority']]
            if len(reservoir[cell])>=cap*2:
                reservoir[cell].sort(key=lambda p:base.h(SEED+p['id']))
                del reservoir[cell][cap:]
    pool=[]
    for cell,seq in reservoir.items():
        seq.sort(key=lambda p:base.h(SEED+p['id']))
        pool.extend(seq[:caps[cell[2]]])
    # Recheck after all graph aliases have been introduced and deduplicate pair IDs.
    pool=list({pair_fingerprint(p):p for p in pool if allowed(p,graph,roots,sigs,ids)}.values())
    pool.sort(key=lambda p:(p['language']!='Korean',p['candidate_priority'],base.h(SEED+p['id'])))
    qualify_unit_ids(pool)
    base.jsonl(WORK/'candidate-pool.jsonl',pool)
    base.write(WORK/'lineage-audit.json',{'passed':True,'candidate_count':len(pool),'counts':dict(Counter(p['source']+'/'+p['language']+'/'+str(p['candidate_priority']) for p in pool)),
        'frozen_hashes':before,'inventory_files':len(inventory),'lineage_sha256':base.digest(PRIVATE/'lineage-final.json'),
        'exclusion':'whole raw-IP/conversation/tree components, gold both halves, selection, exact exchange duplicates, old dev/selection',
        'raw_text_included':False})
    assert frozen_hashes()==before
    print(json.dumps({'stage':'mine_done','candidates':len(pool)}),flush=True)


def annotate():
    configure_calls()
    require_audited_pool()
    pool=list(base.rows(WORK/'candidate-pool.jsonl'))
    pool.sort(key=candidate_order)
    if not (WORK/'processing-order.json').exists():
        base.write(WORK/'processing-order.json',{'introduced_after_started_calls':sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl')),
            'order':'Korean first; within mining-cue priority, whole-pair character buckets <=4000, <=9000, longer, then deterministic hash',
            'meaning_inputs_untruncated':True,'per_item_labels_or_model_scores_in_sort_key':False})
    ordering=base.read(WORK/'processing-order.json')
    if 'extended_korean_hints_after_started_calls' not in ordering:
        ordering['extended_korean_hints_after_started_calls']=sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl'))
        ordering['extended_korean_hints']='Additional literal state/preference-change, correction, negation and output-style expressions, before length buckets within the original mining priority; never a label.'
        base.write(WORK/'processing-order.json',ordering)
    if 'korean_target_then_all_remaining_english_after_started_calls' not in ordering:
        ordering['korean_target_then_all_remaining_english_after_started_calls']=sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl'))
        ordering['allocation']='Korean until 300 agreed positives; all remaining calls English WildChat/OASST2, including after English reaches 300.'
        ordering['random_minimum_share']=0.3
        base.write(WORK/'processing-order.json',ordering)
    if 'shared_korean_attribute_order_after_started_calls' not in ordering:
        ordering['shared_korean_attribute_order_after_started_calls']=sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl'))
        ordering['shared_korean_attribute_order']='Same listed literal attribute in both user texts first; candidate order only, no filtering or labels.'
        base.write(WORK/'processing-order.json',ordering)
    if 'english_oasst2_coverage_after_started_calls' not in ordering:
        ordering['english_oasst2_coverage_after_started_calls']=sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl'))
        ordering['english_oasst2_coverage']='After Korean target, prioritize OASST2 until at least 360 planned English OASST2 pairs, then combined English order; no label-dependent source selection.'
        base.write(WORK/'processing-order.json',ordering)
    if 'english_length_first_after_started_calls' not in ordering:
        ordering['english_length_first_after_started_calls']=sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl'))
        ordering['english_length_first']='Within source allocation, full-pair character bucket before literal-cue priority; no truncation or label-based order.'
        base.write(WORK/'processing-order.json',ordering)
    attempted={p['id']:p for p in base.rows(WORK/'label-plan.jsonl')}
    bad=quarantine_ids()
    train_throwaway=defaultdict(set)
    for p in base.rows(PRIVATE/'train-3way.jsonl'):
        train_throwaway[p['new']['exchange_sha256']].add(p['labels']['throwaway'])
    while True:
        kept,_=base.consensus([p for p in attempted.values() if p['id'] not in bad])
        kept=[p for p in kept if not train_throwaway[p['new']['exchange_sha256']]-{p['labels']['throwaway']}]
        positive=Counter(p['language'] for p in kept if p['labels']['supersedes'] is True)
        used=sum(c['status']=='started' for c in base.rows(WORK/'calls.jsonl'))
        if used>=LIMIT:
            break
        known_b={x['id'] for x in base.rows(WORK/'labels-B.jsonl')}
        pending=[p for p in attempted.values() if p['id'] not in bad and p['id'] not in known_b]
        if pending:
            wave=pending[:120]
        else:
            lang='Korean' if positive['Korean']<300 else 'English'
            available=[p for p in pool if p['language']==lang and p['id'] not in attempted]
            if lang=='English' and sum(p['source']=='oasst2' for p in attempted.values() if p['id'] not in bad)<360:
                available.sort(key=lambda p:(p['source']!='oasst2',candidate_order(p)))
            # Preserve every agreed negative; satisfy the quota by candidate
            # ordering rather than deleting already agreed cue rows.
            random_share=sum(mining_origin(p)=='random' for p in kept)/max(1,len(kept))
            if random_share<0.35:
                available.sort(key=lambda p:(mining_origin(p)!='random',candidate_order(p)))
            wave=available[:120]
            if not wave:
                other='English' if lang=='Korean' else 'Korean'
                wave=[p for p in pool if p['language']==other and positive[other]<300 and p['id'] not in attempted][:120]
            if not wave:break
            for p in wave:attempted[p['id']]=p
            base.jsonl(WORK/'label-plan.jsonl',attempted.values())
        base.annotate(wave,'training')
        print(json.dumps({'stage':'annotation_wave','attempted':len(attempted),'positives':dict(positive),'calls_before':used}),flush=True)
    finalize_extra()


def expand_korean():
    """Compatibility command: never reopen pre-quarantine source fragments."""
    return expand_safe_korean()


def mine_korean_full():
    """Unsampled native Korean histories, including implicit corrections.

    Metadata scan first; the source graph and exact-exchange quarantine are the
    same as the initial scan. No labels or model scores are used for mining.
    """
    from bisect import bisect_right
    from itertools import accumulate
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from librarian_round4_data import safe_text
    pa.set_cpu_count(2)
    state=base.read(PRIVATE/'lineage-final.json');graph=base.Components();graph.parent=state['parent']
    roots,sigs,ids=protected(graph)
    for path in [base.OLD/'private/units.jsonl',*sorted((base.OLD/'private').glob('*/units.jsonl'))]:
        for u in base.rows(path):
            if u.get('split')!='train':
                roots.update(graph.find(k) for k in base.unit_keys(u));sigs.add(u['exchange_sha256'])
    before=frozen_hashes()
    inventory={p.name:p for root in (base.PILOT/'raw',base.OLD/'raw/wildchat') for p in root.glob('wildchat-*.parquet')}
    done=base.read(WORK/'korean-full-state.json') if (WORK/'korean-full-state.json').exists() else {'done':[],'counts':{}}
    counts=Counter(done['counts'])
    for fi,path in enumerate(sorted(inventory.values())):
        if path.name in done['done']:continue
        parquet=pq.ParquetFile(path);at=0;hits=[]
        columns=['conversation.list.element.'+k for k in ('hashed_ip','role','language')]+['conversation_hash','hashed_ip','toxic','redacted']
        for batch in parquet.iter_batches(batch_size=4096,columns=columns,use_threads=False):
            conv=batch.column(batch.schema.get_field_index('conversation'));flat=conv.flatten()
            offsets=conv.offsets.to_pylist();offset0=offsets[0]
            langs=pc.struct_field(flat,'language').to_pylist();roles=pc.struct_field(flat,'role').to_pylist();ips=pc.struct_field(flat,'hashed_ip').to_pylist()
            top={k:batch.column(batch.schema.get_field_index(k)).to_pylist() for k in ('conversation_hash','hashed_ip','toxic','redacted')}
            for ri,cid in enumerate(top['conversation_hash']):
                counts['inventory_rows']+=1
                if top['toxic'][ri] or top['redacted'][ri]:continue
                lo,hi=offsets[ri]-offset0,offsets[ri+1]-offset0
                if sum(roles[j]=='user' and langs[j]=='Korean' for j in range(lo,hi))<2:continue
                raw_ips={top['hashed_ip'][ri]}|{ips[j] for j in range(lo,hi) if roles[j]=='user'}
                keys=['wildchat:raw:'+base.h('wildchat:'+ip) for ip in sorted(x for x in raw_ips if x)]
                if not keys or any(k not in graph.parent for k in keys):continue
                if roots.intersection(graph.find(k) for k in keys):continue
                hits.append((at+ri,cid,keys))
            at+=batch.num_rows
        ends=list(accumulate(parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)))
        bygroup=defaultdict(list)
        for row,cid,keys in hits:bygroup[bisect_right(ends,row)].append((row,cid,keys))
        pairs=[]
        for group,seq in bygroup.items():
            table=parquet.read_row_group(group,columns=['conversation'],use_threads=False)
            start=ends[group-1] if group else 0
            for row,cid,keys in seq:
                turns=table.slice(row-start,1).to_pylist()[0]['conversation']
                if any(t.get('toxic') or t.get('redacted') for t in turns):continue
                units=[]
                for pos in range(len(turns)-1):
                    a,b=turns[pos:pos+2]
                    if a['role']!='user' or b['role']!='assistant' or a.get('language')!='Korean':continue
                    user,assistant=a['content'],b['content']
                    if not user.strip() or not assistant.strip() or len(user)+len(assistant)>12000 or not safe_text(user+'\n'+assistant):continue
                    sig=base.h(user+'\0'+assistant)
                    if sig in sigs:continue
                    raw=keys[0].rsplit(':',1)[-1]
                    units.append({'id':'wildchat-'+base.h(str(cid)+':'+str(pos)),'source':'wildchat','user':user,'assistant':assistant,
                        'history':'wildchat-'+base.h(cid),'refs':[[0,pos],[0,pos+1]],'exchange_sha256':sig,'group_sha256':raw,
                        'domain':'wildchat-real-conversation','language':'Korean','header':{},
                        'wildchat_evidence':{'conversation_id':cid,'original_turn_index':pos,'original_group_sha256':raw,'official_user_language':'Korean'}})
                for i,new in enumerate(units):
                    if i==0:continue
                    priority=0 if STRONG.search(new['user']) else 1 if CHANGE.search(new['user']) else 2
                    options=units[max(0,i-8):i]
                    if priority==2:
                        words=set(re.findall(r'[\w]+',new['user'].lower()))
                        ranked=sorted(options,key=lambda u:len(words&set(re.findall(r'[\w]+',u['user'].lower()))),reverse=True)
                        options=list({u['id']:u for u in [units[i-1],*ranked[:2]]}.values())
                    for old in options:
                        p=base.make_pair(old,new,'targeted_unsampled_korean_change_cue' if priority<2 else 'targeted_unsampled_korean_followup_restatement_subtopic')
                        if not p:continue
                        p['keys']=sorted(set(p['keys']+keys));p['candidate_priority']=priority
                        p['language']='Korean'
                        p['language_detail']='Korean (official user-turn metadata)'
                        if allowed(p,graph,roots,sigs,ids):pairs.append(p)
        base.jsonl(WORK/('korean-full-pairs-'+path.stem+'.jsonl'),pairs)
        counts['candidate_pairs']+=len(pairs);counts['eligible_conversations']+=len(hits)
        done['done'].append(path.name);done['counts']=dict(counts);base.write(WORK/'korean-full-state.json',done)
        print(json.dumps({'stage':'korean_full','shard':fi+1,'of':len(inventory),'pairs':len(pairs),'counts':dict(counts)}),flush=True)
    del graph,state;gc.collect()
    pool=list(base.rows(WORK/'candidate-pool.jsonl'));known={pair_fingerprint(p) for p in pool};added=0
    for path in sorted(WORK.glob('korean-full-pairs-*.jsonl')):
        for p in base.rows(path):
            key=pair_fingerprint(p)
            if key not in known:known.add(key);pool.append(p);added+=1
    pool.sort(key=lambda p:(p['language']!='Korean',p['candidate_priority'],base.h(SEED+p['id'])))
    base.jsonl(WORK/'candidate-pool.jsonl',pool)
    audit=base.read(WORK/'lineage-audit.json');audit['unsampled_korean_scan']=dict(counts)
    audit['unsampled_korean_pairs_added']=audit.get('unsampled_korean_pairs_added',0)+added
    audit['candidate_count']=len(pool);audit['counts']=dict(Counter(p['source']+'/'+p['language']+'/'+str(p['candidate_priority']) for p in pool))
    base.write(WORK/'lineage-audit.json',audit)
    assert frozen_hashes()==before
    print(json.dumps({'stage':'korean_full_done','added':added,'counts':audit['counts']}),flush=True)


def expand_safe_korean():
    """Expand only the already audited pool, including cue-free hard negatives.

    All earlier units up to eight are eligible; cue expressions only determine
    subsequent candidate order, never admission or a meaning label.
    """
    require_audited_pool()
    before=frozen_hashes()
    pool=list(base.rows(WORK/'candidate-pool.jsonl'))
    seen={pair_fingerprint(p) for p in pool}
    seen.update(pair_fingerprint(p) for p in base.rows(PRIVATE/'train-3way.jsonl'))
    histories=defaultdict(dict);parents={}
    for p in pool:
        if p['source']!='wildchat' or p['language']!='Korean':continue
        for side in ('existing','new'):
            u=p[side]
            key=(u['history'],u['wildchat_evidence']['conversation_id'])
            histories[key][u['id']]=u
            parents[u['id']]=p
    added=0
    for units in histories.values():
        seq=sorted(units.values(),key=lambda u:u['refs'][0])
        for position,new in enumerate(seq):
            parent=parents[new['id']]
            for old in seq[max(0,position-8):position]:
                if old['refs'][0]>=new['refs'][0]:continue
                p=base.make_pair(old,new,'targeted_audited_pool_earlier_exchange')
                if p is None or pair_fingerprint(p) in seen:continue
                p['keys']=sorted(set(p['keys']+parent['keys']))
                p['component_ids']=parent['component_ids']
                p['candidate_priority']=0 if STRONG.search(new['user']) else 1 if CHANGE.search(new['user']) else 2
                p['language']='Korean';p['language_detail']=parent['language_detail']
                seen.add(pair_fingerprint(p));pool.append(p);added+=1
    base.jsonl(WORK/'candidate-pool.jsonl',pool)
    audit=base.read(WORK/'lineage-audit.json')
    audit['audited_pool_earlier_korean_pairs_added']=audit.get('audited_pool_earlier_korean_pairs_added',0)+added
    audit['candidate_count']=len(pool)
    audit['counts']=dict(Counter(p['source']+'/'+p['language']+'/'+str(p['candidate_priority']) for p in pool))
    base.write(WORK/'lineage-audit.json',audit)
    assert frozen_hashes()==before
    print(json.dumps({'stage':'expand_safe_korean','added':added,'total':len(pool)}),flush=True)


def finalize_extra():
    configure_calls()
    require_audited_pool()
    plan=list(base.rows(WORK/'label-plan.jsonl'))
    bad=quarantine_ids()
    kept,disagreement=base.consensus([p for p in plan if p['id'] not in bad])
    # Compare new-unit-only throwaway consistency against existing training too.
    values=defaultdict(set)
    for p in kept+list(base.rows(PRIVATE/'train-3way.jsonl')):
        values[p['new']['exchange_sha256']].add(p['labels']['throwaway'])
    conflicts={sig for sig,v in values.items() if len(v)>1}
    kept=[p for p in kept if p['new']['exchange_sha256'] not in conflicts]
    approved={p['id'] for p in base.rows(WORK/'candidate-pool.jsonl')}
    assert {p['id'] for p in kept}<=approved,'EXTRA_PAIR_OUTSIDE_AUDITED_POOL'
    for p in kept:
        p['split']='train';p['label_call_ledger']='targeted-supersedes/calls.jsonl'
        p['mined_by']=mining_origin(p)
        p.pop('candidate_priority',None)
    qualify_unit_ids(kept)
    base.enrich(kept)
    check=base.overlap_check({'extra_train':kept,
        'gold':list(base.rows(PRIVATE/'gold-3way.jsonl')),
        'selection':list(base.rows(PRIVATE/'selection-3way.jsonl'))})
    # Training may share components but duplicate pairs may not be counted twice.
    assert not {p['id'] for p in kept}&{p['id'] for p in base.rows(PRIVATE/'train-3way.jsonl')}
    assert all(p['source'] in ('wildchat','oasst2') and p['labels_by_pass']['A']==p['labels_by_pass']['B'] for p in kept)
    base.jsonl(PRIVATE/'train-3way-extra.jsonl',kept)
    base.write(WORK/'consensus-summary.json',{'attempted':len(plan),'kept':len(kept),'disagreement':disagreement,'split_check':check,
        'cross_training_throwaway_conflict_units':len(conflicts),'raw_text_included':False})
    print(json.dumps({'stage':'extra_done','kept':len(kept),'positive':dict(Counter(p['language'] for p in kept if p['labels']['supersedes'] is True))}),flush=True)


def normalize(s):
    return re.sub(r'\s+',' ',s.casefold()).strip()


def audit_pool():
    pool=list(base.rows(WORK/'candidate-pool.jsonl'))
    check=base.overlap_check({'extra_candidate':pool,'gold':list(base.rows(PRIVATE/'gold-3way.jsonl')),
        'selection':list(base.rows(PRIVATE/'selection-3way.jsonl'))})
    train_pairs={pair_fingerprint(p) for p in base.rows(PRIVATE/'train-3way.jsonl')}
    assert not train_pairs.intersection(pair_fingerprint(p) for p in pool)
    assert len({pair_fingerprint(p) for p in pool})==len(pool)
    exclusion=WORK/'legacy-eval-exclusion.json'
    if exclusion.exists():
        legacy=base.read(exclusion)
        assert not set(legacy['quarantined_pair_ids']).intersection(p['id'] for p in pool)
        blocked=set(legacy['blocked_exchange_sha256'])
        assert all(u['exchange_sha256'] not in blocked for p in pool for u in (p['existing'],p['new']))
        base.overlap_check({'extra_candidate':pool},set(legacy['blocked_components']))
    assert len({p['id'] for p in pool})==len(pool),'PAIR_ID_CONTENT_COLLISION'
    unit_content={}
    for p in pool:
        assert p['language']==p['new']['language']==p['existing']['language'],'OFFICIAL_LANGUAGE_MISMATCH'
        for u in (p['existing'],p['new']):
            previous=unit_content.setdefault(u['id'],u['exchange_sha256'])
            assert previous==u['exchange_sha256'],'UNIT_ID_CONTENT_COLLISION'
    result={'passed':True,'candidate_rows':len(pool),'split_check':check,
        'candidate_sha256':base.digest(WORK/'candidate-pool.jsonl'),'frozen_inputs':frozen_hashes(),
        'raw_text_included':False}
    base.write(WORK/'candidate-split-audit.json',result)
    print(json.dumps(result),flush=True)


def has_span(text, value):
    value=normalize(value)
    if not value:return False
    left=r'(?<![a-z0-9])' if re.match(r'[a-z0-9]',value) else ''
    right=r'(?![a-z0-9])' if re.search(r'[a-z0-9]$',value) else ''
    return re.search(left+re.escape(value)+right,normalize(text)) is not None


def changed_values(p, old_evidence):
    e=p.get('slot_evidence') or old_evidence.get((p['existing']['id'],p['new']['id']),{})
    if e.get('old_values') and e.get('new_values'):
        return [(str(a),str(b)) for a,b in zip(e['old_values'],e['new_values']) if a!=b], 'source_slot'
    if e.get('old_value') is not None and e.get('new_value') is not None:
        return [(str(e['old_value']),str(e['new_value']))], 'source_slot'
    old=p['existing'].get('dst_state') or {};new=p['new'].get('dst_state') or {}
    changes=[]
    for slot in old.keys()&new.keys():
        if old[slot]!=new[slot]:
            changes.extend((str(a),str(b)) for a,b in zip(old[slot],new[slot]) if a!=b)
    if changes:return changes,'source_slot'
    # Negative/legacy rows may have no changing slot. Use minimal lexical
    # substitutions, excluding insertions/deletions; label the proxy explicitly.
    a=re.findall(r'\w+|[^\w\s]',p['existing']['user'])
    b=re.findall(r'\w+|[^\w\s]',p['new']['user'])
    matcher=difflib.SequenceMatcher(None,a,b,autojunk=False)
    for op,i,j,k,l in matcher.get_opcodes():
        if op=='replace' and 0<j-i<=4 and 0<l-k<=4:
            changes.append((' '.join(a[i:j]),' '.join(b[k:l])))
    return changes,'lexical_diff_proxy'


def diagnostic():
    configure_calls()
    train=[p for p in base.rows(PRIVATE/'train-3way.jsonl') if p['source'] in ('multiwoz','wos','taskmaster') and p['labels']['supersedes'] is not None]
    evidence={}
    for path in (base.OLD/'private/save.jsonl',base.OLD/'private/save-candidates.jsonl'):
        for p in base.rows(path):
            if p['source']=='taskmaster' and p.get('evidence'):
                evidence[(p['existing'],p['new'])]=p['evidence']
    cp=base.read(base.OLD/'private/relation-mining-checkpoint.json')
    for p in cp['new_pairs']:
        if p['source']=='taskmaster' and p.get('evidence'):
            evidence[(p['existing'],p['new'])]=p['evidence']
    del cp;gc.collect()
    summary={};sample=[]
    for src in ('multiwoz','wos','taskmaster'):
        seq=[p for p in train if p['source']==src]
        cells=defaultdict(Counter)
        for p in seq:
            changes,method=changed_values(p,evidence)
            key='positive' if p['labels']['supersedes'] else 'negative'
            c=cells[key];c['rows']+=1;c[method+'_rows']+=1
            if not changes:c['no_changed_span']+=1;continue
            c['changed_span_rows']+=1
            old_full=normalize(p['second']);new_full=normalize(p['first'])
            old_prep=normalize(p['round4b_second']);new_prep=normalize(p['round4b_first'])
            has=has_span
            observable=[(a,b) for a,b in changes if has(old_full,a) and has(new_full,b)]
            if not observable:c['changed_values_not_explicit_in_full_pair']+=1;continue
            c['full_pair_observable']+=1
            c['old_value_survives_second']+=any(has(old_prep,a) for a,b in observable)
            c['new_value_survives_first']+=any(has(new_prep,b) for a,b in observable)
            c['both_values_survive']+=any(has(old_prep,a) and has(new_prep,b) for a,b in observable)
        eligible=[p for p in seq if p['label_method']=='two-pass-meaning' and p['labels_by_pass']['A']==p['labels_by_pass']['B']]
        selected=sorted(eligible,key=lambda p:base.h(SEED+'blind-third:'+p['id']))[:30]
        assert len(selected)==30
        sample.extend(selected)
        summary[src]={'train_eligible_rows':len(seq),'span_retention':{k:dict(v)|{
            'both_survival_share_of_observable':v['both_values_survive']/v['full_pair_observable'] if v['full_pair_observable'] else None,
            'both_survival_share_of_changed_rows':v['both_values_survive']/v['changed_span_rows'] if v['changed_span_rows'] else None} for k,v in cells.items()},'blind_third_sample_n':30}
    base.jsonl(WORK/'diagnostic-sample.jsonl',sample)
    known={x['id'] for x in base.rows(WORK/'labels-C.jsonl')}
    pending=[p for p in sample if p['id'] not in known]
    # C uses an independent fresh context. Only source exchange payloads enter;
    # stored labels, rationale, slots and candidate stratum never enter the prompt.
    for at in range(0,len(pending),15):
        base.external_call(pending[at:at+15],'C','diagnostic')
    third={x['id']:x for x in base.rows(WORK/'labels-C.jsonl')}
    for src,cell in summary.items():
        seq=[p for p in sample if p['source']==src]
        c=Counter()
        for p in seq:
            if p['id'] not in third:continue
            x=third[p['id']];c['completed']+=1
            c['supersedes_agree']+=x['supersedes']==p['labels']['supersedes']
            c['all_three_agree']+=all(x[d]==p['labels'][d] for d in base.DECISIONS)
            c['uncertain']+=x['uncertain']
            c['stored_positive']+=p['labels']['supersedes'] is True
            c['stored_positive_disagreed']+=p['labels']['supersedes'] is True and x['supersedes'] is not True
            c['stored_negative_disagreed']+=p['labels']['supersedes'] is False and x['supersedes'] is not False
        cell['blind_third']=dict(c)|{'supersedes_agreement':c['supersedes_agree']/c['completed'] if c['completed'] else None}
    base.write(OUT/'supersedes-diagnostic.json',{'raw_text_included':False,'frozen_inputs':frozen_hashes(),'sample_seed':SEED,
        'sample_design':'30 random hash-selected jointly agreed eligible train rows per source, no gold or selection',
        'span_method':'Canonical source-slot old/new literals when available; otherwise explicitly marked minimal user-text lexical substitutions. The observable denominator requires the identified old/new literals in both full texts. Rows without an identified replacement span and slot literals absent from full text are reported separately. Casefold/whitespace normalization and ASCII alphanumeric boundary checks; no semantic alias expansion.',
        'sources':summary,'third_pass_stored_labels_visible':False,'diagnostic_sample_sha256':base.digest(WORK/'diagnostic-sample.jsonl')})
    print(json.dumps({'stage':'diagnostic_done','sources':summary}),flush=True)


def report():
    require_audited_pool()
    extra=list(base.rows(PRIVATE/'train-3way-extra.jsonl'))
    assert {p['id'] for p in extra}<={p['id'] for p in base.rows(WORK/'candidate-pool.jsonl')},'EXTRA_PAIR_OUTSIDE_AUDITED_POOL'
    plan=list(base.rows(WORK/'label-plan.jsonl'))
    bad=quarantine_ids()
    audit=base.read(WORK/'lineage-audit.json')
    mining=base.read(WORK/'mining-state.json')
    pool_audit=base.read(WORK/'candidate-split-audit.json')
    assert pool_audit['candidate_sha256']==base.digest(WORK/'candidate-pool.jsonl')
    assert audit['frozen_hashes']==frozen_hashes(),'FROZEN_FILES_MODIFIED'
    diagnostic_data=base.read(OUT/'supersedes-diagnostic.json')
    assert diagnostic_data['frozen_inputs']==frozen_hashes()
    ledger=list(base.rows(WORK/'calls.jsonl'))
    started=[c for c in ledger if c['status']=='started']
    assert len(started)<=LIMIT
    outcomes={c['call']:c for c in ledger if c['status']!='started'}
    submitted_ids={identity for call in started if call['phase']=='training' for identity in call['item_ids']}
    submitted_rows=sum(p['id'] in submitted_ids for p in plan)
    assert all(not c.get('tool_events') for c in outcomes.values())
    summary=base.read(WORK/'consensus-summary.json')
    a={x['id']:x for x in base.rows(WORK/'labels-A.jsonl')}
    b={x['id']:x for x in base.rows(WORK/'labels-B.jsonl')}
    completion=Counter()
    for p in plan:
        identity=p['id']
        key='both_passes' if identity in a and identity in b else 'one_pass' if identity in a or identity in b else 'no_pass'
        completion[p['language']+'/'+key]+=1
    c=Counter('/'.join((p['source'],p['language'],d,str(v).lower())) for p in extra for d,v in p['labels'].items())
    mining_counts=Counter(p['mined_by'] for p in extra)
    assert set(mining_counts)<= {'cue','random'}
    assert all(p['mined_by']==mining_origin(p) for p in extra)
    random_share=mining_counts['random']/max(1,len(extra))
    assert random_share>=0.3,'RANDOM_MINED_SHARE_BELOW_30_PERCENT'
    cue_by_label={}
    for scope in ('all',)+tuple(sorted({p['source']+'/'+p['language'] for p in extra})):
        for decision in ('related','throwaway','supersedes'):
            for value in (True,False,None):
                selected=[p for p in extra if p['labels'][decision] is value and (
                    scope=='all' or p['source']+'/'+p['language']==scope)]
                if not selected:continue
                cue=sum(p['mined_by']=='cue' for p in selected)
                cue_by_label[scope+'/'+decision+'/'+str(value).lower()]={
                    'rows':len(selected),'cue':cue,'random':len(selected)-cue,'cue_share':cue/len(selected)}
    positives=Counter(p['language'] for p in extra if p['labels']['supersedes'] is True)
    short={lang:max(0,300-positives[lang]) for lang in ('Korean','English')}
    candidate_counts=Counter(p['language'] for p in base.rows(WORK/'candidate-pool.jsonl'))
    attempted_counts=Counter(p['language'] for p in plan if p['id'] not in bad and p['id'] in submitted_ids)
    quarantined_attempted=Counter(p['language'] for p in plan if p['id'] in bad)
    unit_cache={}
    from librarian_units_data import tokenizer
    from librarian_round4b_data import prepare
    tok=tokenizer()
    for p in extra:
        assert p['id'] not in bad
        assert p['language']==p['new']['language']==p['existing']['language']
        assert p['source'] in ('wildchat','oasst2') and p['split']=='train'
        assert p['labels']==p['labels_by_pass']['A']==p['labels_by_pass']['B']
        assert p['label_method']=='two-pass-meaning'
        assert type(p['labels']['supersedes']) is bool if p['labels']['related'] else p['labels']['supersedes'] is None
        for side,field in (('new','first'),('existing','second')):
            assert p[field]=='User: '+p[side]['user']+'\nAssistant: '+p[side]['assistant']
            if p[side]['id'] not in unit_cache:
                prepared=prepare(p[side],tok,62)
                unit_cache[p[side]['id']]=(len(tok.pieces(p[field])),prepared,len(tok.pieces(prepared)))
            n,prepared,pn=unit_cache[p[side]['id']]
            assert p['token_counts'][field]==n
            assert p['round4b_'+field]==prepared
            assert p['token_counts']['round4b_prepared_'+field]==pn
        assert p['token_counts']['round4b_prepared_pair_with_special_tokens']<=128
    files={'extra':PRIVATE/'train-3way-extra.jsonl','candidate_pool':WORK/'candidate-pool.jsonl',
        'label_plan':WORK/'label-plan.jsonl','labels_A':WORK/'labels-A.jsonl','labels_B':WORK/'labels-B.jsonl',
        'labels_C':WORK/'labels-C.jsonl','call_ledger':WORK/'calls.jsonl','diagnostic':OUT/'supersedes-diagnostic.json',
        'script':Path(__file__),'split_regression':base.HERE/'tests/test_librarian_round5_split.py',
        'targeted_regression':base.HERE/'tests/test_librarian_round5_targeted.py',
        'parent_data_manifest':OUT/'data-manifest.json','lineage_audit':WORK/'lineage-audit.json'}
    usage=Counter()
    for outcome in outcomes.values():usage.update(outcome.get('usage',{}))
    call_usage={'started':len(started),'limit':LIMIT,'by_phase':dict(Counter(c['phase'] for c in started)),
        'outcomes':dict(Counter(c['status'] for c in outcomes.values())),
        'without_terminal_ledger_record':len(started)-len(outcomes),'tokens':dict(usage)}
    interpretations={}
    for src,cell in diagnostic_data['sources'].items():
        span=cell['span_retention'].get('positive',{})
        retention=span.get('both_survival_share_of_observable')
        agreement=cell['blind_third'].get('supersedes_agreement')
        # Descriptive flags, not a causal proof from this small train-only audit.
        cut=retention is not None and retention<0.9
        noise=agreement is not None and agreement<0.9
        interpretations[src]='input cut + label noise' if cut and noise else 'input cut' if cut else 'label noise' if noise else 'neither'
    manifest={'name':'Round 5 targeted data (supersedes)','raw_text_included':False,'model_training_performed':False,
        'extra_rows':len(extra),'selected_plan_rows':len(plan),'attempted_rows':submitted_rows,
        'decision_counts':dict(c),'target_positive_counts':dict(positives),
        'positive_shortfall':short,'disagreement':summary['disagreement'],'call_usage':call_usage,
        'pass_completion':dict(completion),'legacy_eval_quarantined_attempted_rows':dict(quarantined_attempted),
        'legacy_nontrain_quarantine_counts':audit.get('legacy_nontrain_quarantine_counts',{}),
        'stop_reason':'call_limit' if len(started)>=LIMIT else 'remaining_target_strata_exhausted',
        'unattempted_candidate_rows':{lang:candidate_counts[lang]-attempted_counts[lang] for lang in ('Korean','English')},
        'split_check':summary['split_check'],'candidate_split_check':pool_audit,
        'frozen_inputs_unchanged':frozen_hashes(),
        'hashes':{name:{'path':str(path.relative_to(base.HERE.parent)).replace('\\','/'),'sha256':base.digest(path)} for name,path in files.items()},
        'candidate_inventory':audit['counts'],'source_inventory_scan_counts':mining['counts'],
        'source_inventory_shards':audit['inventory_files'],'earlier_korean_real_pairs_added':audit.get('earlier_korean_real_pairs_added',0),
        'unsampled_korean_scan':audit.get('unsampled_korean_scan'),
        'unsampled_korean_pairs_added':audit.get('unsampled_korean_pairs_added',0),
        'audited_pool_earlier_korean_pairs_added':audit.get('audited_pool_earlier_korean_pairs_added',0),
        'diagnostic_interpretation':interpretations,
        'interpretation_rule':'Descriptive screen: positive full-observable change survival below 90% => input cut; blind third supersedes agreement below 90% => label noise signal; not causal evidence.',
        'annotation_rules_sha256':base.h(base.RULES),'annotation_revision':base.ANNOTATION_REVISION,
        'priority':'BelowNormal','local_threads':2,'remote_calls_sequential':True,'aihub_external_calls':0,
        'oasst2_unit_identity':'whole-exchange content-qualified; pair/call IDs and annotation payloads unchanged',
        'processing_order':base.read(WORK/'processing-order.json') if (WORK/'processing-order.json').exists() else None,
        'candidate_mining':{'field':'mined_by','values':['cue','random'],'counts':dict(mining_counts),
            'random_share':random_share,'random_minimum_share':0.3,'by_label':cue_by_label,
            'cues':{'change_regex':CHANGE.pattern,'strong_regex':STRONG.pattern,'extended_korean_regex':EXTENDED_KO.pattern,'shared_korean_attribute_regex':ATTRIBUTE_KO.pattern,
                    'flags':'change and strong: IGNORECASE; extended and attribute: literal case-sensitive Korean'},
            'classification':'Conservative retrospective classification: cue if the new user text matches any listed language-applicable expression, including expressions introduced after that row was processed; otherwise random.',
            'random_sampling_scope':'Deterministic hash order among eligible same-conversation candidates without listed cues; relatedness and length ordering still apply, not uniform population sampling.',
            'cues_used_for':'Candidate ordering only; original real text and frozen meaning rules unchanged; metadata excluded from annotation and model inputs.'},
        'cross_training_throwaway_conflict_units':summary['cross_training_throwaway_conflict_units']}
    manifest['positive_unique_new_exchanges']=dict(Counter('/'.join((p['source'],p['language']))
        for p in {(p['source'],p['language'],p['new']['exchange_sha256']):p for p in extra if p['labels']['supersedes'] is True}.values()))
    manifest['positive_unique_conversations']=dict(Counter('/'.join((p['source'],p['language']))
        for p in {(p['source'],p['language'],p['new']['history']):p for p in extra if p['labels']['supersedes'] is True}.values()))
    base.write(OUT/'extra-manifest.json',manifest)
    lines=['## Round 5 targeted data (supersedes)','',
        '파일은 ignored `private/train-3way-extra.jsonl`이다. 공개 실제 WildChat/OASST2 원문만 사용했으며 생성·번역·복제 보충과 모델 학습은 하지 않았다. 기존 train/selection/gold 파일의 SHA-256은 작업 전후 동일하다. Claude 소유 fit·pilot 파일과 round3는 수정하지 않았다.',
        '', 'gold와 동일한 `supersedes` 정의·두 독립 의미 pass를 사용했다. A/B는 서로의 결과·기존 라벨·채굴 우선순위·mined_by 메타데이터를 보지 않으며, 원문에 있는 표현은 그대로 전달했다. 세 판단이 모두 일치하고 불확실 표시가 없는 행만 채택했다. 후속 질문·변경 없는 재진술·동일 대화의 새 주제를 음성 후보에 포함했고, 합의 음성도 모두 보존했다. 새 교환의 throwaway가 기존 학습 자료와 충돌하는 단위는 격리했다.',
        '', '동결된 전체 WildChat inventory 연결 그래프를 사용해 gold 양쪽 절반·selection의 대화/raw-IP/트리 연결 성분과 정확 교환 중복을 제외했다. 과거 dev/selection도 제외하고, 기존 train과 동일한 교환 쌍을 다른 ID로 중복 집계하지 않았다. WildChat 언어는 원본 사용자 턴 메타데이터를 확인하며 두 교환의 언어가 같을 때만 쌍을 만들었다. OASST2는 실제 조상 경로만 사용하고 형제 답변을 연결하지 않았다.',
        '',f'주석 계획 {len(plan):,}쌍 / 실제 호출 포함 {submitted_rows:,}쌍 / 최종 채택 {len(extra):,}쌍. 원문·프롬프트·응답·호출 로그는 모두 ignored private에 있으며 git에는 집계·해시·코드만 넣었다. `first/second`, `round4b_first/second`, `token_counts`는 기존 train 스키마와 같다. 추가 행의 `label_call_ledger`가 가리키는 `private/targeted-supersedes/calls.jsonl`에서 `label_calls` 번호를 해석한다.',
        '', '| 출처 | 언어 | 행 | related yes/no | throwaway yes/no | supersedes yes/no/null |',
        '|---|---|---:|---:|---:|---:|']
    for src,lang in sorted({(p['source'],p['language']) for p in extra}):
        n=sum(p['source']==src and p['language']==lang for p in extra)
        def count(d,v):return c['/'.join((src,lang,d,v))]
        lines.append(f'| {src} | {lang} | {n} | {count("related","true")}/{count("related","false")} | {count("throwaway","true")}/{count("throwaway","false")} | {count("supersedes","true")}/{count("supersedes","false")}/{count("supersedes","none")} |')
    lines+=['',f'과거 라운드의 모든 non-train 그룹(별도 held-out 포함)과 교환 해시도 추가 격리했다. 최종 후보에서 제거한 수는 {json.dumps(audit.get("legacy_nontrain_quarantine_counts",{}),ensure_ascii=False)}이며, 초기 호출에 이미 포함됐던 격리 행 {json.dumps(dict(quarantined_attempted),ensure_ascii=False)}은 최종 train에서 제외하고 호출 예산에는 포함했다. OASST2는 같은 사용자 노드에 서로 다른 답변이 붙는 경우 교환 전체 해시로 unit ID를 분리해 토크나이저 캐시 충돌을 막았다. 실제 판정 텍스트와 pair/call ID는 바뀌지 않았다.',
        '',f'양성 목표: Korean WildChat {positives["Korean"]}/300 (부족 {short["Korean"]}), English WildChat+OASST2 {positives["English"]}/300 (부족 {short["English"]}). 종료 사유: `{manifest["stop_reason"]}`. 목표 미달 시에도 정의를 완화하거나 불일치 행을 채택하지 않았다.',
        '',f'고정 공개 inventory {audit["inventory_files"]}개 shard / WildChat {mining["counts"]["wildchat_inventory_rows"]:,}행을 스캔했다. 실제 한국어 교환의 더 이른 상대 교환을 추가한 쌍은 {audit.get("earlier_korean_real_pairs_added",0):,}개이며, 추가 한국어 전수 채굴은 일반 후속 교환도 샘플링 없이 확인해 {audit.get("unsampled_korean_pairs_added",0):,}쌍을 더 확보했다. 모든 확장은 원본의 앞선 교환을 사용하며, OASST2 형제 분기를 합친 쌍은 0개다. 양성 고유 새 교환 수: {json.dumps(manifest["positive_unique_new_exchanges"],ensure_ascii=False)}, 양성 고유 대화 수: {json.dumps(manifest["positive_unique_conversations"],ensure_ascii=False)}. 쌍 수는 서로 독립인 대화 수가 아니다.',
        '',f'분할 검사와 과거 non-train 격리를 통과한 한국어 풀에서도 실제 동일 대화의 최대 8개 앞선 교환으로 {audit.get("audited_pool_earlier_korean_pairs_added",0):,}쌍을 추가 확장했다. 단서 유무는 후보 포함 조건이 아니며, 확장 후 전체 풀의 분할·정확 교환·언어 검사를 다시 수행했다.',
        '',f'Codex 시작 호출 **{len(started)}/{LIMIT}**회(실패·중단 포함), 용도별 {json.dumps(call_usage["by_phase"],ensure_ascii=False)}, 종료 상태 {json.dumps(call_usage["outcomes"],ensure_ascii=False)}. `gpt-6.1-sol`, 기존 ephemeral/설정 격리/도구 차단/로그 패턴을 재사용했다. 로컬 작업과 자식 호출은 BelowNormal, 로컬 스레드 상한 2, 외부 호출은 순차 실행했다. 한국어 양성 300쌍 달성 뒤 남은 호출은 영어 WildChat/OASST2에 배정했다. 확장 풀 재개 후에는 같은 채굴 우선순위 안에서 추가 한국어 상태·선호 변경/정정/부정/출력 문체 표현을 먼저 확인하고, 전체 교환 길이 4,000자 이하, 9,000자 이하, 나머지 순으로 처리해 예산 내 검증 수를 늘렸다. 이 단서는 후보 순서에만 쓰이며 의미 판정에는 전체 원문을 보냈다. 행별 라벨이나 모델 점수는 정렬 키에 넣지 않았다.',
        '',f'각 추가 행에 `mined_by=cue|random`을 기록했다. 목록에 있는 표현이 새 사용자 발화에 하나라도 있으면 cue로 보수적으로 소급 분류했다. cue {mining_counts["cue"]:,}행, random {mining_counts["random"]:,}행으로 random 비율은 **{random_share:.1%}**이며 최소 30%를 지켰다. random은 해당 표현 없이 적격 동일 대화 후보 안에서 고정 hash 순서로 채굴한 행을 뜻하며, 관련성·길이 우선순위는 적용된다. 자연 발생 빈도의 균일 표본을 뜻하지 않는다. 이 필드는 교사 프롬프트·62토큰 입력에 포함하지 않았다. 전체 단서 정규식과 출처×언어×라벨별 cue 비율은 `extra-manifest.json`의 `candidate_mining`에 있다.',
        '', '추가로 양쪽 한국어 사용자 발화가 이름·나이·직업·선호·인원·예산·일정 등 같은 목록 속성을 명시하면 후보 순서를 앞당겼다. 이것은 두 값의 변화나 supersedes 정답을 뜻하지 않으며, 두 pass가 원문 의미를 독립 판정했다.',
        '', '영어 단계에서는 OASST2가 단서 우선순위 뒤로 밀리지 않도록 OASST2 계획 행이 360쌍 이상이 될 때까지 해당 출처 후보를 먼저 배정한 뒤 두 영어 출처의 기존 순서로 돌아갔다. 출처 순서는 정답·모델 점수와 무관하며, OASST2도 같은 두 pass 합의 기준을 적용했다.',
        '', '영어는 출처 배분 안에서 전체 교환의 4,000/9,000자 길이 구간을 단서 우선순위보다 먼저 적용하도록 재개했다. 긴 원문을 자르거나 합의 행을 삭제하지 않고 호출당 검증 가능한 실제 쌍 수를 늘리는 후보 순서 조정이다. 도입 시점은 manifest의 `processing_order`에 기록했다.',
        '', '| 판단 | 라벨 | 행 | cue 행 | cue 비율 |', '|---|---|---:|---:|---:|']
    for key,cell in sorted(cue_by_label.items()):
        if key.startswith('all/'):
            _,decision,value=key.split('/')
            lines.append(f'| {decision} | {value} | {cell["rows"]} | {cell["cue"]} | {cell["cue_share"]:.1%} |')
    lines+=[
        '',f'Pass 완료 상태: {json.dumps(dict(completion),ensure_ascii=False)}.',
        '', '| 언어/출처/판단 | 두 pass 공동 판정 n | 불일치 | 불일치율 |','|---|---:|---:|---:|']
    for key,v in sorted(summary['disagreement'].items()):
        rate=v.get('disagreement_rate')
        lines.append(f'| {key} | {v.get("n",0)} | {v.get("disagree",0)} | {rate:.2%} |' if rate is not None else f'| {key} | 0 | 0 | N/A |')
    lines+=['','supersedes의 불일치 분모는 두 pass 모두 related=true인 행이다. unrelated는 supersedes=null이며 음성 수에 넣지 않는다. 전체 불일치/불확실/단위 충돌 및 미완료 행은 학습 파일에서 빠진다.',
        '', '### 62토큰 입력 및 기존 train 라벨 진단', '',
        '원본 슬롯 old/new 값이 있는 행은 해당 값의 실제 텍스트 생존을 검사했다. 슬롯이 없는 기존/음성 행은 사용자 발화의 최소 lexical 교체 구간을 별도 proxy로 표시했다. 슬롯의 정규화 값이 원문에 문자 그대로 없는 행과 이 절차로 변경 구간을 찾지 못한 행은 별도 보고하며, 잘림에 의한 소실로 오인하지 않았다. 아래 생존율 분모는 **양성 중 원문 양쪽에 값이 명시된 행**이고, 전체 양성·음성별 세부 분모/비관측/첫째·둘째 개별 생존 수는 `supersedes-diagnostic.json`에 있다.',
        '', '| 출처 | 원문 양쪽 관측 양성 | second 기존 값 생존 | first 새 값 생존 | 두 값 생존 | 제3 blind pass supersedes 일치 | 판정 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for src,cell in diagnostic_data['sources'].items():
        v=cell['span_retention'].get('positive',{});n=v.get('full_pair_observable',0);third=cell['blind_third']
        rate=v.get('both_survival_share_of_observable')
        both=f'{v.get("both_values_survive",0)}/{n} ({rate:.1%})' if rate is not None else 'N/A'
        lines.append(f'| {src} | {n} | {v.get("old_value_survives_second",0)}/{n} | {v.get("new_value_survives_first",0)}/{n} | {both} | {third.get("supersedes_agree",0)}/{third.get("completed",0)} | {interpretations[src]} |')
    lines+=['', '제3 pass는 출처별 합의 train 30행을 고정 hash seed로 추출해 새 컨텍스트에서 판정했다. 기존 정답·근거·슬롯 상태·gold/selection은 보여주지 않았다. 판정은 관측 양성 생존율 90% 미만이면 input cut, 제3 판정 일치율 90% 미만이면 label noise 신호로 표시한 기술적 구분이다. 두 신호가 없으면 neither이며, 작은 train 표본만으로 낮은 AUC의 인과 원인을 확정하지 않는다. 같은 모델 재판정의 일치는 사람 정답에 대한 정확도를 검증하지 않으며, 값의 생존도 정정·부정 표지나 관계 문맥 전체의 보존을 증명하지 않는다. 원문에 슬롯의 정규화 값이 문자 그대로 없을 때는 표현 차이와 생략을 구분하지 않았다. 제3 pass의 불일치는 새 확정 라벨로 덮어쓰지 않았다.',
        '', '검증: `python -m unittest research/tests/test_librarian_round5_split.py research/tests/test_librarian_round5_targeted.py`, `python research/librarian_round5_targeted.py audit-pool`, `python research/librarian_round5_targeted.py report`. `extra-manifest.json`에 최종 수·부족량·호출 사용량·분할 검사·SHA-256을 기록했다. LongMemEval/LoCoMo/old HELD_OUT/probe는 최종 학습 자료·모델 선택에 사용하지 않았으며 AI Hub 원문 외부 전송은 0건이다.', '']
    readme=OUT/'README.md';text=readme.read_text(encoding='utf8')
    marker='## Round 5 targeted data (supersedes)'
    at=text.find(marker);suffix=''
    if at>=0:
        after=at+len(marker)
        following=re.search(r'^## ',text[after:],re.M)
        if following:suffix=text[after+following.start():]
        text=text[:at]
    text=text.rstrip()+'\n\n'+'\n'.join(lines)+('\n'+suffix if suffix else '')
    readme.write_text(text,encoding='utf8',newline='\n')
    print(json.dumps({'report_written':True,'rows':len(extra),'shortfall':short,'calls':len(started),'diagnosis':interpretations}),flush=True)


def status():
    configure_calls()
    bad=quarantine_ids()
    plan=[p for p in base.rows(WORK/'label-plan.jsonl') if p['id'] not in bad]
    kept,_=base.consensus(plan)
    old=defaultdict(set)
    for p in base.rows(PRIVATE/'train-3way.jsonl'):old[p['new']['exchange_sha256']].add(p['labels']['throwaway'])
    kept=[p for p in kept if not old[p['new']['exchange_sha256']]-{p['labels']['throwaway']}]
    ledger=list(base.rows(WORK/'calls.jsonl'));started=[c for c in ledger if c['status']=='started']
    latest={c['call']:c['status'] for c in ledger if c['status']!='started'}
    print(json.dumps({'calls_started':len(started),'latest_call_age_seconds':round(time.time()-started[-1]['at']) if started else None,
        'outcomes':dict(Counter(latest.values())),'eligible_attempted':len(plan),'agreed_rows':len(kept),
        'positive_counts':dict(Counter(p['language'] for p in kept if p['labels']['supersedes'] is True)),
        'agreed_source_language':dict(Counter(p['source']+'/'+p['language'] for p in kept))}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['mine','expand-korean','mine-korean-full','expand-safe-korean','normalize-pool','prune-legacy-eval','audit-pool','annotate','finalize','diagnostic','report','status'])
    args=parser.parse_args();lower()
    {'mine':mine,'expand-korean':expand_korean,'mine-korean-full':mine_korean_full,'expand-safe-korean':expand_safe_korean,'normalize-pool':normalize_pool,'prune-legacy-eval':prune_legacy_eval,'audit-pool':audit_pool,'annotate':annotate,'finalize':finalize_extra,'diagnostic':diagnostic,'report':report,'status':status}[args.command]()


if __name__=='__main__':main()
