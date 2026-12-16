"""Source preflight and non-content integrity checks for the round4 experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import json

from librarian_round4_data import RAW, OUT, HERE, PII, FORBIDDEN, lower_priority, write, digest


def source_stats(args):
    import pyarrow.parquet as pq
    cols=['message_id','parent_id','role','review_result','review_count','deleted','synthetic','lang']
    records=[r for file in RAW.glob('oasst2-*.parquet') for b in pq.ParquetFile(file).iter_batches(
             batch_size=2048,columns=cols) for r in b.to_pylist()]
    flags=Counter((r['lang'],r['review_result'],r['synthetic'],r['deleted'])
                  for r in records if r['lang'] in ('en','ko'))
    depths={}
    for lang in ('en','ko'):
        nodes={r['message_id']:r for r in records if r['lang']==lang and r['review_result'] is True
               and not r['deleted'] and not r['synthetic']}
        ds=Counter()
        for r in nodes.values():
            path=[r]
            while path[-1]['parent_id'] in nodes:
                path.append(nodes[path[-1]['parent_id']])
            if path[-1]['parent_id'] is None:
                ds[len(path)]+=1
        depths[lang]=dict(ds)
    result={'flag_counts': [{'language':k[0],'review_result':k[1],'synthetic':k[2],
              'deleted':k[3],'n':v} for k,v in flags.items()],
            'approved_complete_path_depths':depths}
    write(OUT/'oasst-preflight.json',result)
    print(json.dumps(result),flush=True)


def integrity(args):
    extraction=json.loads((OUT/'extraction.json').read_text(encoding='utf-8'))
    groups={}
    content={}
    counts=Counter()
    for h in extraction['histories']:
        group=h['group_sha256']
        if group in groups:
            assert groups[group]==h['split'], 'GROUP_SPLIT_LEAK'
        groups[group]=h['split']
        for u in h['unit_ids_and_hashes']:
            if u['sha256'] in content:
                assert content[u['sha256']]==h['split'], 'EXACT_EXCHANGE_SPLIT_LEAK'
            content[u['sha256']]=h['split']
        counts[h['source']+'/'+h['split']+'/'+h['language']]+=1
        path=OUT/'private/histories'/(h['id']+'.json')
        raw=json.loads(path.read_text(encoding='utf-8'))
        assert len(raw['units'])==len(h['unit_ids_and_hashes'])
        for u in raw['units']:
            assert not PII.search(u['user']+'\n'+u['assistant'])
            assert not FORBIDDEN.search(u['user']+'\n'+u['assistant'])
        if h['source']=='oasst2':
            assert h['split']=='selection_dev'
    assert any(h['source']=='oasst2' for h in extraction['histories']), 'OASST_DEV_EMPTY'
    result={'complete':True,'counts':dict(counts),'groups':len(groups),
            'unique_exchange_hashes':len(content),'builder_sha256':digest(HERE/'librarian_units.py'),
            'extraction_sha256':digest(OUT/'extraction.json')}
    write(OUT/'integrity.json',result)
    print(json.dumps(result),flush=True)


def training_preflight(args):
    from librarian_round4_fit import checked_data,training_rows,balanced_epoch,protocol
    from librarian_units_data import tokenizer
    recall,saves=checked_data()
    source_proof=json.loads((OUT/'source-units-verified.json').read_text(encoding='utf-8'))
    assert source_proof['complete'] and source_proof['extraction_sha256']==digest(OUT/'extraction.json')
    assert all(len(g['candidates'])==10 and sum(c['label'] for c in g['candidates'])==1 for g in recall)
    data=training_rows(recall,saves)
    settings=protocol()
    tok=tokenizer()
    epochs=[]
    for epoch in range(2):
        chosen=balanced_epoch(data,settings,epoch)
        assert max(Counter(r['id'] for r in chosen).values())<=3
        assert all(len({r['task'] for r in chosen[i:i+4]})==1 for i in range(0,len(chosen),4))
        assert all(r['source']!='oasst2' for r in chosen)
        lengths=[len(e.ids) for at in range(0,len(chosen),4) for e in tok.encode_batch(
                 [(r['first'],r['second']) for r in chosen[at:at+4]])]
        assert max(lengths)<=128
        epochs.append({'epoch':epoch+1,'n':len(chosen),'max_tokens':max(lengths),
            'counts':dict(Counter(r['task']+'/'+r['source']+'/'+r['language']+'/'+str(r['target']) for r in chosen))})
    result={'complete':True,'manifest_sha256':digest(OUT/'manifest.json'),
            'training_script_sha256':digest(HERE/'librarian_round4_fit.py'),
            'protocol_sha256':digest(OUT/'protocol.json'),'epochs':epochs}
    write(OUT/'sampling-preflight.json',result)
    print(json.dumps(result),flush=True)


def verify_source_units(args):
    """Verify final exchange text against pinned raw source adjacency, not model labels."""
    import pyarrow.parquet as pq
    from librarian_round4_data import htext
    extraction=json.loads((OUT/'extraction.json').read_text(encoding='utf-8'))
    histories=[json.loads((OUT/'private/histories'/(m['id']+'.json')).read_text(encoding='utf-8'))
               for m in extraction['histories']]
    core={}
    expected={}
    found=set()
    for h in histories:
        if h['id'].startswith('crossuser-'):
            continue
        for u in h['units'][:h['core_unit_count']]:
            core[u['id']]=u['exchange_sha256']
            source_row=h['source_rows'][u['refs'][0][0] if h['source']=='wildchat' else 0]
            key=(h['source'],source_row['shard'],source_row['id'])
            expected.setdefault(key,[]).append((u['id'],u['exchange_sha256']))
    for h in histories:
        for u in h['units']:
            assert u['id'] in core and core[u['id']]==u['exchange_sha256'], 'UNOWNED_OR_ALTERED_DISTRACTOR'
    def check_pairs(key,pairs):
        hashes={htext(a+'\0'+b) for a,b in pairs}
        for uid,sha in expected.get(key,[]):
            assert sha in hashes, 'EXCHANGE_NOT_ADJACENT_IN_ORIGINAL_SOURCE'
            found.add(uid)
    for file in RAW.glob('wildchat-*.parquet'):
        keys={k[2] for k in expected if k[:2]==('wildchat',file.name)}
        columns=['conversation_hash','conversation.list.element.content','conversation.list.element.role']
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128,columns=columns):
            ids=batch.column(batch.schema.get_field_index('conversation_hash')).to_pylist()
            indexes=[i for i,v in enumerate(ids) if v in keys]
            if not indexes:
                continue
            for r in batch.take(indexes).to_pylist():
                ts=r['conversation']
                pairs=[(a['content'],b['content']) for a,b in zip(ts,ts[1:])
                       if a['role']=='user' and b['role']=='assistant']
                check_pairs(('wildchat',file.name,r['conversation_hash']),pairs)
    for file in RAW.glob('chronicles-*.parquet'):
        keys={k[2] for k in expected if k[:2]==('chronicles',file.name)}
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128):
            ids=batch.column(batch.schema.get_field_index('dataID')).to_pylist()
            indexes=[i for i,v in enumerate(ids) if v in keys]
            if not indexes:
                continue
            for r in batch.take(indexes).to_pylist():
                pairs=[]
                for name in ('first','second','third','fourth','fifth'):
                    ts,sp=r[name+'_session_dialogue'],r[name+'_session_speakers']
                    pairs += [(ts[i],ts[i+1]) for i in range(len(ts)-1)
                              if sp[i].endswith(' A') and sp[i+1].endswith(' B')]
                check_pairs(('chronicles',file.name,r['dataID']),pairs)
    oasst_nodes={}
    for file in RAW.glob('oasst2-*.parquet'):
        needed={p['id'] for h in histories if h['source']=='oasst2' for p in h['source_rows']}
        for batch in pq.ParquetFile(file).iter_batches(batch_size=1024,
                columns=['message_id','parent_id','text','role']):
            ids=batch.column(batch.schema.get_field_index('message_id')).to_pylist()
            indexes=[i for i,v in enumerate(ids) if v in needed]
            if indexes:
                oasst_nodes.update({r['message_id']:r for r in batch.take(indexes).to_pylist()})
    for h in histories:
        if h['source']!='oasst2':
            continue
        path=[oasst_nodes[r['id']] for r in h['source_rows']]
        assert all(b['parent_id']==a['message_id'] for a,b in zip(path,path[1:])), 'OASST_SIBLING_SPLICE'
        pairs=[(a['text'],b['text']) for a,b in zip(path,path[1:])
               if a['role']=='prompter' and b['role']=='assistant']
        check_pairs(('oasst2',h['source_rows'][0]['shard'],h['source_rows'][0]['id']),pairs)
    import re
    for file in RAW.glob('empathetic_ko-*.parquet'):
        keys={k[2] for k in expected if k[:2]==('empathetic_ko',file.name)}
        for batch in pq.ParquetFile(file).iter_batches(batch_size=512,columns=['instruction','output']):
            for r in batch.to_pylist():
                key=htext(r['instruction'])
                if key not in keys:
                    continue
                parts=re.split(r'(질문:|답변:)',r['instruction'])
                turns=[(parts[i],parts[i+1].strip()) for i in range(1,len(parts)-1,2)]
                turns.append(('답변:',r['output']))
                pairs=[(a[1],b[1]) for a,b in zip(turns,turns[1:]) if a[0]=='질문:' and b[0]=='답변:']
                check_pairs(('empathetic_ko',file.name,key),pairs)
    assert set(core)==found, 'RAW_SOURCE_VERIFICATION_INCOMPLETE'
    result={'complete':True,'verified_original_units':len(found),
            'extraction_sha256':digest(OUT/'extraction.json'),'source_manifest_sha256':digest(OUT/'sources.json'),
            'verification':'exact user-plus-immediate-reply hash membership in pinned source rows; OASST parent chain verified'}
    write(OUT/'source-units-verified.json',result)
    print(json.dumps(result),flush=True)


def language_stats(args):
    from librarian_round4_data import language, TECH
    import re
    extraction=json.loads((OUT/'extraction.json').read_text(encoding='utf-8'))
    counts=Counter()
    evidence=[]
    for meta in extraction['histories']:
        h=json.loads((OUT/'private/histories'/(meta['id']+'.json')).read_text(encoding='utf-8'))
        core=h['units'][:h['core_unit_count']]
        user='\n'.join(u['user'] for u in core)
        reply='\n'.join(u['assistant'] for u in core)
        userlang=language(user)
        hangul_n=len(re.findall('[가-힣]',user))
        latin_n=len(re.findall('[A-Za-z]',user))
        if 0 < hangul_n < 10 and hangul_n > latin_n:
            userlang='Korean with English technical terms' if TECH.search(user) else 'Korean'
        counts[(h['source'],h['language'],userlang)]+=1
        evidence.append({'id':h['id'],'source':h['source'],'exchange_language':h['language'],
            'user_language':userlang,'user_hangul_n':hangul_n,
            'user_latin_n':latin_n,
            'assistant_hangul_n':len(re.findall('[가-힣]',reply))})
    result={'complete':True,'extraction_sha256':digest(OUT/'extraction.json'),
            'counts':[{'source':k[0],'exchange_language':k[1],'user_language':k[2],'n':v} for k,v in counts.items()],
            'histories':evidence}
    write(OUT/'language-evidence.json',result)
    print(json.dumps({'counts':result['counts'],'korean_exchange_without_user_hangul':[
        e for e in evidence if e['source']=='wildchat' and e['exchange_language']!='English'
        and e['user_hangul_n']==0]}),flush=True)


def final_integrity(args):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    train=read(OUT/'train.json')
    exported=read(OUT/'export.json')
    manifest=read(OUT/'manifest.json')
    assert train['complete'] and exported['complete'] and manifest['complete']
    assert train['manifest_sha256']==digest(OUT/'manifest.json')
    assert train['training_script_sha256']==digest(HERE/'librarian_round4_fit.py')
    assert all(check['epoch']<=2 for c in train['candidates'].values() for check in c['checks'])
    assert all(c['config']['frozen_encoder_layers']>=9 for c in train['candidates'].values())
    frozen=read(OUT/'prior-splits-frozen.json')
    from pathlib import Path
    assert all(digest(Path(path))==sha for path,sha in frozen['files'].items())
    prior_manifest=read(HERE/'runs/librarian-units-round3-20261109/manifest.json')
    assert prior_manifest['preparation_identity']['tokenizer_code_sha256']==digest(HERE/'librarian_compact_tokenizer.py')
    evaluations={name:read(OUT/f'evaluation-{name}.json') for name in ('round2','round3','round4')}
    assert all(e['complete'] for e in evaluations.values())
    for split in ('train','dev','test','unseen','old_heldout','probe'):
        for job in ('recall','save'):
            counts=[e['splits'][split][job].get('all',{}).get('n',0) for e in evaluations.values()]
            assert len(set(counts))==1, 'PRIOR_EVALUATION_DENOMINATOR_CHANGED'
    from librarian_round4_data import ROOT
    model=ROOT/exported['model_path']
    sp=ROOT/exported['sentencepiece_path']
    assert digest(model)==exported['model_sha256'] and digest(sp)==manifest['sentencepiece_sha256']
    assert len(exported['output_schema'])==5 and exported['max_tokens_including_specials']==128
    marker=ROOT/'.turnbook-handoff/training-running'
    assert not marker.exists() or read(marker).get('owner')!='librarian-round4-20261110'
    ledger=[json.loads(line) for line in (OUT/'calls.jsonl').read_text(encoding='utf-8').splitlines()]
    started={c['call'] for c in ledger if c['status']=='started'}
    finished={c['call'] for c in ledger if c['status'] in ('ok','failed','timeout')}
    assert len(started)<=500 and started==finished
    for source in manifest['sources']:
        ids={source[k] for k in ('generation_call','original_audit_call','prepared_audit_call')}
        assert len(ids)==3 and ids<=finished
    resources=[json.loads(line) for line in (OUT/'training-resource.jsonl').read_text(encoding='utf-8').splitlines()]
    assert all(r['torch_threads']==2 for r in resources)
    speed=read(OUT/'speed-round4.json')
    assert speed['model_sha256']==exported['model_sha256']
    assert (OUT/'README.md').is_file() and (OUT/'report.json').is_file()
    result={'complete':True,'prior_splits_and_metrics_unchanged':True,
        'same_prior_denominators_for_three_models':True,'separate_three_call_annotation_provenance':True,
        'calls_started':len(started),'call_limit':500,'training_marker_cleared':True,
        'max_epochs_per_candidate':2,'batch':4,'threads':2,
        'selected_checkpoint':train['selected_epoch'],'export_sha256':digest(OUT/'export.json'),
        'report_sha256':digest(OUT/'report.json'),'model_sha256':exported['model_sha256']}
    write(OUT/'final-checks.json',result)
    print(json.dumps(result),flush=True)


def reuse_identical_prior(args):
    """Reuse measured prior splits only after exact model/input/runtime identity."""
    import importlib.metadata
    import psutil
    import os
    from pathlib import Path
    from librarian_round4_data import ROOT
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    prior=HERE/'runs/librarian-units-round3-20261109'
    evaluation=read(prior/'evaluation-round3.json')
    old_manifest=read(prior/'manifest.json')
    exported=read(OUT/'export.json')
    old_speed=read(prior/'speed-round3.json')
    assert exported['model_sha256']==evaluation['model_sha256']
    assert read(OUT/'selected-weight-identity.json')['same_as_round3']
    assert digest(HERE/'librarian_units_fit.py')==evaluation['evaluation_script_sha256']
    assert exported['sentencepiece_sha256']==old_manifest['preparation_identity']['sentencepiece_sha256']
    assert all(importlib.metadata.version(p)==v for p,v in old_speed['versions'].items())
    assert all(digest(prior/(name+'.jsonl'))==old_manifest['files'][name] for name in ('recall','save'))
    assert all(digest(Path(p))==v for p,v in read(OUT/'prior-splits-frozen.json')['files'].items())
    stopped=[]
    for p in psutil.process_iter(['name']):
        if p.pid==os.getpid() or p.info['name']!='python.exe':
            continue
        if p.cmdline()[-4:]==['research/librarian_round4_fit.py','evaluate','--model','round4']:
            assert Path(p.cwd()).resolve()==ROOT.resolve()
            stopped.append(p.pid)
            p.terminate()
            p.wait(timeout=10)
    target=OUT/'evaluation-round4.json'
    record=read(target) if target.exists() else {'complete':False,'model':'round4',
        'model_sha256':exported['model_sha256'],'top':10,'max_tokens':128,'splits':{}}
    record['splits']={**evaluation['splits'],**record['splits']}
    record['prior_split_reuse']={'reason':'exact int8, floating weights, tokenizer, prepared inputs, evaluator and runtime version identity',
        'prior_evaluation_sha256':digest(prior/'evaluation-round3.json'),
        'model_sha256':exported['model_sha256'],'runtime_versions':old_speed['versions'],
        'stopped_redundant_readonly_evaluation_pids':stopped,
        'new_real_data_not_reused':True}
    write(target,record)
    write(OUT/'evaluation-reuse-proof.json',record['prior_split_reuse'])
    print(json.dumps({'reused_prior_splits':list(evaluation['splits']),'stopped_own_redundant_evaluation':stopped}),flush=True)


def reuse_identical_new(args):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    r4=read(OUT/'evaluation-round4.json')
    prior=HERE/'runs/librarian-units-round3-20261109'
    r3=read(prior/'evaluation-round3.json')
    assert r4['complete'] and r3['model_sha256']==r4['model_sha256']
    assert read(OUT/'evaluation-reuse-proof.json')['model_sha256']==r4['model_sha256']
    assert read(OUT/'manifest.json')['files']=={
        name:digest(OUT/'private'/(name+'.jsonl')) for name in ('recall','save')}
    r3['splits']={**r3['splits'],**{k:r4['splits'][k] for k in ('real_train','selection_dev','real_heldout')}}
    r3['identical_model_new_split_reuse']={'source_evaluation_sha256':digest(OUT/'evaluation-round4.json'),
        'manifest_sha256':digest(OUT/'manifest.json'),'model_sha256':r4['model_sha256'],
        'reason':'round3 and selected round4 are the exact same int8 artifact and use the same native five-output inference code'}
    write(OUT/'evaluation-round3.json',r3)
    print(json.dumps({'round3_round4_share_measured_new_splits':True,'same_model_sha256':r4['model_sha256']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['source_stats','integrity','training_preflight','verify_source_units',
                                   'language_stats','final_integrity','reuse_identical_prior','reuse_identical_new'])
    args=p.parse_args()
    lower_priority()
    globals()[args.action](args)
