"""Complete the original language quotas with independently mined WildChat units.

Only inactive TRAIN units are trimmed. Selection/heldout groups, coding units,
accepted non-unrelated pairs, and every accepted recall candidate are protected.
No model metric influences collection, trimming, or label generation.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import shutil
from librarian_round4b_data import Builder,HERE,ROOT,OUT,PRIVATE,PILOT,LANGS,h,read,rows,jsonl
from librarian_round4b_refine import TERMS
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_units import FILE


def unit_language(u):
    if u['source'].startswith('aihub') or re.search('[가-힣]',u['user']):
        text=u['user']+'\n'+u['assistant']
        return LANGS[2] if TERMS.search(text) or FILE.search(text) else LANGS[1]
    return LANGS[0]


def durable(record):
    # A technical word inside thanks alone is not a durable technical exchange.
    return not (re.search(r'감사|고마워|thank',record['user'],re.I) and
                not re.search(r'코드|오류|에러|문제|수정|작성|구현|알려|설명|어떻게|왜|해결|정의|차이|함수|쿼리|무엇|뭔|질문',record['user']))


def main():
    lower()
    assert not (ROOT/'.turnbook-handoff/training-running').exists(),'STOP_PROVISIONAL_TRAINING_FIRST'
    assert read(OUT/'wildchat-scale.json')['complete'],'NATIVE_MIXED_CENSUS_RUNNING'
    assert read(OUT/'audit.json')['complete']
    old_manifest=read(OUT/'structural-candidates.json')
    old_audit=read(OUT/'audit.json')
    us=rows(PRIVATE/'units.jsonl')
    ps=rows(PRIVATE/'save.jsonl')
    qs=rows(PRIVATE/'recall.jsonl')
    for u in us:
        u['language']=unit_language(u)
    before=Counter(u['language'] for u in us)
    b=Builder()
    b.units=list(us)
    b.seen_content={u['exchange_sha256']:u['split'] for u in us}
    pilot_groups={}
    for path in (PILOT/'private/histories').glob('*.json'):
        x=read(path)
        if x.get('source')=='wildchat':
            split='wildchat_heldout' if x['split']=='real_heldout' else x['split']
            pilot_groups[x['group_sha256']]=(split,x['split_group_sha256'])
    candidates=rows(PRIVATE/'wildchat-native-mixed.jsonl')
    grouped=defaultdict(list)
    for r in sorted(candidates,key=lambda r:h(r['exchange_sha256'])):
        if durable(r):
            grouped[r['conversation_id']].append(r)
    additions=[]
    target=2500
    mixed=before[LANGS[2]]
    for cid,rs in grouped.items():
        if mixed>=target:
            break
        # Empty assistant placeholders preserve original turn coordinates but
        # never create units or enter model inputs.
        rs=sorted(rs,key=lambda r:r['turn_index'])[:target-mixed]
        turns=[{'role':'assistant','text':''} for _ in range(max(r['turn_index'] for r in rs)+2)]
        byindex={}
        for r in rs:
            at=r['turn_index']
            turns[at]={'role':'user','text':r['user']}
            turns[at+1]={'role':'assistant','text':r['assistant']}
            byindex[at]=r
        rawgroup=rs[0]['group_sha256']
        split,group=pilot_groups.get(rawgroup,('wildchat_heldout' if int(rawgroup[:8],16)%10==0 else 'train',rawgroup))
        generated=b.history('wildchat',cid,[{'date':rs[0]['date'],'turns':turns}],split,'wildchat')
        for u in generated:
            r=byindex[u['refs'][0][1]]
            u.update(language=LANGS[2],group_sha256=group,
                wildchat_evidence={'conversation_id':cid,'source_shard':r['source_shard'],
                                   'original_turn_index':r['turn_index'],'original_group_sha256':rawgroup})
            additions.append(u)
            mixed+=1
    assert mixed==target,f'INSUFFICIENT_NATIVE_MIXED_UNITS_{mixed}'
    # Preserve qualified questions and rare/continuation relationships. Trim
    # only ordinary training units that otherwise inflate the language quota.
    protected={u['id'] for u in b.units if u['split']!='train' or u['source']=='coding'}
    protected.update(c['unit_id'] for q in qs for c in q['candidates'])
    protected.update(uid for p in ps if p['label']!='unrelated' for uid in (p['new'],p['existing']))
    removed=set()
    trim_counts={}
    for lang,goal in ((LANGS[0],10000),(LANGS[1],7500)):
        present=sum(u['language']==lang for u in b.units)
        eligible=sorted([u for u in b.units if u['language']==lang and u['split']=='train' and u['id'] not in protected],
                        key=lambda u:h('quota-trim:'+u['id']))
        need=max(0,present-goal)
        assert len(eligible)>=need,'INSUFFICIENT_INACTIVE_TRAIN_UNITS_FOR_LANGUAGE_QUOTA'
        removed.update(u['id'] for u in eligible[:need])
        trim_counts[lang]=need
    final_units=[u for u in b.units if u['id'] not in removed]
    ids={u['id'] for u in final_units}
    unit_byid={u['id']:u for u in final_units}
    ps=[p|{'language':unit_byid[p['new']]['language']} for p in ps if p['new'] in ids and p['existing'] in ids]
    qs=[q|{'language':unit_byid[next(c['unit_id'] for c in q['candidates'] if c['label'])]['language']}
        for q in qs if all(c['unit_id'] in ids for c in q['candidates'])]
    b.saves=[]
    pools=defaultdict(list)
    for u in final_units:
        if u['source']=='wildchat' and u['language']==LANGS[2]:
            pools[u['split']].append(u)
    for seq in pools.values():
        seq.sort(key=lambda u:(str(u['header']['date']),u['id']))
    anchor_usage=Counter()
    for new in additions:
        pool=pools[new['split']]
        eligible=[u for u in pool if u['group_sha256']!=new['group_sha256'] and
                  str(u['header']['date'])<str(new['header']['date']) and anchor_usage[u['id']]<4]
        old=min(eligible,key=lambda u:h(new['id']+u['id'])) if eligible else None
        if old:
            anchor_usage[old['id']]+=1
            b.pair(old,new,'unrelated',{'rule':'distinct_hashed_ip_buckets_durable_technical_exchange',
                'old_group_sha256':old['group_sha256'],'new_group_sha256':new['group_sha256'],
                'new_conversation_id':new['wildchat_evidence']['conversation_id'],
                'new_source_shard':new['wildchat_evidence']['source_shard']})
    byhistory=defaultdict(list)
    for u in additions:
        byhistory[u['history']].append(u)
    for seq in byhistory.values():
        seq.sort(key=lambda u:u['refs'][0][1])
        for old,new in zip(seq,seq[1:]):
            if re.search(r'바꿔|변경|아니라|대신|replace|instead|change',new['user'],re.I):
                continue
            common=set(FILE.findall(old['user']))&set(FILE.findall(new['user']))
            if common:
                anchor=sorted(common)[0]
                b.pair(old,new,'same_task',{'rule':'same_source_conversation_same_explicit_file_no_replacement_cue',
                    'anchor':anchor,'conversation_id':new['wildchat_evidence']['conversation_id'],
                    'old_turn':old['refs'][0][1],'new_turn':new['refs'][0][1]})
    existing={(p['new'],p['existing']) for p in ps}
    for p in b.saves:
        if (p['new'],p['existing']) not in existing:
            ps.append(p)
            existing.add((p['new'],p['existing']))
    totals=Counter(u['language'] for u in final_units)
    assert totals==Counter({LANGS[0]:10000,LANGS[1]:7500,LANGS[2]:2500})
    retired=PRIVATE/'before-native-mixed-integration'
    retired.mkdir(exist_ok=True)
    for name in ('units.jsonl','save-candidates.jsonl','recall-candidates.jsonl','save.jsonl','recall.jsonl'):
        path=PRIVATE/name
        if path.exists():
            assert path.resolve().is_relative_to(OUT.resolve())
            shutil.move(str(path),str(retired/name))
    for name in ('audit.json','manifest.json','structural-candidates.json'):
        path=OUT/name
        if path.exists():
            assert path.resolve().is_relative_to(OUT.resolve())
            shutil.move(str(path),str(retired/name))
    jsonl(PRIVATE/'units.jsonl',final_units)
    jsonl(PRIVATE/'save-candidates.jsonl',ps)
    jsonl(PRIVATE/'recall-candidates.jsonl',qs)
    result={'complete':True,'unit_language_counts':dict(totals),'new_native_mixed_units':len(additions),
        'trimmed_inactive_train_units':trim_counts,'trimmed_unit_ids':sorted(removed),
        'protected_recall_and_nonunrelated_pairs':True,'selection_and_heldout_units_preserved':True,
        'coding_units_preserved':True,'coding_share_of_units':sum(u['source']=='coding' for u in final_units)/len(final_units),
        'new_structural_save_pairs':len(b.saves),'prior_failed_cells_removed':old_audit['dropped_cells'],
        'collection_did_not_use_model_metrics':True,'final_independent_audit_required':True,
        'script_sha256':digest(Path(__file__)),'wildchat_census_sha256':digest(OUT/'wildchat-scale.json'),
        'old_audit_sha256':digest(retired/'audit.json'),'old_manifest_sha256':digest(retired/'manifest.json')}
    write(OUT/'native-mixed-integration.json',result)
    m=old_manifest
    m['original_base_collection_script_sha256']=m['script_sha256']
    m['script_sha256']=digest(HERE/'librarian_round4b_data.py')
    m['jsonl_unicode_separator_fix']=True
    for name,rs,keys in [('unit_counts',final_units,('source','split','language')),
                         ('save_counts',ps,('source','split','language','label')),
                         ('recall_counts',qs,('source','split','language'))]:
        m[name]=dict(Counter('/'.join(r[k] for k in keys) for r in rs))
    for name in ('units','save-candidates','recall-candidates'):
        m['files'][name]=digest(PRIVATE/(name+'.jsonl'))
    m['native_mixed_integration_sha256']=digest(OUT/'native-mixed-integration.json')
    write(OUT/'structural-candidates.json',m)
    print(json.dumps({'unit_languages':dict(totals),'added_native_mixed':len(additions),'new_pairs':len(b.saves)}),flush=True)


if __name__=='__main__':
    main()
