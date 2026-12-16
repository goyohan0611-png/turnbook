"""Regression proofs and source-group leakage checks, with content-free output."""
from __future__ import annotations
from collections import defaultdict,Counter
import json
from pathlib import Path
from librarian_round4b_data import OUT,PRIVATE,HERE,PILOT,read,rows,prepare,is_ack
from librarian_round4b_extract import lower,write
from librarian_units import build_units,prepare as prior_prepare,prepared_pair
from librarian_units_data import tokenizer
from librarian_round4b_sources import digest


def regression():
    tok=tokenizer()
    tok.enable_truncation(128)
    history={'sessions':[{'date':'2026-11-10','app':'a local coding editor',
             'project_folder':'a long explicit project folder with many metadata words',
             'turns':[{'role':'user','text':'Review the implementation. '+('context '*100)+'Set the cache timeout to 7000.'},
                      {'role':'assistant','text':'Done. '+('details '*100)+'Updated timeout in cache.py.',
                       'files_changed':['cache.py']}]}]}
    u=build_units(history,'synthetic-regression-fixture')[0][0]
    before=prior_prepare(u,tok,62)
    after=prepare(u,tok,62)
    assert 'cache.py' not in before,'PILOT_HEADER_LOSS_FIXTURE_NO_LONGER_REPRODUCES'
    assert 'cache.py' in after,'FILES_NOT_PRESERVED'
    assert '7000' in after,'USER_TAIL_NOT_PRESERVED'
    a,b=prepared_pair(after,after,tok)
    assert len(tok.encode(a,b).ids)<=128
    assert is_ack({'user':'Thanks!','assistant':"You're welcome!"})
    assert not is_ack({'user':'Thanks!','assistant':'Updated the timeout to 7000.'})
    assert not is_ack({'user':'Okay','assistant':'I will modify cache.py.'})
    # Header content is independent of the question, label and candidate partner.
    assert prepare(u,tok,62)==after
    long_unit=json.loads(json.dumps(u))
    long_unit['header']['files_changed']=['workspace/very_long_repository_identifier/'+'nested/'*10+'cache.py']
    long_unit['header']['symbols_changed']=[{'name':'adjust_timeout','kind':'function'}]
    long_text=prepare(long_unit,tok,62)
    assert 'cache.py' in long_text and 'adjust_timeout' in long_text
    from librarian_round4b_refresh import declarations
    first=declarations('def changed():\n    return 1\ndef untouched():\n    return 9\n')
    second=declarations('def changed():\n    return 2\ndef untouched():\n    return 9\n')
    assert first['changed']['ast']!=second['changed']['ast']
    assert first['untouched']['ast']==second['untouched']['ast']
    assert declarations('def incomplete(') is None
    fixture=PRIVATE/'jsonl-unicode-regression.jsonl'
    fixture.parent.mkdir(parents=True,exist_ok=True)
    fixture.write_text(json.dumps({'text':'synthetic\u2028separator\u0085inside'},ensure_ascii=False)+'\n'+
                       json.dumps({'text':'second row'})+'\n',encoding='utf-8')
    assert len(rows(fixture))==2 and '\u2028' in rows(fixture)[0]['text']
    fixture.unlink()
    # Reproduce the real sampler pressure: the rare relation has only
    # synthetic rows and mixed-language synthetic rows exist for every class.
    # This used to deadlock after 40 rows despite ample allowed capacity.
    from librarian_round4b_fit import balanced_epoch
    toy=[]
    def add(source,task,target,lang,syn):
        for i in range(40):
            toy.append({'id':f'{source}-{task}-{target}-{i}','source':source,'task':task,
                        'target':target,'language':lang,'synthetic':syn,'first':'toy','second':'toy'})
    for target in (1,2,3):
        add('taskmaster','save',target,'English',False)
    add('aihub_daily','save',3,'Korean',False)
    add('coding','save',0,'English',True)
    for target in range(4):
        add('round3_synthetic','save',target,'Korean with English technical terms',True)
    for target in (0,1):
        add('wildchat','recall',target,'English',False)
    settings={'max_examples_per_epoch':200,'max_uses_per_row_per_epoch':3,
              'sampling_language_targets':{'English':.5,'Korean':.375,'Korean with English technical terms':.125},
              'desired_save_source_weights':{'taskmaster':.2,'aihub_daily':.2,'coding':.2,'round3_synthetic':.1}}
    planned=balanced_epoch(toy,settings,0)
    assert max(Counter(r['id'] for r in planned).values())<=3
    saves=[r for r in planned if r['task']=='save']
    counts=Counter(r['target'] for r in saves)
    assert len(planned)==192 and len(set(counts.values()))==1
    for at in range(4,len(saves)+1,4):
        assert sum(r['synthetic'] for r in saves[:at])<=.3*at
    write(OUT/'sampler-regression.json',{'passed':True,'synthetic_fixtures_only':True,
        'mixed_language_rare_synthetic_relation_deadlock_checked':True,'examples':len(planned),
        'save_relation_counts':dict(counts),'all_complete_save_batch_caps_checked':True})
    write(OUT/'regression-checks.json',{'passed':True,'pilot_header_information_loss_reproduced':True,
        'round4b_files_and_final_value_retained':True,'pair_tokens':len(tok.encode(a,b).ids),
        'whole_exchange_throwaway_checks':3,'long_path_filename_and_symbol_preserved':True,
        'changed_ast_declarations_checked':True,'jsonl_unicode_separators_preserved':True,'synthetic_fixtures_only':True})


def data_check():
    us=rows(PRIVATE/'units.jsonl')
    ps=rows(PRIVATE/'save.jsonl')
    qs=rows(PRIVATE/'recall.jsonl')
    units={u['id']:u for u in us}
    assert len(units)==len(us),'DUPLICATE_UNIT_IDS'
    language_counts=Counter(u['language'] for u in us)
    # The recovery adds source-structured pairs beyond the original 20k unit
    # quota. Actual counts are reported; units are not removed to hit a quota.
    assert all(language_counts[lang]>0 for lang in ('English','Korean','Korean with English technical terms'))
    groups=defaultdict(set)
    code_repos=defaultdict(set)
    signatures=defaultdict(set)
    for u in us:
        groups[(u['source'],u['group_sha256'])].add(u['split'])
        signatures[u['exchange_sha256']].add(u['split'])
        if u['source']=='coding':
            code_repos[u['domain']].add(u['split'])
    assert not any(len(x)>1 for x in groups.values()),'SOURCE_GROUP_LEAKAGE'
    assert not any(len(x)>1 for x in code_repos.values()),'CODING_REPOSITORY_LEAKAGE'
    assert not any(len(x)>1 for x in signatures.values()),'EXACT_EXCHANGE_LEAKAGE'
    members=defaultdict(set)
    for file in (PILOT/'private/histories').glob('*.json'):
        obj=read(file)
        if obj.get('source')=='wildchat':
            members[obj['split_group_sha256']].update(obj.get('cross_group_sha256') or [obj['group_sha256']])
    native={u['exchange_sha256']:u['group_sha256'] for u in rows(PRIVATE/'wildchat-native-mixed.jsonl')}
    raw_folds=defaultdict(set)
    for u in us:
        if u['source']!='wildchat':continue
        raw=u.get('wildchat_evidence',{}).get('original_group_sha256') or native.get(u['exchange_sha256'])
        buckets={raw} if raw else members.get(u['group_sha256']) or {u['group_sha256']}
        for bucket in buckets:raw_folds[bucket].add(u['split'])
    assert all(len(v)==1 for v in raw_folds.values()),'WILDCHAT_RAW_IP_CROSS_SPLIT_LEAKAGE'
    tok=tokenizer()
    tok.enable_truncation(128)
    for p in ps:
        assert p['existing'] in units and p['new'] in units
        assert p['split']==units[p['existing']]['split']==units[p['new']]['split']
        assert len(tok.pieces(p['first']))+len(tok.pieces(p['second']))+4<=128
        assert p.get('evidence')
        assert p['group_sha256']==units[p['new']]['group_sha256']
        if p['label']=='newer_value' and p['split']=='train':
            assert p.get('input_sufficient') is not False
    for q in qs:
        assert len(q['candidates'])==10
        assert len({c['unit_id'] for c in q['candidates']})==10
        assert any(c['label'] for c in q['candidates'])
        assert all(c['unit_id'] in units and units[c['unit_id']]['split']==q['split'] for c in q['candidates'])
        assert all(len(tok.pieces(c['first']))+len(tok.pieces(c['second']))+4<=128 for c in q['candidates'])
    replay_counts={}
    if (OUT/'replay-audit.json').exists() and read(OUT/'replay-audit.json')['complete']:
        from librarian_round4b_data import PRIOR
        replay_units={u['id'] for u in rows(PRIOR/'units.jsonl') if u['split']=='train'}
        rp,rq=rows(PRIVATE/'replay-save.jsonl'),rows(PRIVATE/'replay-recall.jsonl')
        assert all(p['split']=='train' and p['new'] in replay_units and p['existing'] in replay_units and
            len(tok.pieces(p['first']))+len(tok.pieces(p['second']))+4<=128 for p in rp)
        assert all(q['split']=='train' and len(q['candidates'])==10 and any(c['label'] for c in q['candidates']) and
            all(c['unit_id'] in replay_units and len(tok.pieces(c['first']))+len(tok.pieces(c['second']))+4<=128
                for c in q['candidates']) for q in rq)
        replay_counts={'save_pairs':len(rp),'recall_groups':len(rq),'train_only':True}
    write(OUT/'data-integrity.json',{'passed':True,'units':len(us),'save_pairs':len(ps),'recall_groups':len(qs),
        'language_counts':dict(language_counts),
        'audited_round3_replay':replay_counts,
        'source_groups':len(groups),'coding_repository_groups':len(code_repos),'group_overlap':0,
        'wildchat_raw_ip_buckets':len(raw_folds),'wildchat_raw_ip_cross_split_overlap':0,
        'exact_exchange_cross_split_overlap':0,'files':{n:digest(PRIVATE/(n+'.jsonl')) for n in ('units','save','recall')}})


if __name__=='__main__':
    import argparse
    lower()
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['regression','data_check'])
    args=p.parse_args()
    globals()[args.action]()
    print(json.dumps({'check':args.action,'passed':True}))
