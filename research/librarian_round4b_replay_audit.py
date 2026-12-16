"""Audit the frozen round3 TRAIN replay, never its selection/evaluation records.

Reprepare train inputs with this run's question-independent representation. The
original synthetic labels remain immutable; failed cells/rows are excluded.
Every paid audit shares the same global 300-call ledger as public real sources.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import json
import math
import random
from pathlib import Path
from librarian_round4b_data import HERE,OUT,PRIVATE,PRIOR,SEED,read,rows,jsonl,h,prepare
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_round4b_audit import external_call,payload
from librarian_units import prepared_pair
from librarian_units_data import tokenizer


def main():
    lower()
    assert read(OUT/'audit.json')['complete']
    assert not (OUT/'training-data-ready.json').exists(),'REPLAY_MUST_BE_FROZEN_BEFORE_TRAINING'
    tok=tokenizer()
    tok.enable_truncation(128)
    units={u['id']:u|{'source':'round3_synthetic','group_sha256':h('round3/'+u['history'])}
           for u in rows(PRIOR/'units.jsonl') if u['split']=='train'}
    for u in units.values():
        u['prepared_text']=prepare(u,tok,96)
        u['prepared_save_text']=prepare(u,tok,62)
    ps=[]
    for old in rows(PRIOR/'save.jsonl'):
        if old['split']!='train':
            continue
        assert old['new'] in units and old['existing'] in units
        first,second=prepared_pair(units[old['new']]['prepared_save_text'],units[old['existing']]['prepared_save_text'],tok)
        ps.append(old|{'source':'round3_synthetic','synthetic':True,'pair_id':'round3-replay/'+old['pair_id'],
            'first':first,'second':second,'evidence':{'rule':'frozen_round3_train_label','original_pair_id':old['pair_id']}})
    qs=[]
    for old in rows(PRIOR/'recall.jsonl'):
        if old['split']!='train':
            continue
        assert all(c['unit_id'] in units for c in old['candidates'])
        candidates=[]
        for c in old['candidates']:
            first,second=prepared_pair(old['query'],units[c['unit_id']]['prepared_text'],tok)
            candidates.append(c|{'first':first,'second':second})
        qs.append(old|{'source':'round3_synthetic','synthetic':True,'qid':'round3-replay/'+old['qid'],'candidates':candidates})
    cells=defaultdict(list)
    for p in ps+qs:
        cells[p.get('label','recall')].append(p)
    answers={r['id']:r for r in rows(PRIVATE/'replay-audit-answers.jsonl')}
    report={'complete':False,'source':'round3_synthetic','train_only':True,'threshold':.9,
        'minimum_sample_fraction':.02,'cells':{},'dropped_cells':[],'audit_method':'source-provenance-v2',
        'preparation_script_sha256':digest(HERE/'librarian_round4b_data.py'),
        'script_sha256':digest(Path(__file__)),
        'original_files_sha256':{n:digest(PRIOR/(n+'.jsonl')) for n in ('units','save','recall')}}
    accepted=set()
    for relation,seq in sorted(cells.items()):
        seq=sorted(seq,key=lambda p:p.get('pair_id',p.get('qid')))
        sample=random.Random(SEED+int(h('round3_synthetic/'+relation)[:8],16)).sample(
            seq,min(len(seq),max(30,math.ceil(len(seq)*.02))))
        missing=[p for p in sample if p.get('pair_id',p.get('qid')) not in answers]
        size=3 if relation=='recall' else 12
        for at in range(0,len(missing),size):
            batch=missing[at:at+size]
            for attempt in range(3):
                try:
                    result=external_call([payload(p,units) for p in batch])
                    break
                except ValueError:
                    if attempt==2:
                        raise
            for r in result:
                answers[r['id']]=r
                with (PRIVATE/'replay-audit-answers.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(r)+'\n')
            print(json.dumps({'audit_source':'round3_synthetic','relation':relation,
                'done':min(at+len(batch),len(missing)),'of':len(missing)}),flush=True)
        n_ok=sum(answers[p.get('pair_id',p.get('qid'))]['label']==('valid' if relation=='recall' else relation) for p in sample)
        key='round3_synthetic/'+relation
        cell={'n':len(seq),'sample_n':len(sample),'sample_fraction':len(sample)/len(seq),'agree_n':n_ok,
            'agreement':n_ok/len(sample),'audit_kind':'blind-Codex','sample_ids':[p.get('pair_id',p.get('qid')) for p in sample]}
        cell['retained']=cell['agreement']>=.9
        report['cells'][key]=cell
        if cell['retained']:
            accepted.add(relation)
        else:
            report['dropped_cells'].append(key)
        write(OUT/'replay-audit.json',report)
    def keep(p):
        relation=p.get('label','recall')
        answer=answers.get(p.get('pair_id',p.get('qid')))
        return (relation in accepted and (answer is None or
            (answer['label']==('valid' if relation=='recall' else relation) and answer['prepared_sufficient'])))
    kept_p=[p for p in ps if keep(p)]
    kept_q=[q for q in qs if keep(q)]
    jsonl(PRIVATE/'replay-save.jsonl',kept_p)
    jsonl(PRIVATE/'replay-recall.jsonl',kept_q)
    report.update(complete=True,kept_save=len(kept_p),kept_recall=len(kept_q),
        files={n:digest(PRIVATE/('replay-'+n+'.jsonl')) for n in ('save','recall')})
    write(OUT/'replay-audit.json',report)
    audit=read(OUT/'audit.json')
    audit['calls']=dict(Counter(c['status'] for c in rows(PRIVATE/'calls.jsonl')))
    audit['replay_audit_sha256']=digest(OUT/'replay-audit.json')
    write(OUT/'audit.json',audit)
    manifest=read(OUT/'manifest.json')
    manifest['audit_sha256']=digest(OUT/'audit.json')
    manifest['replay_audit_sha256']=digest(OUT/'replay-audit.json')
    write(OUT/'manifest.json',manifest)


if __name__=='__main__':
    main()
