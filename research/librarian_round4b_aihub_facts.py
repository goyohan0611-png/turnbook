"""Use AI Hub's own per-turn fact summaries to reject factless unrelated units.

Local-only. Actual summary strings never leave the dataset process; units retain
only summary hashes and source-file hashes for independent local verification.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import re
import shutil
from librarian_round4b_data import OUT,PRIVATE,read,rows,jsonl
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_round4b_data import h


def main():
    lower()
    path=OUT/'aihub-fact-evidence.json'
    if path.exists():
        return
    us=rows(PRIVATE/'units.jsonl')
    histories=defaultdict(list)
    for u in us:
        if u['source'].startswith('aihub'):
            histories[u['history']].append(u)
    count=Counter()
    for meta in rows(PRIVATE/'aihub-metadata-index.jsonl'):
        if meta['history'] not in histories:
            continue
        assert digest(meta['file'])==meta['sha256'],'AIHUB_LOCAL_SOURCE_CHANGED'
        source=read(meta['file'])
        sessions=sorted(source['sessionInfo'],key=lambda s:int(re.sub(r'\D','',str(s.get('nthSession','0'))) or 0))
        for u in histories[meta['history']]:
            summaries=[]
            for session,turn in u['refs']:
                dialog=[t for t in sessions[session]['dialog'] if t.get('speaker') in ('speaker1','speaker2')]
                value=dialog[turn].get('summary')
                if isinstance(value,str) and len(re.sub(r'\s','',value))>=6:
                    summaries.append(h(value))
            u['source_fact_summary_sha256']=summaries
            u['source_fact_metadata_sha256']=meta['sha256']
            count['units_checked']+=1
            count['units_with_explicit_fact_summary']+=bool(summaries)
    lookup={u['id']:u for u in us}
    original=rows(PRIVATE/'save-candidates.jsonl')
    kept=[]
    dropped=[]
    for p in original:
        if p['source'].startswith('aihub') and p['label']=='unrelated':
            proof=lookup[p['new']].get('source_fact_summary_sha256',[])
            if not proof:
                dropped.append(p['pair_id'])
                continue
            p=p|{'evidence':p['evidence']|{'new_fact_summary_sha256':proof,
                'metadata_file_sha256':lookup[p['new']]['source_fact_metadata_sha256']}}
        kept.append(p)
    retired=PRIVATE/'before-aihub-explicit-facts'
    retired.mkdir(exist_ok=True)
    for name in ('audit.json','manifest.json'):
        target=OUT/name
        if target.exists():
            assert target.resolve().is_relative_to(OUT.resolve())
            shutil.move(str(target),str(retired/name))
    jsonl(PRIVATE/'units.jsonl',us)
    jsonl(PRIVATE/'save-candidates.jsonl',kept)
    report={'passed':True,'statistics':dict(count),'unrelated_without_explicit_fact_summary_dropped':len(dropped),
        'dropped_pair_ids':dropped,'method':'actual per-turn source summary annotation; hashes only; reject absent/short summaries',
        'aihub_text_external':False}
    write(path,report)
    m=read(OUT/'structural-candidates.json')
    m['save_counts']=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in kept))
    for name in ('units','save-candidates'):
        m['files'][name]=digest(PRIVATE/(name+'.jsonl'))
    m['aihub_fact_evidence_sha256']=digest(path)
    write(OUT/'structural-candidates.json',m)
    print({'fact_annotated_units':count['units_with_explicit_fact_summary'],'ambiguous_unrelated_dropped':len(dropped)},flush=True)


if __name__=='__main__':
    main()
