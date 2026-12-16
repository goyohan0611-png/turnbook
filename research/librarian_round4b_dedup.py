"""Quarantine whole source groups when pilot reuse creates a cross-source duplicate.

Selection groups have priority; no model metric or annotation label affects the
decision. Re-audit changed source/relation populations using the same fixed seed.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import shutil
from pathlib import Path
from librarian_round4b_data import OUT,PRIVATE,read,rows,jsonl
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest


def main():
    lower()
    report_path=OUT/'duplicate-quarantine.json'
    if report_path.exists():
        return
    us=rows(PRIVATE/'units.jsonl')
    signatures=defaultdict(list)
    for u in us:
        signatures[u['exchange_sha256']].append(u)
    dropped=set()
    collisions=[]
    rank=lambda u:(0 if u['split']=='selection_dev' else 2 if u['split']=='train' else 1,u['source'],u['group_sha256'])
    for sig,seq in signatures.items():
        if len({u['split'] for u in seq})<=1:
            continue
        ordered=sorted(seq,key=rank)
        winner=ordered[0]
        for u in ordered[1:]:
            if u['split']!=winner['split']:
                dropped.add((u['source'],u['group_sha256']))
        collisions.append({'exchange_sha256':sig,'preserved_source':winner['source'],'preserved_split':winner['split']})
    kept=[u for u in us if (u['source'],u['group_sha256']) not in dropped]
    ids={u['id'] for u in kept}
    originals={'save-candidates':rows(PRIVATE/'save-candidates.jsonl'),
               'recall-candidates':rows(PRIVATE/'recall-candidates.jsonl')}
    ps=[p for p in originals['save-candidates'] if p['new'] in ids and p['existing'] in ids]
    qs=[q for q in originals['recall-candidates'] if all(c['unit_id'] in ids for c in q['candidates'])]
    if dropped:
        # Existing paid answers remain reusable by unchanged IDs. Changed
        # populations are deterministically sampled anew before any model load.
        retired=PRIVATE/'audit-before-duplicate-quarantine'
        retired.mkdir(exist_ok=True)
        for name in ('audit.json','manifest.json'):
            p=OUT/name
            if p.exists():
                assert p.resolve().is_relative_to(OUT.resolve())
                shutil.move(str(p),str(retired/name))
    jsonl(PRIVATE/'units.jsonl',kept)
    jsonl(PRIVATE/'save-candidates.jsonl',ps)
    jsonl(PRIVATE/'recall-candidates.jsonl',qs)
    report={'complete':True,'method':'whole-source-group quarantine; selection priority; no model/label based choice',
        'collisions':collisions,'dropped_groups':[{'source':s,'group_sha256':g} for s,g in sorted(dropped)],
        'dropped_units':len(us)-len(kept),'dropped_save_candidates':len(originals['save-candidates'])-len(ps),
        'dropped_recall_candidates':len(originals['recall-candidates'])-len(qs),'before_any_training':True}
    write(report_path,report)
    m=read(OUT/'structural-candidates.json')
    for name,rs,keys in [('unit_counts',kept,('source','split','language')),
                         ('save_counts',ps,('source','split','language','label')),
                         ('recall_counts',qs,('source','split','language'))]:
        m[name]=dict(Counter('/'.join(r[k] for k in keys) for r in rs))
    for name in ('units','save-candidates','recall-candidates'):
        m['files'][name]=digest(PRIVATE/(name+'.jsonl'))
    m['duplicate_quarantine_sha256']=digest(report_path)
    write(OUT/'structural-candidates.json',m)
    print({'duplicate_groups_quarantined':len(dropped),'units_removed':report['dropped_units']},flush=True)


if __name__=='__main__':
    main()
