"""Verify raw hashed-IP lineage, not just the coarser pilot split components."""
from __future__ import annotations
from collections import Counter,defaultdict
import shutil
from librarian_round4b_data import OUT,PRIVATE,PILOT,read,rows,jsonl
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest


def main():
    lower()
    report_path=OUT/'raw-ip-lineage-check.json'
    if report_path.exists():
        return
    members=defaultdict(set)
    known_folds=defaultdict(set)
    for file in (PILOT/'private/histories').glob('*.json'):
        x=read(file)
        if x.get('source')!='wildchat':
            continue
        split='wildchat_heldout' if x['split']=='real_heldout' else x['split']
        raw=x.get('cross_group_sha256') or [x['group_sha256']]
        members[x['split_group_sha256']].update(raw)
        for g in raw:
            known_folds[g].add(split)
    us={u['id']:u for u in rows(PRIVATE/'units.jsonl')}
    signatures={r['exchange_sha256']:r['group_sha256'] for r in rows(PRIVATE/'wildchat-native-mixed.jsonl')}
    def raw_groups(u):
        group=u.get('wildchat_evidence',{}).get('original_group_sha256') or signatures.get(u['exchange_sha256'])
        return {group} if group else members.get(u['group_sha256'],set())
    conflicts=[]
    native=0
    for u in us.values():
        if not u.get('wildchat_evidence'):
            continue
        native+=1
        group=u['wildchat_evidence']['original_group_sha256']
        known_folds[group].add(u['split'])
    conflicts=[g for g,folds in known_folds.items() if len(folds)>1]
    assert not conflicts,'RAW_HASHED_IP_TRAIN_TEST_OVERLAP'
    ps=rows(PRIVATE/'save-candidates.jsonl')
    kept=[]
    dropped=[]
    for p in ps:
        if p['source']=='wildchat' and p['label']=='unrelated':
            a,b=raw_groups(us[p['existing']]),raw_groups(us[p['new']])
            if len(a)!=1 or len(b)!=1 or a==b:
                dropped.append(p['pair_id'])
                continue
        kept.append(p)
    if dropped:
        retired=PRIVATE/'before-raw-ip-lineage-check'
        retired.mkdir(exist_ok=True)
        for name in ('audit.json','manifest.json'):
            path=OUT/name
            if path.exists():
                assert path.resolve().is_relative_to(OUT.resolve())
                shutil.move(str(path),str(retired/name))
        jsonl(PRIVATE/'save-candidates.jsonl',kept)
        m=read(OUT/'structural-candidates.json')
        m['save_counts']=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in kept))
        m['files']['save-candidates']=digest(PRIVATE/'save-candidates.jsonl')
        write(OUT/'structural-candidates.json',m)
    write(report_path,{'passed':True,'new_native_mixed_units_checked':native,'raw_buckets':len(known_folds),
        'raw_bucket_cross_split_conflicts':0,'ambiguous_or_same_bucket_pairs_dropped':len(dropped),
        'dropped_pair_ids':dropped,'method':'source raw bucket hash or unambiguous pilot lineage; never infer identity'})
    print({'raw_bucket_conflicts':0,'ambiguous_pairs_dropped':len(dropped)},flush=True)


if __name__=='__main__':
    main()
