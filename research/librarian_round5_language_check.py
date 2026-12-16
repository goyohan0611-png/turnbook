"""Official per-user-turn language QA, metadata only, before any R5 training.

No speech text is printed, uploaded or edited. Hash/prefix lineage recovers
native WildChat coordinates; legacy unresolvable groups retain their supplied
round4b language and are explicitly marked unattested by this additional audit.
"""
from bisect import bisect_right
from collections import Counter,defaultdict
from itertools import accumulate
import random

from librarian_round5_data import (OUT,PRIVATE,PILOT,OLD,SEED,h,read,rows,write,
                                   jsonl,digest,lower,coverage,consensus,overlap_check,DECISIONS,cap_dst_eligible_train)


def finalize_dst_cap():
    """Finalize both positive and all-related caps after the sequential label job."""
    data=read(OUT/'data-manifest.json')
    train=list(rows(PRIVATE/'train-3way.jsonl'));selection=list(rows(PRIVATE/'selection-3way.jsonl'))
    capped,stats=cap_dst_eligible_train(train+selection)
    cap=data['dst_supersession_cap']
    if 'dst_eligible_after_cap' not in cap:
        cap.update(stats)
        cap['dropped']+=stats['eligible_dropped']
    else:
        assert stats['eligible_dropped']==0,'ALREADY_FINALIZED_DST_CAP_CHANGED'
    cap['dst_positive_after_cap']=sum(p['split']=='train' and p['source'] in ('multiwoz','sgd','wos')
                                     and p['labels']['supersedes'] is True for p in capped)
    if stats['eligible_dropped']:
        for split in ('train','selection'):
            seq=[p for p in capped if p['split']==split]
            jsonl(PRIVATE/(split+'-3way.jsonl'),seq)
            data['hashes'][split+'-3way.jsonl']=digest(PRIVATE/(split+'-3way.jsonl'))
            data['token_coverage'][split]={'n':len(seq),'exceeds_128':sum(p['token_counts']['exceeds_128'] for p in seq),
                'coding_path_known':sum(p['source']=='coding' and bool(u.get('path')) for p in seq for u in (p['existing'],p['new'])),
                'coding_symbol_known':sum(p['source']=='coding' and bool(u.get('symbol')) for p in seq for u in (p['existing'],p['new']))}
        data['counts']=dict(Counter('/'.join((p['split'],p['source'],p['language'],p['label_method'])) for p in capped))
        data['decision_counts']=dict(Counter('/'.join((p['split'],p['source'],p['language'],p['label_method'],d,str(v).lower()))
                                             for p in capped for d,v in p['labels'].items()))
        data['split_check']=overlap_check({'gold':list(rows(PRIVATE/'gold-3way.jsonl')),
            **{split:[p for p in capped if p['split']==split] for split in ('train','selection')}})
    write(OUT/'data-manifest.json',data)


def coordinates(u):
    evidence=u.get('wildchat_evidence') or {}
    if evidence.get('conversation_id') and evidence.get('original_turn_index') is not None:
        return h(evidence['conversation_id']),[int(evidence['original_turn_index'])]
    history=u['history'].removeprefix('wildchat-')
    if len(history) not in (20,24,64) or any(c not in '0123456789abcdef' for c in history):return None
    if any(ref[0]!=0 for ref in u['refs']):return None
    return history,[ref[1] for ref in u['refs']]


def main():
    import pyarrow.parquet as pq
    lower()
    if (OUT/'language-audit.json').exists() and read(OUT/'language-audit.json').get('complete'):return
    assert read(OUT/'data-manifest.json')['complete'],'WAIT_FOR_SEQUENTIAL_LABEL_JOB_TO_FINISH'
    finalize_dst_cap()
    plan=list(rows(PRIVATE/'gold-label-plan.jsonl'));gold=list(rows(PRIVATE/'gold-3way.jsonl'))
    need=defaultdict(set);unit_coords={}
    for p in plan:
        if p['source']!='wildchat':continue
        for u in (p['existing'],p['new']):
            coord=coordinates(u)
            if coord:
                key,refs=coord;need[key].update(refs);unit_coords[(u['id'],u['exchange_sha256'])]=coord
    observed=defaultdict(set);roles=defaultdict(set);scanned=0;hits_n=0
    files={p.name:p for root in (PILOT/'raw',OLD/'raw/wildchat') for p in root.glob('wildchat-*.parquet')}
    for path in sorted(files.values()):
        parquet=pq.ParquetFile(path);at=0;hits=[]
        for batch in parquet.iter_batches(batch_size=8192,columns=['conversation_hash'],use_threads=False):
            for i,cid in enumerate(batch.column(0).to_pylist()):
                key=h(cid)
                for prefix in (key,key[:24],key[:20]):
                    if prefix in need:hits.append((at+i,prefix))
            at+=batch.num_rows
        scanned+=at
        if not hits:continue
        ends=list(accumulate(parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)))
        bygroup=defaultdict(list)
        for row,key in hits:bygroup[bisect_right(ends,row)].append((row,key))
        for group,seq in bygroup.items():
            table=parquet.read_row_group(group,columns=['language','conversation.list.element.language','conversation.list.element.role'],use_threads=False)
            start=ends[group-1] if group else 0
            for row,key in seq:
                item=table.slice(row-start,1).to_pylist()[0];conv=item['conversation'];hits_n+=1
                for turn in need[key]:
                    if turn>=len(conv):continue
                    msg=conv[turn];roles[(key,turn)].add(msg['role'])
                    if msg['role']=='user':
                        language=msg.get('language') or item['language']
                        if language:observed[(key,turn)].add(language)
    targets={'English','Korean'};audit_rows=[];unit_languages={}
    for identity,(key,refs) in unit_coords.items():
        languages=set().union(*(observed[(key,turn)] for turn in refs))
        unit_languages[identity]=languages
        audit_rows.append({'unit_id':identity[0],'exchange_sha256':identity[1],
                           'history_digest':key,'refs':refs,'official_user_languages':sorted(languages)})
    jsonl(PRIVATE/'gold-user-language-metadata.jsonl',audit_rows)
    excluded=set();retagged={};unattested=set();reason=Counter()
    for p in plan:
        if p['source']!='wildchat':continue
        for u in (p['existing'],p['new']):
            identity=(u['id'],u['exchange_sha256'])
            languages=unit_languages.get(identity,set())
            if not languages:
                unattested.add(identity);continue
            if not languages<=targets:
                excluded.add(p['id']);reason['official_non_target_user_language']+=1
        new=p['new'];languages=unit_languages.get((new['id'],new['exchange_sha256']),set())
        if languages and languages<=targets:
            language='Korean' if 'Korean' in languages else 'English'
            if language!=p['language']:retagged[p['id']]=language
    eligible=[]
    for p in plan:
        if p['id'] in excluded:continue
        p=dict(p)
        if p['id'] in retagged:p['language']=retagged[p['id']]
        eligible.append(p)
    kept=[]
    for p in gold:
        if p['id'] in excluded:continue
        if p['id'] in retagged:
            p['language_before_official_user_turn_audit']=p['language'];p['language']=retagged[p['id']]
        kept.append(p)
    counts=coverage(kept)
    assert all(counts.get(lang+'/'+d+'/'+str(v).lower(),0)>=60 for lang in targets for d in DECISIONS for v in (True,False)),'LANGUAGE_QA_GOLD_TARGET_SHORT'
    changed=len(kept)!=len(gold) or any(p['id'] in retagged for p in kept)
    manifest=read(OUT/'gold-manifest.json');previous=digest(PRIVATE/'gold-3way.jsonl')
    if changed:
        for name in ('gold-3way.jsonl','gold-spotcheck.jsonl'):
            (PRIVATE/('before-language-audit-'+name)).write_bytes((PRIVATE/name).read_bytes())
        jsonl(PRIVATE/'gold-3way.jsonl',kept)
        jsonl(PRIVATE/'gold-spotcheck.jsonl',random.Random(SEED).sample(kept,40))
        manifest.update(revision=2,revision_reason='Official user-turn target-language QA before any model training or threshold selection',
                        previous_gold_sha256=previous,n=len(kept),all_decisions_agree_n=len(kept),coverage=counts,
                        target_language_eligible_attempted_n=len(eligible),meaning_consensus_n_before_language_qa=len(gold))
        c=Counter()
        for p in kept:
            for decision,value in p['labels'].items():
                if value is not None:c['/'.join((p['language'],decision,p['source'],str(value).lower()))]+=1
        manifest['counts']=dict(c);manifest['half_counts']=dict(Counter(p['gold_half'] for p in kept))
        _,manifest['disagreement']=consensus(eligible)
        manifest['split_check']=overlap_check({half:[p for p in kept if p['gold_half']==half] for half in ('selection','report')})
        manifest['historical_exclusion_inherited_from_original_gold_subset']=True
        for name in ('gold-3way.jsonl','gold-spotcheck.jsonl'):manifest['hashes'][name]=digest(PRIVATE/name)
        write(OUT/'gold-manifest.json',manifest)
        data=read(OUT/'data-manifest.json')
        data['split_check']=overlap_check({'gold':kept,'train':list(rows(PRIVATE/'train-3way.jsonl')),'selection':list(rows(PRIVATE/'selection-3way.jsonl'))})
        write(OUT/'data-manifest.json',data)
    result={'complete':True,'metadata_only':True,'raw_text_included':False,'scanned_rows':scanned,'matched_rows':hits_n,
            'scope':'WildChat per-user-turn language metadata for resolvable CID digests/prefixes; legacy unresolved labels are inherited, not re-attested',
            'unattested_legacy_unit_representations':len(unattested),'plan_non_target_pairs':len(excluded),
            'gold_pairs_excluded':len(gold)-len(kept),'gold_pairs_retagged':sum(p['id'] in retagged for p in kept),
            'gold_revision_changed':changed,'gold_n':len(kept),'pair_decision_labels_changed':0,
            'metadata_sha256':digest(PRIVATE/'gold-user-language-metadata.jsonl')}
    write(OUT/'language-audit.json',result);print(result,flush=True)


if __name__=='__main__':main()
