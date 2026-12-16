"""Final artifact/lineage audit; local only, no neural model or raw text output."""
from collections import Counter
import random

from librarian_round5_data import (OUT,PRIVATE,HERE,DECISIONS,LIMIT_CALLS,LIMIT_PAIRS,SEED,
     read,rows,digest,write,overlap_check,lower,coverage)


def main():
    lower()
    gold=list(rows(PRIVATE/'gold-3way.jsonl'));train=list(rows(PRIVATE/'train-3way.jsonl'));selection=list(rows(PRIVATE/'selection-3way.jsonl'))
    g=read(OUT/'gold-manifest.json');d=read(OUT/'data-manifest.json');lineage=read(PRIVATE/'lineage-final.json')
    check=overlap_check({'train':train,'selection':selection,'gold':gold})
    overlap_check({half:[p for p in gold if p['gold_half']==half] for half in ('selection','report')},set(lineage['forbidden_roots']))
    historical=set(lineage['historical_sigs'])
    assert all(u['exchange_sha256'] not in historical for p in gold for u in (p['existing'],p['new'])),'GOLD_HISTORICAL_EXCHANGE_OVERLAP'
    allrows=gold+train+selection
    assert len({p['id'] for p in allrows})==len(allrows),'DUPLICATE_PAIR_ID'
    assert coverage(gold)==g['coverage'],'GOLD_COVERAGE_CHANGED'
    assert all(g['coverage'].get(lang+'/'+decision+'/'+str(value).lower(),0)>=60
               for lang in ('English','Korean') for decision in DECISIONS for value in (True,False))
    for p in train+selection:
        if p['source'] in ('coding','wildchat','taskmaster','oasst2'):
            assert p['original_split']=='train' or (
                p['source']=='coding' and p['original_split'] is None
                and p['mining_stratum']=='same_repository_different_trajectory'),'OLD_NONTRAIN_MIGRATED'
    for p in allrows:
        labels=p['labels']
        assert type(labels['related']) is bool and type(labels['throwaway']) is bool
        assert (type(labels['supersedes']) is bool) if labels['related'] else labels['supersedes'] is None
        if p['source'].startswith('aihub'):assert p['label_method']=='rule-labeled'
        else:
            assert p['label_method']=='two-pass-meaning'
            assert p['labels_by_pass']['A']==p['labels_by_pass']['B']==labels
        if p['source']=='coding':
            for side in ('existing','new'):
                assert 'path' in p[side] and 'symbol' in p[side]
                known=(p[side].get('coding_evidence') or {}).get('file')
                if known:assert p[side]['path']==known
        tc=p['token_counts']
        assert p['first']=='User: '+p['new']['user']+'\nAssistant: '+p['new']['assistant'],'FIRST_NEW_UNIT_MISMATCH'
        assert p['second']=='User: '+p['existing']['user']+'\nAssistant: '+p['existing']['assistant'],'SECOND_EXISTING_UNIT_MISMATCH'
        assert tc['pair_with_special_tokens']==tc['first']+tc['second']+4
        assert tc['round4b_prepared_pair_with_special_tokens']<=128
    from librarian_units_data import tokenizer
    tok=tokenizer()
    for p in random.Random(SEED).sample(allrows,min(80,len(allrows))):
        assert len(tok.pieces(p['first']))==p['token_counts']['first']
        assert len(tok.pieces(p['second']))==p['token_counts']['second']
    spot=list(rows(PRIVATE/'gold-spotcheck.jsonl'))
    assert len(spot)==40 and len({p['id'] for p in spot})==40
    assert {p['id'] for p in spot}<={p['id'] for p in gold}
    plans=list(rows(PRIVATE/'gold-label-plan.jsonl'))+list(rows(PRIVATE/'train-label-plan.jsonl'))
    byid={p['id']:p for p in plans}
    calls=list(rows(PRIVATE/'calls.jsonl'));started=[c for c in calls if c['status']=='started']
    call_by_number={c['call']:c for c in started}
    for p in allrows:
        if p['source'] in ('multiwoz','sgd','wos'):
            for number in p['label_calls'].values():
                c=call_by_number[number]
                assert c.get('annotation_revision')=='meaning-no-dst-state-v2'
                assert c.get('dst_slot_annotations_visible') is False
    assert len(started)<=LIMIT_CALLS and len(byid)<=LIMIT_PAIRS
    for c in started:
        assert not any(src.startswith('aihub') for src in c['source_counts'])
        for pid in c['item_ids']:
            p=byid[pid]
            assert all(not p[side]['source'].startswith('aihub') for side in ('existing','new'))
    for manifest in (g,d):
        for name,expected in manifest['hashes'].items():assert digest(PRIVATE/name)==expected,'ARTIFACT_HASH_CHANGED_'+name
    dst=sum(p['source'] in ('multiwoz','sgd','wos') and p['labels']['supersedes'] is True for p in train)
    other=sum(p['source'] in ('wildchat','coding','taskmaster') and p['labels']['supersedes'] is True for p in train)
    assert dst<=other,'DST_SUPERSEDES_SHARE_OVER_50_PERCENT'
    dst_eligible=sum(p['source'] in ('multiwoz','sgd','wos') and p['labels']['related'] for p in train)
    other_eligible=sum(p['source'] in ('wildchat','coding','taskmaster') and p['labels']['related'] for p in train)
    assert dst_eligible<=other_eligible,'DST_ALL_SUPERSEDES_EXAMPLES_SHARE_OVER_50_PERCENT'
    assert not (OUT/'weights').exists(),'UNEXPECTED_NEW_WEIGHTS_DIRECTORY'
    write(OUT/'validation.json',{'passed':True,'split_check':check,'gold_n':len(gold),'train_n':len(train),'selection_n':len(selection),
          'spotcheck_n':40,'unique_annotation_plan_n':len(byid),'started_calls':len(started),
          'aihub_external_calls':0,'token_recomputed_sample_n':min(80,len(allrows)),
          'dst_positive_train':dst,'non_dst_positive_train':other,'no_training_performed':True,
          'dst_eligible_train':dst_eligible,'non_dst_eligible_train':other_eligible,
          'weights_directory_created':(OUT/'weights').exists(),'raw_text_included':False,
          'scripts':{name:digest(HERE/name) for name in ('librarian_round5_data.py','librarian_round5_dst.py','librarian_round5_report.py','librarian_round5_verify.py','librarian_round5_language_check.py','librarian_round5_coding_diagnostic.py')}})
    print({'validation':'passed','gold':len(gold),'train':len(train),'selection':len(selection),'calls':len(started)},flush=True)


if __name__=='__main__':main()
