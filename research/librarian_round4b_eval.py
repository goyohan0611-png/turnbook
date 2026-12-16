"""Frozen historical three-tier inputs plus genuinely grouped source heldouts."""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from librarian_round4b_data import HERE,OUT,PRIVATE,PRIOR,LABELS,LANGS,read,rows
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_round4b_fit import WEIGHTS,checked_data
from librarian_round4_fit import macro_f1
import librarian_units_fit as fit


def recall_relatedness(records,scores):
    """Post-selection diagnostic; a threshold fitted on this split is an oracle."""
    entries=[(float(score),int(row['label']=='same_task')) for row,score in zip(records,scores)
             if row['label'] in ('same_task','unrelated')]
    assert all(math.isfinite(score) for score,_ in entries)
    positive=sum(label for _,label in entries);negative=len(entries)-positive
    value={'n':len(entries),'same_task_n':positive,'unrelated_n':negative,
        'positive_label':'same_task','score':'raw logits[0]; higher predicts same_task',
        'auc':None,'best_threshold_accuracy':None,'best_threshold':None,
        'majority_baseline':max(positive,negative)/len(entries) if entries else None,
        'threshold_fitted_on_evaluation_split':True,'used_for_training_or_selection':False}
    if not positive or not negative:return value
    groups={}
    for score,label in entries:
        cell=groups.setdefault(score,[0,0]);cell[label]+=1
    wins=0.;neg_below=0
    for score,(neg,pos) in sorted(groups.items()):
        wins+=pos*(neg_below+.5*neg);neg_below+=neg
    value['auc']=wins/(positive*negative)
    correct=negative;best=correct;threshold=math.nextafter(max(groups),math.inf)
    for score,(neg,pos) in sorted(groups.items(),reverse=True):
        correct+=pos-neg
        if correct>best:best,threshold=correct,score
    value.update(best_threshold_accuracy=best/len(entries),best_threshold=threshold)
    return value


def historical_f1(value):
    """Derive supported-class F1 from frozen counts without rerunning inference."""
    matrix=value['confusion']
    per_relation={}
    for label in LABELS:
        tp=matrix.get(label,{}).get(label,0)
        n=sum(matrix.get(label,{}).values())
        predicted=sum(row.get(label,0) for row in matrix.values())
        per_relation[label]={'n':n,'precision':tp/predicted if predicted else 0.,
            'recall':tp/n if n else None,'f1':2*tp/(n+predicted) if n else None}
    supported=[v['f1'] for v in per_relation.values() if v['n']]
    value['macro_f1']=sum(supported)/len(supported) if supported else 0.
    value['f1_per_relation']=per_relation


def evaluate(args):
    fit.require_gate()
    assert read(OUT/'train.json')['complete'],'ALL_SIX_CANDIDATES_MUST_FINISH_FIRST'
    assert read(OUT/'data-integrity.json')['passed']
    real_q,real_p=checked_data()
    # No old evaluation-only input is opened before the selection lock above.
    old_q,old_p=rows(PRIOR/'recall.jsonl'),rows(PRIOR/'save.jsonl')
    historical_sources={spec['id']:(spec.get('source','').replace('\\','/').rsplit('/',1)[0]
        if spec.get('source') else 'round3_generated') for spec in read(PRIOR/'protocol.json')['histories']}
    for record in old_q+old_p:
        record.setdefault('source',historical_sources.get(record['id'],'historical_source_unrecorded'))
    model=args.model
    path={'round2':HERE/'runs/librarian-model/round2-onnx/model.int8.onnx',
          'round3':PRIOR/'weights/onnx/model.int8.onnx',
          'round4b':WEIGHTS/'onnx/model.int8.onnx'}[model]
    output=OUT/f'evaluation-{model}.json'
    identity={'real_manifest_sha256':digest(OUT/'manifest.json'),
              'historical_manifest_sha256':digest(PRIOR/'manifest.json'),
              'historical_protocol_sha256':digest(PRIOR/'protocol.json'),
              'evaluation_script_sha256':digest(Path(__file__))}
    if output.exists():
        result=read(output)
        assert result['model_sha256']==digest(path)
        assert all(result.get(k)==v for k,v in identity.items()),'EVALUATION_DATA_OR_SCRIPT_CHANGED'
    else:
        result={'complete':False,'model':model,'model_sha256':digest(path),'splits':{},'top':10,'max_tokens':128}|identity
    engine=fit.Runtime(path)
    if model in ('round2','round3'):
        prior=read(PRIOR/f'evaluation-{model}.json')
        assert prior['model_sha256']==digest(path),'HISTORICAL_BASELINE_WEIGHT_CHANGED'
        frozen=read(PRIOR/'manifest.json')
        assert frozen['files']['recall']==digest(PRIOR/'recall.jsonl')
        assert frozen['files']['save']==digest(PRIOR/'save.jsonl')
        for split,value in prior['splits'].items():result['splits'].setdefault(split,value)
        for split in prior['splits']:
            for value in result['splits'][split].get('save',{}).values():
                if value.get('n') and 'macro_f1' not in value:historical_f1(value)
        result['historical_metrics_reused_sha256']=digest(PRIOR/f'evaluation-{model}.json')
        result['historical_f1_derived_from_frozen_confusion_counts']=True
        result['historical_metrics_reused_splits']=[s for s in prior['splits'] if s!='probe']
        result['probe_recomputed_with_frozen_weights_and_inputs_for_domain_language_breakdown']=True
    thresholds=read(PRIOR/'evaluation-round2.json')['save_thresholds']
    old_majority=Counter(p['label'] for p in old_p if p['split']=='train').most_common(1)[0][0]
    real_majority=Counter(p['label'] for p in real_p if p['split']=='train').most_common(1)[0][0]
    split_names=['train','dev','test','unseen','old_heldout','probe'] if model=='round4b' else ['probe']
    split_names+=['real_train','selection_dev','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout']
    for split in split_names:
        if split in result['splits'] and not (split=='probe' and not result['splits'][split].get('domain_language_breakdown')):
            continue
        historical=split in ('train','dev','test','unseen','old_heldout','probe')
        data_split='train' if split=='real_train' else split
        gs=[g for g in (old_q if historical else real_q) if g['split']==data_split]
        ps=[p for p in (old_p if historical else real_p) if p['split']==data_split]
        values=[]
        began=time.monotonic()
        for i,g in enumerate(gs):
            values.append(engine.predict([(c['first'],c['second']) for c in g['candidates']],batch=4)[:,0].tolist())
            if i%100==0:
                print(json.dumps({'model':model,'split':split,'recall_done':i,'of':len(gs)}),flush=True)
        if model=='round2' and ps:
            predicted=fit.baseline_predictions(fit.round2_relations(engine,ps),thresholds)
        elif ps:
            scores=engine.predict([(p['first'],p['second']) for p in ps],batch=4)
            predicted=[LABELS[int(v[1:].argmax())] for v in scores]
        else:
            predicted=[]
        majority=old_majority if historical else real_majority
        rm=fit.recall_metrics(gs,values)
        sm=fit.save_metrics(ps,predicted,majority)
        for tag,value in sm.items():
            indexes=[i for i,p in enumerate(ps) if tag=='all' or p['language']==tag or
                     (tag.startswith('domain:') and p.get('domain')==tag[7:])]
            value['macro_f1'],value['f1_per_relation']=macro_f1([ps[i] for i in indexes],[predicted[i] for i in indexes])
        def breakdown(tag,qix,pix):
            rm[tag]=fit.recall_metrics([gs[i] for i in qix],[values[i] for i in qix]).get('all',{})
            sr,sp=[ps[i] for i in pix],[predicted[i] for i in pix]
            sm[tag]=fit.save_metrics(sr,sp,majority).get('all',{})
            if sm[tag]:sm[tag]['macro_f1'],sm[tag]['f1_per_relation']=macro_f1(sr,sp)
        if not historical or model=='round4b':
            for source in sorted({r['source'] for r in gs+ps}):
                for lang in sorted({r['language'] for r in gs+ps if r['source']==source}):
                    tag='source:'+source+'/'+lang
                    breakdown(tag,[i for i,g in enumerate(gs) if g['source']==source and g['language']==lang],
                        [i for i,p in enumerate(ps) if p['source']==source and p['language']==lang])
        if split=='probe':
            for domain in sorted({r.get('domain') for r in gs+ps if r.get('domain')}):
                for lang in LANGS:
                    breakdown('domain:'+domain+'/'+lang,
                        [i for i,g in enumerate(gs) if g.get('domain')==domain and g['language']==lang],
                        [i for i,p in enumerate(ps) if p.get('domain')==domain and p['language']==lang])
        result['splits'][split]={'recall':rm,'save':sm,'seconds':time.monotonic()-began,
            'domain_language_breakdown':split=='probe'}
        if model=='round4b' and split in ('test','unseen','old_heldout','probe',
                'wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout'):
            tags={'all':list(range(len(ps)))}
            tags.update({lang:[i for i,p in enumerate(ps) if p['language']==lang] for lang in LANGS})
            tags.update({'source:'+source+'/'+lang:[i for i,p in enumerate(ps)
                         if p['source']==source and p['language']==lang]
                         for source in sorted({p['source'] for p in ps}) for lang in LANGS})
            tags.update({'domain:'+domain+'/'+lang:[i for i,p in enumerate(ps)
                         if p.get('domain')==domain and p['language']==lang]
                         for domain in sorted({p.get('domain') for p in ps if p.get('domain')}) for lang in LANGS})
            result.setdefault('relatedness_from_recall',{})[split]={tag:recall_relatedness(
                [ps[i] for i in indexes],[scores[i,0] for i in indexes]) for tag,indexes in tags.items()}
        write(output,result)
    result['complete']=True
    write(output,result)


def speed(args):
    assert read(OUT/'train.json')['complete']
    import psutil
    def host_load():
        memory=psutil.virtual_memory()
        return {'at':time.time(),'cpu_percent':psutil.cpu_percent(interval=1),
                'ram_available_bytes':memory.available,'ram_total_bytes':memory.total}
    before=host_load()
    model=args.model
    temporary=PRIVATE/('speed-'+model)
    temporary.mkdir(exist_ok=True)
    fit.OUT=temporary
    fit.WEIGHTS=WEIGHTS if model=='round4b' else PRIOR/'weights'
    # Exactly the old measurement procedure and inputs; separate process,
    # batch1, recall two threads, save one thread, same pacing and repeats.
    fit.verified_data=lambda:(rows(PRIOR/'recall.jsonl'),rows(PRIOR/'save.jsonl'))
    dispatch='round2' if model=='round2' else 'round3'
    fit.speed(SimpleNamespace(model=dispatch))
    source=temporary/f'speed-{dispatch}.json'
    value=read(source)
    value['model']=model
    value['host_load_observations']={'before':before,'after':host_load(),
        'all_models_retimed_sequentially_with_identical_inputs_and_procedure':True}
    write(OUT/f'speed-{model}.json',value)


if __name__=='__main__':
    lower()
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['evaluate','speed'])
    p.add_argument('--model',choices=['round2','round3','round4b'],default='round4b')
    args=p.parse_args()
    globals()[args.action](args)
