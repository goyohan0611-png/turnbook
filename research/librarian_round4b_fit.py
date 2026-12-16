"""Six CPU candidates, independent initialization comparisons, selection-only stopping.

No evaluation-only records are read until all six candidates are permanently
finished. Training marker ownership is checked on cleanup, including exceptions.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace

from librarian_round4b_data import HERE,ROOT,OUT,PRIVATE,PRIOR,PILOT,LABELS,LANGS,SEED,h,read,rows
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
import librarian_units_fit as fit
from librarian_round4_fit import macro_f1

WEIGHTS=OUT/'weights'
MARKER=ROOT/'.turnbook-handoff/training-running'


def save_resume(torch,path,value):
    temporary=path.with_suffix('.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


def load_resume(torch,path,expected):
    value=torch.load(path,map_location='cpu',weights_only=False)
    for key,wanted in expected.items():
        assert value['log'][key]==wanted,'RESUME_IDENTITY_CHANGED_'+key
    return value


def protocol():
    expected={'version':'round4b-20261110-v5-relation-recovery','seed':SEED,'max_tokens':128,'recall_top':10,
        'base':'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1','outputs':['recall_relevant',*LABELS],
        'initializations':['round3','original_base'],
        'candidates':{'head_only':{'freeze':12,'encoder_lr':0.,'head_lr':5e-6},
                      'top3':{'freeze':9,'encoder_lr':2e-6,'head_lr':5e-6},
                      'full':{'freeze':0,'encoder_lr':2e-5,'head_lr':2e-5}},
        'reference_round3_lr':2e-5,'epochs_max':3,'minimum_epochs_before_stop':1,
        'patience_checks_after_minimum':4,'checks_per_epoch':4,'min_delta':.002,
        'selection':'equal English/Korean mean of original selection recall@1 and four-relation save macro-F1 on source-group-disjoint real selection; missing-class F1=0 and support disclosed',
        'selection_sources':['oasst2','aihub_daily','aihub_tech','taskmaster','coding','wildchat'],'selection_english_korean_weights':[.5,.5],
        'selection_korean_strata':'pool native Korean and Korean+English into one Korean selection component; report strata separately',
        'head_only_dev_acceleration':'cache frozen encoder CLS features; assert original-head logits parity before reuse',
        'initialization_dev_reuse':'same immutable source weights and identical complete classifier fingerprint across candidates',
        'eval_only':['old dev','old test','unseen','old_heldout','probe','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout'],
        'batch':4,'threads':2,'priority':'BelowNormal','max_examples_per_epoch':16000,
        'balanced_save_relations':True,'source_balance':'least exposed eligible source within supported language/relation',
        'sampling_language_targets':{'English':.5,'Korean':.375,'Korean with English technical terms':.125},
        'max_uses_per_row_per_epoch':3,
        'desired_save_source_weights':{'aihub_daily':.2,'aihub_tech':.2,'taskmaster':.2,'wildchat':.1,'coding':.2,'round3_synthetic':.1},
        'source_weights_are_soft':'hard combined 30% synthetic cap; source targets cannot block a feasible balanced batch',
        'total_synthetic_save_exposure_cap':.3,
        'builder_sha256':digest(HERE/'librarian_units.py'),'preparation_sha256':digest(HERE/'librarian_round4b_data.py'),
        'pilot_findings_fixed':{'header_files_before_dates':True,'utterance_ends_preserved':True,
                               'full_epoch_minimum_before_early_stopping':True,'both_inits_actually_trained':True},
        'published':False,'raw_text_in_git':False}
    expected['selection_coverage_sha256']=digest(OUT/'relation-coverage.json')
    expected['relation_mining_sha256']=digest(OUT/'relation-mining.json')
    expected['selection_group_topup_sha256']=digest(OUT/'selection-group-topup.json')
    expected['selection_dev_target_per_language_relation']=50
    expected['checkpoint_resume']='atomic model+optimizer+torch RNG+epoch/step+counts+loss+authoritative log snapshot; immutable selected model paths; reject changed data/protocol/script'
    amendment_path=OUT/'resource-amendment.json'
    if amendment_path.exists():
        amendment=read(amendment_path)
        assert amendment['complete'] and amendment['current_candidate_restarted'] is False
        assert amendment['batch_after']==amendment['effective_batch_after']==4
        expected.update(resource_amendment_sha256=digest(amendment_path),
            threads_by_initialization={'round3':2,'original_base':amendment['physical_cores']},
            resource_policy='user-authorized physical cores from original_base onward; batch and effective batch remain 4')
    path=OUT/'protocol.json'
    if path.exists():
        assert read(path)==expected,'FROZEN_PROTOCOL_MISMATCH'
    else:
        write(path,expected)
    return expected


def checked_data():
    m=read(OUT/'manifest.json')
    assert m['complete'] and read(OUT/'audit.json')['complete']
    assert m['audit_sha256']==digest(OUT/'audit.json')
    assert m['candidate_manifest_sha256']==digest(OUT/'structural-candidates.json')
    assert m['unit_builder_sha256']==digest(HERE/'librarian_units.py')
    assert m['preparation_script_sha256']==digest(HERE/'librarian_round4b_data.py')
    replay=read(OUT/'replay-audit.json')
    assert replay['complete'] and m['replay_audit_sha256']==digest(OUT/'replay-audit.json')
    assert replay['preparation_script_sha256']==digest(HERE/'librarian_round4b_data.py')
    assert replay['script_sha256']==digest(HERE/'librarian_round4b_replay_audit.py')
    for name in ('units','save','recall'):
        assert replay['original_files_sha256'][name]==digest(PRIOR/(name+'.jsonl'))
    for name in ('save','recall'):
        assert replay['files'][name]==digest(PRIVATE/('replay-'+name+'.jsonl'))
    for name in ('units','save','recall'):
        assert m['files'][name]==digest(PRIVATE/(name+'.jsonl'))
    return rows(PRIVATE/'recall.jsonl'),rows(PRIVATE/'save.jsonl')


def dev_predict(net,pairs,tok,torch,key):
    if not getattr(net,'_librarian_cache_dev',False):
        values=[]
        for at in range(0,len(pairs),400):
            values.extend(fit.torch_predict(net,pairs[at:at+400],tok,torch))
            write(OUT/'training-progress.json',{'stage':'selection_dev','candidate':getattr(net,'_librarian_trial_key','initial'),
                'part':key,'done':min(at+400,len(pairs)),'total':len(pairs),'at':time.time()})
        return values
    assert all(not p.requires_grad for p in net.roberta.parameters()),'ENCODER_NOT_FROZEN_FOR_CACHE'
    net.eval()
    identity=h(json.dumps(pairs,ensure_ascii=False))
    cache=getattr(net,'_librarian_dev_features',{})
    if key not in cache:
        features=[]
        difference=0.
        with torch.no_grad():
            for at in range(0,len(pairs),4):
                enc=fit.batch_tensors(pairs[at:at+4],tok,torch)
                cls=net.roberta(**enc).last_hidden_state[:,:1,:].detach().clone()
                if at==0:
                    expected=net(**enc).logits
                    observed=net.classifier(cls)
                    difference=float((expected-observed).abs().max())
                    assert torch.allclose(expected,observed,rtol=1e-5,atol=1e-5),'FROZEN_DEV_CACHE_PARITY_FAILED'
                features.append(cls)
                if at%400==0:
                    write(OUT/'training-progress.json',{'stage':'frozen_encoder_dev_features',
                        'candidate':getattr(net,'_librarian_trial_key','initial'),'part':key,
                        'done':min(at+4,len(pairs)),'total':len(pairs),'at':time.time()})
        cache[key]=(identity,torch.cat(features) if features else None)
        net._librarian_dev_features=cache
        checks=getattr(net,'_librarian_dev_cache_parity',{})
        checks[key]={'pairs':len(pairs),'first_batch_max_abs_logits_difference':difference}
        net._librarian_dev_cache_parity=checks
    assert cache[key][0]==identity,'DEV_CACHE_INPUT_CHANGED'
    features=cache[key][1]
    if features is None:
        return []
    values=[]
    with torch.no_grad():
        for at in range(0,len(pairs),4):
            values.extend(net.classifier(features[at:at+4]).tolist())
    return values


def selection(net,qs,ps,tok,torch):
    qs=[g for g in qs if g['split']=='selection_dev']
    ps=[p for p in ps if p['split']=='selection_dev']
    assert all(p['source'] in ('oasst2','aihub_daily','aihub_tech','taskmaster','coding','wildchat') for p in qs+ps)
    def all_four_f1(records,predictions):
        _,per=macro_f1(records,predictions)
        return statistics.mean(per[label]['f1'] or 0. for label in LABELS),per
    values=dev_predict(net,[(p['first'],p['second']) for p in ps],tok,torch,'save')
    preds=[LABELS[max(range(4),key=lambda j:v[j+1])] for v in values]
    flat=dev_predict(net,[(c['first'],c['second']) for g in qs for c in g['candidates']],tok,torch,'recall')
    qvalues=[]
    at=0
    for g in qs:
        qvalues.append([v[0] for v in flat[at:at+len(g['candidates'])]])
        at+=len(g['candidates'])
    langs={}
    for lang in LANGS:
        ix=[i for i,p in enumerate(ps) if p['language']==lang]
        qix=[i for i,q in enumerate(qs) if q['language']==lang]
        parts=[]
        entry={'save_n':len(ix),'recall_n':len(qix)}
        if ix:
            f1,per=all_four_f1([ps[i] for i in ix],[preds[i] for i in ix])
            entry.update(macro_f1=f1,per_relation=per)
            parts.append(f1)
        if qix:
            rm=fit.recall_metrics([qs[i] for i in qix],[qvalues[i] for i in qix])
            entry['recall']=rm['all']
            parts.append(rm['all']['@1'])
        entry['score']=statistics.mean(parts) if parts else None
        langs[lang]=entry
    assert langs['English']['score'] is not None,'EN_SELECTION_EMPTY'
    ko_ix=[i for i,p in enumerate(ps) if p['language']!=LANGS[0]]
    ko_qix=[i for i,q in enumerate(qs) if q['language']!=LANGS[0]]
    ko_parts=[]
    if ko_ix:
        ko_parts.append(all_four_f1([ps[i] for i in ko_ix],[preds[i] for i in ko_ix])[0])
    if ko_qix:
        ko_parts.append(fit.recall_metrics([qs[i] for i in ko_qix],[qvalues[i] for i in ko_qix])['all']['@1'])
    assert ko_parts,'KO_SELECTION_EMPTY'
    ko_score=statistics.mean(ko_parts)
    result={'selection_score':.5*langs['English']['score']+.5*ko_score,
            'english_score':langs['English']['score'],'korean_score':ko_score,'by_language':langs,
            'frozen_encoder_cache_parity':getattr(net,'_librarian_dev_cache_parity',{})}
    result['selection_relation_support']={lang:{label:sum(p['label']==label and
        ('English' if p['language']=='English' else 'Korean')==lang for p in ps) for label in LABELS}
        for lang in ('English','Korean')}
    write(OUT/'training-progress.json',{'stage':'selection_dev_complete','candidate':getattr(net,'_librarian_trial_key','initial'),
        'selection_score':result['selection_score'],'at':time.time()})
    return result


def training_rows(qs,ps):
    # Filter old synthetic train by its existing split only. No old evaluation
    # source is used for data acquisition, preparation, or model selection.
    synthetic_q=rows(PRIVATE/'replay-recall.jsonl')
    synthetic_p=rows(PRIVATE/'replay-save.jsonl')
    assert read(OUT/'replay-audit.json')['complete']
    assert all(p['split']=='train' and p['source']=='round3_synthetic' and p['synthetic'] for p in synthetic_q+synthetic_p)
    data=[]
    for g in [q for q in qs if q['split']=='train']+synthetic_q:
        pos=[c for c in g['candidates'] if c['label']]
        neg=[c for c in g['candidates'] if not c['label']]
        chosen=pos+neg[:max(2,len(pos))]
        for c in chosen:
            data.append({k:g[k] for k in ('source','language','synthetic')}|
                        {'id':g['qid']+':'+c['unit_id'],'task':'recall','target':c['label'],'first':c['first'],'second':c['second']})
    for p in [p for p in ps if p['split']=='train']+synthetic_p:
        data.append({k:p[k] for k in ('source','language','synthetic')}|
                    {'id':p['pair_id'],'task':'save','target':LABELS.index(p['label']),'first':p['first'],'second':p['second']})
    # Independent source IDs can contain the same prepared pair, especially
    # several coding trajectories for one issue. Limit actual input reuse,
    # rather than letting different IDs bypass the 3x exposure cap.
    buckets=defaultdict(list)
    for row in data:
        identity=h(row['task']+'\0'+row['first']+'\0'+row['second'])
        buckets[identity].append(row)
    kept=[]
    conflicts=0
    for identity,seq in buckets.items():
        if len({r['target'] for r in seq})>1:
            conflicts+=len(seq);continue
        row=min(seq,key=lambda r:(r['synthetic'],r['source'],r['id'])).copy()
        row['provenance_id']=row['id'];row['id']=identity;kept.append(row)
    write(OUT/'training-input-dedup.json',{'original_rows':len(data),'unique_unambiguous_rows':len(kept),
        'conflicting_input_rows_removed':conflicts,'identity':'task + exact prepared first/second text SHA256',
        'unique_counts_by_task_source_language_target':dict(Counter('/'.join(str(r[k]) for k in ('task','source','language','target')) for r in kept)),
        'real_source_save_unique_by_relation':{label:sum(r['task']=='save' and r['target']==i and r['source']!='round3_synthetic' for r in kept) for i,label in enumerate(LABELS)},
        'max_uses_per_identity_per_epoch':3})
    return kept


def balanced_epoch(data,settings,epoch):
    rng=random.Random(SEED+epoch)
    pool=defaultdict(list)
    for r in data:
        pool[(r['task'],r['target'],r['language'],r['source'])].append(r)
    # Exact per-relation balance limited by real supported examples plus the
    # combined synthetic allowance. No unsupported source/relation is invented.
    supported=Counter(r['target'] for r in data if r['task']=='save')
    assert len(supported)==4,'TRAIN_RELATION_SUPPORT_REQUIRED'
    # The 30% synthetic allowance can legitimately fill rare relations. A
    # minimum over REAL counts alone threw away that allowed capacity and
    # reproduced the pilot's tiny effective epoch. Start with the full budget;
    # truncate only when actual per-row and synthetic/source caps are exhausted.
    save_n=min(settings['max_examples_per_epoch']//2,
               min(supported.values())*settings['max_uses_per_row_per_epoch']*4)
    save_n=max(8,(save_n//8)*8)
    target=save_n*2
    usage=Counter()
    sources=Counter()
    langs=Counter()
    synthetic=Counter()
    output=[]
    for batch in range(target//4):
        task='save' if batch%2==1 else 'recall'
        for j in range(4):
            label=j if task=='save' else j%2
            seen=sum(sources[(task,s)] for s in {k[3] for k in pool if k[0]==task})
            eligible=[]
            for key,seq in pool.items():
                t,l,lang,source=key
                if (t,l)!=(task,label):
                    continue
                syn=source in ('coding','round3_synthetic')
                if task=='save':
                    # Enforce the hard combined cap at the completed batch,
                    # rather than banning a legitimate 1-synthetic/3-real first
                    # batch just because its synthetic row happens to be first.
                    horizon=seen+(4-j)
                    if syn and synthetic[task]+1>.3*horizon:
                        continue
                avail=[r for r in seq if usage[r['id']]<settings['max_uses_per_row_per_epoch']]
                if avail:
                    eligible.append((key,avail))
            if not eligible:
                # Truncate at a completed pair of task batches and disclose
                # capacity; never silently break class or synthetic constraints.
                keep=(len(output)//8)*8
                return output[:keep]
            weights=settings['sampling_language_targets']
            source_weights=settings.get('desired_save_source_weights',{}) if task=='save' else {}
            key,seq=min(eligible,key=lambda item:(
                sources[(task,item[0][3])]/source_weights.get(item[0][3],1.),
                langs[(task,item[0][2])]/weights[item[0][2]],
                rng.random()))
            row=rng.choice(seq)
            output.append(row)
            usage[row['id']]+=1
            sources[(task,row['source'])]+=1
            langs[(task,row['language'])]+=1
            synthetic[task]+=int(row['synthetic'])
        if task=='save':
            count=sum(sources[(task,s)] for s in {k[3] for k in pool if k[0]==task})
            assert synthetic[task]<=.3*count,'SYNTHETIC_SAVE_CAP_EXCEEDED'
    return output


def train(args):
    permit=read(OUT/'training-data-ready.json')
    assert permit['manifest_sha256']==digest(OUT/'manifest.json'),'FINAL_DATA_MANIFEST_NOT_FROZEN'
    assert permit['training_script_sha256']==digest(Path(__file__)),'TRAINING_SCRIPT_CHANGED_AFTER_DATA_FREEZE'
    assert read(OUT/'aihub-fact-evidence.json')['passed']
    assert read(OUT/'raw-ip-lineage-check.json')['passed'],'RAW_IP_LINEAGE_REQUIRED_BEFORE_TRAINING'
    settings=protocol()
    fit.require_gate()
    qs,ps=checked_data()
    try:
        resumed=read(OUT/'train.json') if (OUT/'train.json').exists() else None
    except (ValueError,OSError):
        assert args.resume,'TRAIN_LOG_INVALID_REQUIRES_EXPLICIT_RESUME'
        resumed=None
    if args.resume:assert (WEIGHTS/'resume.pt').exists(),'NO_RESUME_CHECKPOINT'
    if resumed:
        assert args.resume,'EXISTING_TRAINING_RUN_REQUIRES_EXPLICIT_RESUME'
        assert not resumed['complete'],'TRAINING_ALREADY_COMPLETE'
        assert resumed['manifest_sha256']==digest(OUT/'manifest.json') and resumed['protocol_sha256']==digest(OUT/'protocol.json')
        assert resumed['script_sha256']==digest(Path(__file__)),'RESUME_SCRIPT_CHANGED'
    data=training_rows(qs,ps)
    planned=[balanced_epoch(data,settings,e) for e in range(settings['epochs_max'])]
    assert all(len(p)>=32 for p in planned),'INSUFFICIENT_BALANCED_TRAINING_CAPACITY'
    preflight={'complete':True,'data_manifest_sha256':digest(OUT/'manifest.json'),'epochs':[],
               'round3_replay_pool_rows_by_language_task':dict(Counter(r['language']+'/'+r['task'] for r in data if r['source']=='round3_synthetic')),
               'round3_train_recall_sha256':digest(PRIOR/'recall.jsonl'),'round3_train_save_sha256':digest(PRIOR/'save.jsonl')}
    preflight['audited_replay_files_sha256']=read(OUT/'replay-audit.json')['files']
    for epoch,seq in enumerate(planned):
        saves=[r for r in seq if r['task']=='save']
        assert len({Counter(r['target'] for r in saves)[i] for i in range(4)})==1
        assert sum(r['synthetic'] for r in saves)<=.3*len(saves)
        preflight['epochs'].append({'epoch':epoch+1,'n':len(seq),'counts':dict(Counter(
            '/'.join(str(r[k]) for k in ('task','source','language','target')) for r in seq)),
            'synthetic_save_fraction':sum(r['synthetic'] for r in saves)/len(saves)})
        usage=Counter(r['id'] for r in seq)
        assert max(usage.values())<=3,'UNIQUE_PAIR_REPEAT_CAP_EXCEEDED'
        preflight['epochs'][-1].update(max_uses_per_unique_row=max(usage.values()),unique_rows=len(usage))
    write(OUT/'sampling-preflight.json',preflight)
    import torch
    from transformers import AutoModelForSequenceClassification
    from huggingface_hub import try_to_load_from_cache
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tok=fit.tokenizer()
    tok.enable_truncation(128)
    base_weight=try_to_load_from_cache(settings['base'],'model.safetensors')
    assert isinstance(base_weight,str) and Path(base_weight).exists(),'ORIGINAL_BASE_NOT_CACHED'
    init_paths={'original_base':Path(base_weight).parent,
                'round3':PRIOR/'weights'/f"epoch-{read(PRIOR/'train.json')['selected_epoch']}"}
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    log={'complete':False,'started_at':time.time(),'protocol_sha256':digest(OUT/'protocol.json'),
         'manifest_sha256':digest(OUT/'manifest.json'),'script_sha256':digest(Path(__file__)),
         'initializations':{},'initialization_head_fingerprints':{},'candidates':{},'best_dev_score':-1.,'batch':4,'threads':2,
         'versions':{p:__import__('importlib.metadata',fromlist=['version']).version(p)
                     for p in ('torch','transformers','sentencepiece','onnxruntime')}}
    log['initialization_weights_sha256']={name:digest(path/'model.safetensors') for name,path in init_paths.items()}
    restored=None
    if args.resume:
        restored=load_resume(torch,WEIGHTS/'resume.pt',{k:log[k] for k in
            ('manifest_sha256','protocol_sha256','script_sha256','initialization_weights_sha256')})
        log=restored['log']
        log.setdefault('resume_events',[]).append({'at':time.time(),'candidate':restored['key'],
            'epoch':restored['epoch'],'next_step':restored['next_step'],'authoritative_checkpoint_log_restored':True,
            'completed_candidate_boundary_only':bool(restored.get('boundary_only'))})
        if restored.get('boundary_only'):
            assert all(s.get('complete') for s in log['candidates'].values()),'BOUNDARY_HAS_UNFINISHED_TRIAL'
            assert restored['key'] not in log['candidates'],'BOUNDARY_NEXT_TRIAL_ALREADY_PRESENT'
            restored=None
        write(OUT/'train.json',log)
    def save_selected(net,checkpoint):
        # Each accepted selection has its own immutable model directory. A
        # crash while saving a better model cannot overwrite the prior best.
        path=WEIGHTS/('selected-'+h(checkpoint)[:16])
        net.save_pretrained(path)
        return path.name
    def load(init):
        print(json.dumps({'training_phase':'load_initialization','initialization':init}),flush=True)
        torch.manual_seed(SEED)
        net=AutoModelForSequenceClassification.from_pretrained(init_paths[init],local_files_only=True)
        if net.classifier.out_proj.out_features!=5:
            original=net.classifier.out_proj
            head=torch.nn.Linear(original.in_features,5)
            torch.nn.init.normal_(head.weight,std=.02)
            torch.nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.weight[0].copy_(original.weight[0])
                head.bias[0].copy_(original.bias[0])
            net.classifier.out_proj=head
            net.num_labels=net.config.num_labels=5
            net.config.id2label={0:'recall_relevant',**{i+1:l for i,l in enumerate(LABELS)}}
            net.config.label2id={v:k for k,v in net.config.id2label.items()}
            net.config.problem_type=None
        return net
    with MARKER.open('x',encoding='utf-8') as f:
        json.dump({'owner':'librarian-round4b-20261110','pid':os.getpid(),'at':time.time()},f)
    try:
        for init in settings['initializations']:
            for candidate,config in settings['candidates'].items():
                key=init+'/'+candidate
                previous=log['candidates'].get(key)
                if previous and previous.get('complete'):continue
                trial_threads=settings.get('threads_by_initialization',{}).get(init,settings['threads'])
                torch.set_num_threads(trial_threads)
                log['threads_by_initialization']=settings.get('threads_by_initialization',{'round3':2,'original_base':2})
                net=load(init)
                net._librarian_trial_key=init+'/'+candidate
                if config['freeze']==12:
                    for p in net.roberta.parameters():
                        p.requires_grad_(False)
                    net._librarian_cache_dev=True
                print(json.dumps({'training_phase':'initial_selection','initialization':init,'candidate':candidate}),flush=True)
                fingerprint=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.classifier.parameters())).hexdigest()
                if init in log['initializations']:
                    assert log['initialization_head_fingerprints'][init]==fingerprint,'INITIAL_CLASSIFIER_CHANGED'
                    initial=log['initializations'][init]
                else:
                    initial=selection(net,qs,ps,tok,torch)
                    log['initialization_head_fingerprints'][init]=fingerprint
                print(json.dumps({'training_phase':'initial_selection_done','initialization':init,'candidate':candidate,
                                  'selection_score':initial['selection_score']}),flush=True)
                log['initializations'][init]=initial
                state=previous or {'initial_dev':initial,'config':config,'checks':[],'actual_counts':{}}
                state.update(threads=trial_threads,batch=4,effective_batch=4,training_script_sha256=digest(Path(__file__)))
                log['candidates'][key]=state
                if initial['selection_score']>log['best_dev_score']:
                    selected_path=save_selected(net,key+'/initial')
                    log.update(selected_epoch=key+'/initial',selected_initialization=init,
                               best_dev_score=initial['selection_score'],selected_actual_counts={},selected_model_path=selected_path)
                freeze=config['freeze']
                if freeze:
                    for p in net.roberta.embeddings.parameters():
                        p.requires_grad_(False)
                    for layer in net.roberta.encoder.layer[:freeze]:
                        for p in layer.parameters():
                            p.requires_grad_(False)
                enc=[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('classifier.')]
                head=[p for n,p in net.named_parameters() if p.requires_grad and n.startswith('classifier.')]
                groups=[{'params':head,'lr':config['head_lr']}]
                if enc:
                    groups.append({'params':enc,'lr':config['encoder_lr']})
                opt=torch.optim.AdamW(groups,weight_decay=.01,fused=True)
                best=initial['selection_score']
                stale=0
                counts=Counter()
                unique_rows=set()
                resume_epoch,resume_step=0,0
                resume_loss,resume_elapsed=0.,0.
                checkpoint_path=WEIGHTS/'resume.pt'
                if previous:
                    assert restored is not None,'MISSING_AUTHORITATIVE_CHECKPOINT'
                    saved=restored
                    assert saved['key']==key and saved['manifest_sha256']==log['manifest_sha256']
                    net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
                    torch.set_rng_state(saved['torch_rng'])
                    resume_epoch,resume_step=saved['epoch'],saved['next_step']
                    best,stale=saved['best'],saved['stale']
                    counts=Counter(saved['counts']);unique_rows=set(saved['unique_rows'])
                    resume_loss,resume_elapsed=saved['loss_sum'],saved['epoch_elapsed']
                    restored=None
                    del saved
                logits=loss=None
                for epoch,seq in enumerate(planned):
                    if epoch<resume_epoch:continue
                    steps=len(seq)//4
                    interval=max(1,math.ceil(steps/4))
                    began=time.monotonic()-(resume_elapsed if epoch==resume_epoch else 0.)
                    loss_sum=resume_loss if epoch==resume_epoch else 0.
                    for step in range(resume_step if epoch==resume_epoch else 0,steps):
                        net.train()
                        part=seq[step*4:step*4+4]
                        logits=net(**fit.batch_tensors([(r['first'],r['second']) for r in part],tok,torch)).logits
                        target=torch.tensor([r['target'] for r in part])
                        loss=(torch.nn.functional.cross_entropy(logits[:,1:],target) if part[0]['task']=='save' else
                              torch.nn.functional.binary_cross_entropy_with_logits(logits[:,0],target.float()))
                        assert torch.isfinite(loss).item(),'NONFINITE_TRAINING_LOSS'
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.)
                        opt.step()
                        counts.update('/'.join(str(r[k]) for k in ('task','source','language','target')) for r in part)
                        unique_rows.update(r['id'] for r in part)
                        loss_sum+=float(loss.detach())
                        if step%100==0:
                            import psutil
                            resource={'stage':'training','candidate':key,'epoch':epoch+1,'step':step,'of':steps,
                                'mean_loss':loss_sum/(step+1),'seconds':time.monotonic()-began,
                                'resident_bytes':psutil.Process().memory_info().rss,'threads':torch.get_num_threads(),
                                'priority':int(psutil.Process().nice()),'batch':len(part),'at':time.time()}
                            resource.update(effective_batch=4,gradient_accumulation_steps=1,
                                physical_cores=psutil.cpu_count(logical=False))
                            log.setdefault('resource_samples',[]).append(resource)
                            write(OUT/'training-resource.json',{'samples':log['resource_samples'],
                                'resource_amendments':log.get('resource_amendments',[])})
                            write(OUT/'training-progress.json',resource)
                            print(json.dumps(resource),flush=True)
                        if (step+1)%interval==0 or step+1==steps:
                            result=selection(net,qs,ps,tok,torch)
                            checkpoint=key+f'/epoch{epoch+1}-step{step+1}'
                            state['checks'].append({'checkpoint':checkpoint,'dev':result,
                                                   'epoch_fraction':epoch+(step+1)/steps})
                            if result['selection_score']>best+settings['min_delta']:
                                best=result['selection_score']
                                stale=0
                            elif epoch+(step+1)/steps>=settings['minimum_epochs_before_stop']:
                                stale+=1
                            if result['selection_score']>log['best_dev_score']+settings['min_delta']:
                                selected_path=save_selected(net,checkpoint)
                                log.update(selected_epoch=checkpoint,selected_initialization=init,
                                           best_dev_score=result['selection_score'],selected_actual_counts=dict(counts),
                                           selected_unique_training_rows=len(unique_rows),selected_model_path=selected_path)
                            state['actual_counts']=dict(counts)
                            state['unique_training_rows']=len(unique_rows)
                            save_resume(torch,checkpoint_path,{'key':key,'manifest_sha256':log['manifest_sha256'],
                                'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),
                                'epoch':epoch,'next_step':step+1,'best':best,'stale':stale,
                                'counts':dict(counts),'unique_rows':sorted(unique_rows),'loss_sum':loss_sum,
                                'epoch_elapsed':time.monotonic()-began,'log':log})
                            write(OUT/'train.json',log)
                            if stale>=settings['patience_checks_after_minimum']:
                                state['early_stopped']=True
                                break
                    if stale>=settings['patience_checks_after_minimum']:
                        break
                if stale>=settings['patience_checks_after_minimum']:state['early_stopped']=True
                state['complete']=True
                write(OUT/'train.json',log)
                # Release the last autograd graph and parameter-group lists as
                # well as the module; otherwise a full candidate's parameters
                # and gradients survive into the next model's initial dev pass.
                del opt,net,groups,enc,head,logits,loss
                gc.collect()
        log.update(complete=True,finished_at=time.time())
        write(OUT/'train.json',log)
    finally:
        if MARKER.exists() and read(MARKER).get('pid')==os.getpid():
            MARKER.unlink()


def export(args):
    fit.require_gate()
    qs,ps=checked_data()
    assert read(OUT/'train.json')['complete']
    assert read(OUT/'train.json')['manifest_sha256']==digest(OUT/'manifest.json')
    # Existing exporter selects epoch-{selected_epoch}; use a private alias for
    # its source path without mutating the frozen actual training report.
    fit.OUT,fit.WEIGHTS=OUT,WEIGHTS
    # Export directly below: same opset, quantization and runtime as round3.
    import torch
    import numpy as np
    import shutil
    from transformers import AutoModelForSequenceClassification
    from onnxruntime.quantization import QuantType,quantize_dynamic
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    selected=(WEIGHTS/read(OUT/'train.json')['selected_model_path']).resolve()
    assert selected.is_relative_to(WEIGHTS.resolve())
    net=AutoModelForSequenceClassification.from_pretrained(selected,local_files_only=True,attn_implementation='eager').eval()
    tok=fit.tokenizer()
    tok.enable_truncation(128)
    examples=[(c['first'],c['second']) for g in qs if g['split']=='selection_dev' for c in g['candidates']][:2]
    examples += [(p['first'],p['second']) for p in ps if p['split']=='selection_dev'][:2]
    enc=fit.batch_tensors(examples,tok,torch)
    with torch.no_grad():
        reference=net(**enc).logits.numpy()
    folder=WEIGHTS/'onnx'
    folder.mkdir(exist_ok=True)
    torch.onnx.export(net,tuple(enc.values()),str(folder/'model.onnx'),input_names=list(enc),output_names=['logits'],
        opset_version=17,dynamic_axes={**{k:{0:'batch',1:'tokens'} for k in enc},'logits':{0:'batch'}},dynamo=False)
    del net,enc
    gc.collect()
    quantize_dynamic(str(folder/'model.onnx'),str(folder/'model.int8.onnx'),weight_type=QuantType.QInt8)
    sp=HERE/'runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model'
    shutil.copyfile(sp,folder/sp.name)
    report={'complete':True,'selected_epoch':read(OUT/'train.json')['selected_epoch'],'model_path':str((folder/'model.int8.onnx').relative_to(ROOT)),
        'sentencepiece_path':str((folder/sp.name).relative_to(ROOT)),'model_sha256':digest(folder/'model.int8.onnx'),
        'model_bytes':(folder/'model.int8.onnx').stat().st_size,'sentencepiece_sha256':digest(sp),
        'max_tokens':128,'outputs':['recall_relevant',*LABELS],'published':False,'parity':{}}
    report.update(preparation=read(OUT/'structural-candidates.json')['preparation'],
        preparation_script_sha256=digest(HERE/'librarian_round4b_data.py'),
        manifest_sha256=digest(OUT/'manifest.json'),train_log_sha256=digest(OUT/'train.json'),
        prepared_tokens={'recall_unit':96,'save_each_unit':62},recall_top=10)
    for name in ('model.onnx','model.int8.onnx'):
        engine=fit.Runtime(folder/name)
        val=engine.predict(examples,batch=4)
        assert val.shape==reference.shape
        if name=='model.onnx':
            assert np.allclose(val,reference,rtol=1e-4,atol=1e-3)
        report['parity'][name]={'max_abs_logits_difference':float(np.max(np.abs(val-reference))),
            'save_argmax_equal':bool(np.array_equal(val[:,1:].argmax(1),reference[:,1:].argmax(1)))}
        del engine
        gc.collect()
    write(OUT/'export.json',report)


if __name__=='__main__':
    lower()
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['protocol','train','export'])
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    globals()[args.action](args)
