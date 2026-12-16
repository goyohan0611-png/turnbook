"""Round4, unchanged exchange representation and five-output model contract.

Selection uses ONLY new OASST2 source dev. Existing round3 evaluation files are
read only after checkpoint selection. CPU 2 threads, batch4, BelowNormal, <=2 epochs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace

import librarian_units_fit as fit
from librarian_round4_data import HERE, ROOT, OUT, write, digest, lower_priority
from librarian_round4_labels import PRIVATE, LABELS, read, rows

PRIOR = HERE / 'runs/librarian-units-round3-20261109'
WEIGHTS = OUT / 'weights'
MARKER = ROOT / '.turnbook-handoff/training-running'


def protocol():
    path = OUT / 'protocol.json'
    expected = {'version': 'round4-20261110-v1', 'seed': 91110,
        'base': 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1',
        'builder_sha256': digest(HERE/'librarian_units.py'), 'max_tokens': 128,
        'five_outputs': ['recall_relevant', *LABELS], 'recall_top': 10,
        'selection_source': 'OpenAssistant/oasst2 only; old dev/test/unseen/old_heldout/probe excluded',
        'initialization_candidates': ['original-base-with-random-save-rows', 'round3-selected-checkpoint'],
        'selection_score': 'mean(OASST recall@1 where supported, OASST supported-class macro-F1)',
        'candidates': {'head_only': {'frozen_encoder_layers': 12, 'encoder_lr': 0.0, 'head_lr': 5e-6},
                       'top3': {'frozen_encoder_layers': 9, 'encoder_lr': 2e-6, 'head_lr': 5e-6},
                       'head_ref_lr': {'frozen_encoder_layers':12,'encoder_lr':0.0,'head_lr':2e-5}},
        'reference_round3_lr': 2e-5, 'epochs_max_per_candidate': 2,
        'batch': 4, 'threads': 2, 'priority': 'BelowNormal',
        'checkpoints_per_epoch': 4, 'patience_checks': 2, 'min_delta': 0.002,
        'tie_break': 'earlier checkpoint, then head_only',
        'sampling': 'equal task exposure; source and EN-vs-KO balanced; inverse class frequency within source-language; no missing classes invented',
        'save_source_weights': {'wildchat': .8, 'chronicles': .05, 'empathetic_ko': .05, 'synthetic': .1},
        'recall_source_weights': {'wildchat': .7, 'chronicles': .05, 'synthetic': .25},
        'max_train_examples_per_epoch': 4000, 'call_limit': 500,
        'raw_or_derived_conversation_text_in_git': False, 'published': False}
    if path.exists():
        assert read(path) == expected, 'PROTOCOL_CHANGED_CREATE_NEW_RUN'
    else:
        write(path, expected)
    return expected


def checked_data():
    manifest = read(OUT/'manifest.json')
    assert manifest['complete']
    assert manifest['builder_sha256']==digest(HERE/'librarian_units.py')
    assert manifest['tokenizer_code_sha256']==digest(HERE/'librarian_compact_tokenizer.py')
    assert manifest['sentencepiece_sha256']==digest(HERE/'runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model')
    for name in ('recall', 'save'):
        assert manifest['files'][name] == digest(PRIVATE/(name+'.jsonl'))
    return rows(PRIVATE/'recall.jsonl'), rows(PRIVATE/'save.jsonl')


def macro_f1(records, predictions):
    result = {}
    for label in LABELS:
        tp = sum(r['label'] == label and p == label for r, p in zip(records, predictions))
        fp = sum(r['label'] != label and p == label for r, p in zip(records, predictions))
        fn = sum(r['label'] == label and p != label for r, p in zip(records, predictions))
        n = sum(r['label'] == label for r in records)
        result[label] = {'n': n, 'precision': tp/(tp+fp) if tp+fp else 0.,
                         'recall': tp/n if n else None, 'f1': 2*tp/(2*tp+fp+fn) if n else None}
    supported = [v['f1'] for v in result.values() if v['n']]
    return statistics.mean(supported) if supported else 0., result


def dev(net, recall, saves, tok, torch):
    groups = [g for g in recall if g['split'] == 'selection_dev']
    ps = [p for p in saves if p['split'] == 'selection_dev']
    assert ps, 'OASST_SELECTION_DEV_EMPTY'
    assert all(r['source'] == 'oasst2' for r in groups+ps)
    flat = [(c['first'], c['second']) for g in groups for c in g['candidates']]
    vals = fit.torch_predict(net, flat, tok, torch)
    grouped, offset = [], 0
    for g in groups:
        grouped.append([v[0] for v in vals[offset:offset+len(g['candidates'])]])
        offset += len(g['candidates'])
    rm = fit.recall_metrics(groups, grouped)
    scores = fit.torch_predict(net, [(r['first'], r['second']) for r in ps], tok, torch)
    preds = [LABELS[max(range(4), key=lambda j: v[j+1])] for v in scores]
    sm = fit.save_metrics(ps, preds, 'unrelated')
    f1, per = macro_f1(ps, preds)
    score = statistics.mean([f1] + ([rm['all']['@1']] if groups else []))
    return {'selection_score': score, 'macro_f1': f1, 'per_relation': per,
            'recall': rm, 'save': sm, 'selection_language_support': dict(Counter(p['language'] for p in ps))}


def training_rows(recall, saves):
    # Reuse only existing synthetic TRAIN, never old selection/dev or evaluation splits.
    synthetic_recall = [g | {'source': 'synthetic'} for g in rows(PRIOR/'recall.jsonl') if g['split']=='train']
    synthetic_save = [p | {'source': 'synthetic'} for p in rows(PRIOR/'save.jsonl') if p['split']=='train']
    real_recall = [g for g in recall if g['split']=='train']
    real_save = [p for p in saves if p['split']=='train']
    result = []
    for g in real_recall+synthetic_recall:
        easy = [c for c in g['candidates'] if not c['label'] and not c['hard_negative']][:2]
        chosen = [c for c in g['candidates'] if c['label'] or c['hard_negative']] + easy
        for c in chosen:
            result.append({'first': c['first'], 'second': c['second'], 'task': 'recall', 'target': c['label'],
                'source': g['source'], 'language': g['language'], 'id': g['qid']+':'+c['unit_id']})
    for p in real_save+synthetic_save:
        result.append({'first': p['first'], 'second': p['second'], 'task': 'save',
            'target': LABELS.index(p['label']), 'source': p['source'], 'language': p['language'], 'id': p['pair_id']})
    assert all(r['source'] != 'oasst2' for r in result)
    return result


def balanced_epoch(data, settings, epoch):
    rng = random.Random(settings['seed']+epoch)
    n = min(settings['max_train_examples_per_epoch'], max(1000,
            sum(r['source'] != 'synthetic' for r in data)*2))
    wild_save = sum(r['source'] == 'wildchat' and r['task'] == 'save' for r in data)
    n = min(n, max(256, int(wild_save*3/.85*2)))
    wild_lang = Counter(('English' if r['language']=='English' else 'Korean') for r in data
                        if r['source']=='wildchat' and r['task']=='save')
    if wild_lang['English'] and wild_lang['Korean']:
        n = min(n, max(128, int(min(wild_lang.values())*3/.85*4)))
    # Reserve enough unique real rows even if tiny supplements exhaust their
    # three-use caps and fall back to WildChat. Apply the cap to BOTH tasks.
    for task in ('recall','save'):
        capacity=Counter(('English' if r['language']=='English' else 'Korean') for r in data
                         if r['source']=='wildchat' and r['task']==task)
        assert capacity, 'WILDCHAT_TASK_TRAINING_EMPTY'
        n=min(n,int(sum(capacity.values())*6*.9))
        if capacity['English'] and capacity['Korean']:
            n=min(n,int(min(capacity.values())*12*.9))
    n=max(8,n)
    n = (n//8)*8
    pool = defaultdict(list)
    for r in data:
        lang = 'English' if r['language']=='English' else 'Korean'
        pool[(r['task'], r['source'], lang, r['target'])].append(r)
    usage = Counter()
    output = []
    schedules = {}
    for task in ('recall','save'):
        weights = settings[task+'_source_weights']
        sources = [s for s in weights if any(k[:2] == (task,s) for k in pool)]
        total_weight = sum(weights[s] for s in sources)
        schedule=[]
        for source in sources:
            schedule += [source]*int((n//8)*weights[source]/total_weight)
        schedule += ['wildchat']*(n//8-len(schedule))
        if task=='save':
            artificial=[s for s in schedule if s!='wildchat']
            rng.shuffle(artificial)
            schedule=['wildchat']*len(schedule)
            if artificial:
                ratio=len(artificial)/len(schedule)
                for j,source in enumerate(artificial):
                    schedule[math.ceil((j+1)/ratio)-1]=source
        else:
            rng.shuffle(schedule)
        schedules[task]=schedule
    for batch in range(n//4):
        task = 'recall' if batch%2 == 0 else 'save'
        source = schedules[task][batch//2]
        for at in range(4):
            lang = 'English' if at%2==0 else 'Korean'
            keys = [k for k in pool if k[:3] == (task,source,lang)]
            if not keys:
                keys = [k for k in pool if k[:2] == (task,source)]
            key = rng.choice(keys)  # uniform supported relation, never create a missing cell
            available = [r for r in pool[key] if usage[r['id']] < 3]
            if not available:
                available = [r for k, seq in pool.items() if k[:3] == (task,source,lang)
                             for r in seq if usage[r['id']] < 3]
            if not available:
                available = [r for k, seq in pool.items() if k[:2] == (task,source)
                             for r in seq if usage[r['id']] < 3]
            if not available:
                # Do not oversample tiny human/LLM groups until they dominate.
                available = [r for r in data if r['task']==task and r['source']=='wildchat'
                             and usage[r['id']] < 3]
            if not available:
                raise RuntimeError('BALANCED_SAMPLING_EXHAUSTED_REAL_ROWS_REDUCE_PREREGISTERED_BUDGET')
            r = rng.choice(available)
            usage[r['id']] += 1
            output.append(r)
    save_count = sum(r['task']=='save' for r in output)
    artificial = sum(r['task']=='save' and r['source']!='wildchat' for r in output)
    assert artificial <= .2*save_count, 'ARTIFICIAL_SAVE_EXPOSURE_OVER_20_PERCENT'
    seen,created=0,0
    for at in range(0,len(output),4):
        part=output[at:at+4]
        if part[0]['task']=='save':
            seen+=len(part)
            created+=sum(r['source']!='wildchat' for r in part)
            assert created <= .2*seen, 'ARTIFICIAL_SAVE_PREFIX_OVER_20_PERCENT'
    return output


def train(args):
    settings = protocol()
    fit.require_gate()
    recall, saves = checked_data()
    preflight=read(OUT/'sampling-preflight.json')
    assert preflight['complete'] and preflight['manifest_sha256']==digest(OUT/'manifest.json')
    assert preflight['training_script_sha256']==digest(Path(__file__))
    log_path = OUT/'train.json'
    if log_path.exists() and read(log_path).get('complete'):
        return
    import torch
    from transformers import AutoModelForSequenceClassification
    from huggingface_hub import try_to_load_from_cache
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tok = fit.tokenizer()
    tok.enable_truncation(128)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    base_weight = Path(try_to_load_from_cache(settings['base'], 'model.safetensors'))
    round3_train = read(PRIOR/'train.json')
    init_paths = {'original-base-with-random-save-rows': base_weight.parent,
                  'round3-selected-checkpoint': PRIOR/'weights'/f"epoch-{round3_train['selected_epoch']}"}
    log = {'complete': False, 'protocol_sha256': digest(OUT/'protocol.json'),
           'manifest_sha256': digest(OUT/'manifest.json'), 'initializations': {}, 'candidates': {},
           'batch': 4, 'threads': 2, 'source_selection_only': 'oasst2', 'started_at': time.time(),
           'training_script_sha256':digest(Path(__file__)),
           'sampling_preflight_sha256':digest(OUT/'sampling-preflight.json'),
           'source_units_verified_sha256':digest(OUT/'source-units-verified.json'),
           'stage5_gate_sha256':digest(fit.GATE),
           'optimizer':'torch.optim.AdamW(fused=True), CPU',
           'versions':{p:__import__('importlib.metadata',fromlist=['version']).version(p)
                       for p in ('torch','transformers','sentencepiece','onnxruntime')}}
    def load(name):
        torch.manual_seed(settings['seed'])
        net = AutoModelForSequenceClassification.from_pretrained(init_paths[name], local_files_only=True)
        if net.classifier.out_proj.out_features != 5:
            original = net.classifier.out_proj
            head = torch.nn.Linear(original.in_features, 5)
            torch.nn.init.normal_(head.weight, std=.02)
            torch.nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.weight[0].copy_(original.weight[0])
                head.bias[0].copy_(original.bias[0])
            net.classifier.out_proj = head
            net.num_labels = net.config.num_labels = 5
            net.config.id2label = {0: 'recall_relevant', **{i+1:l for i,l in enumerate(LABELS)}}
            net.config.label2id = {v:k for k,v in net.config.id2label.items()}
            net.config.problem_type = None
        return net
    for name in init_paths:
        net = load(name)
        log['initializations'][name] = dev(net, recall, saves, tok, torch)
        del net
        gc.collect()
        write(log_path, log)
    selected_init = max(init_paths, key=lambda name: log['initializations'][name]['selection_score'])
    log['selected_initialization'] = selected_init
    data = training_rows(recall, saves)
    best_score = -1.
    with MARKER.open('x', encoding='utf-8') as f:
        json.dump({'owner':'librarian-round4-20261110', 'pid': os.getpid(), 'started':time.time()}, f)
    try:
        for candidate, config in settings['candidates'].items():
            net = load(selected_init)
            for p in net.roberta.embeddings.parameters():
                p.requires_grad_(False)
            for layer in net.roberta.encoder.layer[:config['frozen_encoder_layers']]:
                for p in layer.parameters():
                    p.requires_grad_(False)
            encoder = [p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('classifier.')]
            head = [p for n,p in net.named_parameters() if p.requires_grad and n.startswith('classifier.')]
            groups = [{'params':head, 'lr':config['head_lr']}]
            if encoder:
                groups.append({'params':encoder, 'lr':config['encoder_lr']})
            optimizer = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
            initial = log['initializations'][selected_init]
            state = {'initial_dev':initial, 'checks': [], 'sampling': [], 'config':config}
            log['candidates'][candidate] = state
            candidate_best, stale = initial['selection_score'], 0
            if best_score < candidate_best:
                best_score = candidate_best
                name = candidate+'-initial'
                net.save_pretrained(WEIGHTS/('epoch-'+name))
                log.update(selected_epoch=name, best_dev_score=best_score,selected_actual_counts={})
            actual_counts=Counter()
            for epoch in range(2):
                batch_rows = balanced_epoch(data, settings, epoch)
                state['sampling'].append({'epoch':epoch+1, 'counts':dict(Counter(
                    r['task']+'/'+r['source']+'/'+r['language']+'/'+str(r['target']) for r in batch_rows))})
                steps = len(batch_rows)//4
                interval = max(1, math.ceil(steps/4))
                total_loss, began = 0., time.monotonic()
                for step in range(steps):
                    net.train()
                    part = batch_rows[step*4:step*4+4]
                    enc = fit.batch_tensors([(r['first'],r['second']) for r in part],tok,torch)
                    logits = net(**enc).logits
                    targets = torch.tensor([r['target'] for r in part])
                    loss = (torch.nn.functional.cross_entropy(logits[:,1:], targets) if part[0]['task']=='save' else
                            torch.nn.functional.binary_cross_entropy_with_logits(logits[:,0], targets.float()))
                    assert torch.isfinite(loss).item()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.)
                    optimizer.step()
                    actual_counts.update(r['task']+'/'+r['source']+'/'+r['language']+'/'+str(r['target']) for r in part)
                    state['actual_counts']=dict(actual_counts)
                    total_loss += float(loss.detach())
                    if step%50 == 0:
                        import psutil
                        process=psutil.Process()
                        resource={'candidate':candidate,'epoch':epoch+1,'step':step,
                                  'resident_bytes':process.memory_info().rss,
                                  'torch_threads':torch.get_num_threads(),
                                  'priority':str(process.nice()),'timestamp':time.time()}
                        with (OUT/'training-resource.jsonl').open('a',encoding='utf-8') as f:
                            f.write(json.dumps(resource)+'\n')
                        print(json.dumps({'candidate':candidate,'epoch':epoch+1,'step':step,'of':steps,
                              'loss':total_loss/(step+1),'seconds':time.monotonic()-began}),flush=True)
                    if (step+1)%interval == 0 or step+1==steps:
                        score = dev(net,recall,saves,tok,torch)
                        checkpoint = f'{candidate}-{epoch+1}-{step+1}'
                        state['checks'].append({'checkpoint':checkpoint,'epoch':epoch+1,
                            'step':step+1,'dev':score,'seconds':time.monotonic()-began})
                        if score['selection_score'] > candidate_best+settings['min_delta']:
                            candidate_best, stale = score['selection_score'], 0
                        else:
                            stale += 1
                        if score['selection_score'] > best_score+settings['min_delta']:
                            best_score = score['selection_score']
                            net.save_pretrained(WEIGHTS/('epoch-'+checkpoint))
                            log.update(selected_epoch=checkpoint,best_dev_score=best_score,
                                       selected_actual_counts=dict(actual_counts))
                        write(log_path,log)
                        if stale >= settings['patience_checks']:
                            state['early_stopped']=True
                            break
                if stale >= settings['patience_checks']:
                    break
            del optimizer,net
            gc.collect()
        log.update(complete=True,finished_at=time.time())
        write(log_path,log)
    finally:
        if MARKER.exists() and read(MARKER).get('pid')==os.getpid():
            MARKER.unlink()


def export(args):
    recall,saves=checked_data()
    # Reuse round3's exact exporter, quantizer, parity checks and SentencePiece copy.
    fit.OUT,fit.WEIGHTS=OUT,WEIGHTS
    fit.verified_data=lambda: ([g|{'split':'dev' if g['split']=='selection_dev' else g['split']} for g in recall],
                              [p|{'split':'dev' if p['split']=='selection_dev' else p['split']} for p in saves])
    fit.export(args)


def evaluate(args):
    fit.require_gate()
    assert read(OUT/'train.json')['complete']
    real_recall,real_save=checked_data()
    # Eval-only prior data first read after selection is permanently complete.
    old_recall,old_save=rows(PRIOR/'recall.jsonl'),rows(PRIOR/'save.jsonl')
    name=args.model
    path={'round2':HERE/'runs/librarian-model/round2-onnx/model.int8.onnx',
          'round3':PRIOR/'weights/onnx/model.int8.onnx',
          'round4':WEIGHTS/'onnx/model.int8.onnx'}[name]
    engine=fit.Runtime(path)
    target=OUT/f'evaluation-{name}.json'
    if target.exists():
        result=read(target)
        assert result['model_sha256']==digest(path)
    else:
        result={'complete':False,'model':name,'model_sha256':digest(path),
                'top':10,'max_tokens':128,'splits':{}}
    if name in ('round2','round3'):
        # Preserve EXACT prior split metrics and denominators, no recalibration.
        result['splits']=read(PRIOR/f'evaluation-{name}.json')['splits']
        result['prior_evaluation_sha256']=digest(PRIOR/f'evaluation-{name}.json')
    thresholds=read(PRIOR/'evaluation-round2.json')['save_thresholds']
    majority=Counter(p['label'] for p in real_save if p['split']=='train').most_common(1)[0][0]
    splits=(['train','dev','test','unseen','old_heldout','probe'] if name=='round4' else [])
    splits+=['real_train','selection_dev','real_heldout']
    for split in splits:
        if split in result['splits']:
            continue
        if split.startswith('real_') or split=='selection_dev':
            tag='train' if split=='real_train' else split
            gs=[g for g in real_recall if g['split']==tag]
            ps=[p for p in real_save if p['split']==tag]
        else:
            gs=[g for g in old_recall if g['split']==split]
            ps=[p for p in old_save if p['split']==split]
        scores=[]
        began=time.monotonic()
        for i,g in enumerate(gs):
            assert len(g['candidates'])==10
            scores.append(engine.predict([(c['first'],c['second']) for c in g['candidates']])[:,0].tolist())
            if i%50==0:
                print(json.dumps({'model':name,'split':split,'recall_done':i,'of':len(gs)}),flush=True)
        if name=='round2' and ps:
            predicted=fit.baseline_predictions(fit.round2_relations(engine,ps),thresholds)
        elif ps:
            values=engine.predict([(p['first'],p['second']) for p in ps])
            predicted=[LABELS[int(v[1:].argmax())] for v in values]
        else:
            predicted=[]
        split_majority = (majority if split.startswith('real_') or split=='selection_dev' else
                          Counter(p['label'] for p in old_save if p['split']=='train').most_common(1)[0][0])
        sm=fit.save_metrics(ps,predicted,split_majority)
        for key,value in sm.items():
            seq=[(p,pred) for p,pred in zip(ps,predicted) if key=='all' or p['language']==key or
                 (key.startswith('domain:') and p['domain']==key[7:])]
            value['macro_f1'],value['f1_per_relation']=macro_f1([p for p,_ in seq],[v for _,v in seq])
        rm=fit.recall_metrics(gs,scores)
        if split.startswith('real_') or split=='selection_dev':
            for source in sorted({r['source'] for r in gs+ps}):
                languages=sorted({r['language'] for r in gs+ps if r['source']==source})
                for lang in languages:
                    tag='source:'+source+'/'+lang
                    indexes=[i for i,g in enumerate(gs) if g['source']==source and g['language']==lang]
                    rm[tag]=fit.recall_metrics([gs[i] for i in indexes],[scores[i] for i in indexes]).get('all',{})
                    indexes=[i for i,p in enumerate(ps) if p['source']==source and p['language']==lang]
                    sr,sp=[ps[i] for i in indexes],[predicted[i] for i in indexes]
                    sm[tag]=fit.save_metrics(sr,sp,split_majority).get('all',{})
                    if sm[tag]:
                        sm[tag]['macro_f1'],sm[tag]['f1_per_relation']=macro_f1(sr,sp)
        result['splits'][split]={'recall':rm,'save':sm,
                                'seconds':time.monotonic()-began}
        write(target,result)
    result['complete']=True
    write(target,result)


def speed(args):
    assert args.model=='round4'
    # Reuse the exact prior procedure and the exact prior speed inputs.
    fit.OUT,fit.WEIGHTS=OUT,WEIGHTS
    fit.verified_data=lambda:(rows(PRIOR/'recall.jsonl'),rows(PRIOR/'save.jsonl'))
    fit.speed(SimpleNamespace(model='round3'))
    source=OUT/'speed-round3.json'
    value=read(source)
    value['model']='round4'
    write(OUT/'speed-round4.json',value)
    source.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['protocol','train','export','evaluate','speed'])
    p.add_argument('--model',choices=['round2','round3','round4'],default='round4')
    args=p.parse_args()
    lower_priority()
    if args.action=='protocol':
        protocol()
    else:
        globals()[args.action](args)
