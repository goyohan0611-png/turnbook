"""Audit added cells within the original total 300-call run budget.

Prior accepted rows retain their audit; new rules get independent fixed samples.
AI Hub is never passed to payload() or external_call(). No judge labels are
reused to relabel candidates. Unsupported relation counts are reported honestly.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import random
import shutil
import re

from librarian_round4b_data import OUT,PRIVATE,HERE,PILOT,LABELS,LANGS,SEED,h,read,rows,jsonl
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_round4b_audit import external_call,payload,local_check
from librarian_round4b_mine import courtesy
CONCRETE_KO_TASK=re.compile(r'(?:아까|앞서|방금|이전에).{0,12}(?:말|정한|계획|프로젝트)|(?:그|이|같은)\s*(?:계획|프로젝트|예약|일정|작업|과제|문제)|이어서|계속해서')


def unambiguous_taskmaster_courtesy(text):
    """Separate greetings from booking decisions before an independent re-audit."""
    greeting=re.search(r'\b(?:thank(?:s|ful)?|hello|hi|hey|bye|goodbye|welcome)\b|\bgood\s+(?:morning|afternoon|evening|night|bye)\b|\bsee\s+you\b|\bhave\s+a\b',text,re.I)
    decision=re.search(r'\b(?:yes|yeah|yep|no|nope|sure|please)\b',text,re.I)
    return bool(greeting and not decision)


def committed_request(text):
    # Repeated arithmetic/price questions with different inputs are not chosen
    # replacements. The no-cue rule requires an actual restated instruction.
    english=re.match(r"\s*(?:please\s+)?(?:(?:can|could|would|will)\s+you\b|write\b|rewrite\b|rephrase\b|compose\b|draft\b|generate\b|create\b|produce\b|summari[sz]e\b|translate\b|make\b|set\b|use\b|limit\b|keep\b|book\b|schedule\b|plan\b|(?:i\s+(?:want|need|would like)|i'd like)\b|maximum\b|minimum\b|at most\b|at least\b|no more than\b)",text,re.I)
    output_request=(re.match(r'\s*(?:please\s+)?(?:give|provide|tell|show|list|output|return|respond|answer|say|print)\b',text,re.I)
        and re.search(r'\b(?:word|character|sentence|paragraph)s?\b',text,re.I)
        and not re.search(r'\b(?:how many|how much|what is|what are)\b',text,re.I))
    korean=re.search(r'해\s*줘|해\s*주세요|해\s*줄래|써\s*줘|써\s*주세요|써\s*줄래|만들어\s*줘|원합니다',text)
    return bool(english or output_request or korean)


def selection_topup(kept,qs,units):
    """Stratify labels using whole groups, before loading a training model.

    Existing heldout groups stay immutable. Sparse supported classes get dev
    coverage instead of relying on a random split to happen to contain them.
    Raw WildChat bucket components and whole coding repositories move together.
    """
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    members=defaultdict(set)
    for file in (PILOT/'private/histories').glob('*.json'):
        obj=read(file)
        if obj.get('source')=='wildchat':members[obj['split_group_sha256']].update(obj.get('cross_group_sha256') or [obj['group_sha256']])
    native={u['exchange_sha256']:u['group_sha256'] for u in rows(PRIVATE/'wildchat-native-mixed.jsonl')}
    seenraw={}
    for u in units.values():
        if u['source']!='wildchat':continue
        group=u['group_sha256'];find(group)
        raw=u.get('wildchat_evidence',{}).get('original_group_sha256') or native.get(u['exchange_sha256'])
        for bucket in ({raw} if raw else members.get(group) or {group}):
            if bucket in seenraw:union(group,seenraw[bucket])
            else:seenraw[bucket]=group
    def group(u):
        return (u['source'],u['domain'] if u['source']=='coding' else find(u['group_sha256']) if u['source']=='wildchat' else u['group_sha256'])
    grouped=defaultdict(list)
    for u in units.values():grouped[group(u)].append(u)
    folds={}
    for key,us in grouped.items():
        fs={u['split'] for u in us}
        if len(fs)>1:
            assert fs<={'train','selection_dev'},'EXISTING_HELDOUT_COMPONENT_CONFLICT'
        folds[key]='selection_dev' if 'selection_dev' in fs else next(iter(fs))
    before=Counter(('English' if p['language']=='English' else 'Korean')+'/'+p['label'] for p in kept if p['split']=='selection_dev')
    moved=[]
    signature_groups=defaultdict(set)
    for u in units.values():signature_groups[u['exchange_sha256']].add(group(u))
    group_duplicate_cost={key:sum(max(0,len(signature_groups[u['exchange_sha256']])-1) for u in us)
        for key,us in grouped.items()}
    def counts():
        return Counter(('English' if p['language']=='English' else 'Korean')+'/'+p['label'] for p in kept
            if folds[group(units[p['new']])]==folds[group(units[p['existing']])]=='selection_dev')
    # Rare classes first. Deterministic label stratification is independent of
    # every model score, benchmark and heldout prediction.
    for lang in ('English','Korean'):
        for label in ('newer_value','throwaway','same_task','unrelated'):
            cell=lang+'/'+label
            candidates=[p for p in kept if p['label']==label and ('English' if p['language']=='English' else 'Korean')==lang
                and folds[group(units[p['new']])]=='train' and folds[group(units[p['existing']])]=='train']
            available=counts()[cell]+len(candidates)
            target=50 if available>=50 else max(1,math.ceil(available*.2)) if available else 0
            for p in sorted(candidates,key=lambda p:(sum(group_duplicate_cost[k] for k in {group(units[p['new']]),group(units[p['existing']])}),
                sum(len(grouped[k]) for k in {group(units[p['new']]),group(units[p['existing']])}),h('dev-topup:'+p['pair_id']))):
                if counts()[cell]>=target:break
                a,b=group(units[p['existing']]),group(units[p['new']])
                if any(folds[k] not in ('train','selection_dev') for k in (a,b)):continue
                for k in (a,b):
                    if folds[k]=='train':folds[k]='selection_dev';moved.append(h(str(k)))
    for key,us in grouped.items():
        for u in us:u['split']=folds[key]
    signature_folds=defaultdict(set)
    for u in units.values():signature_folds[u['exchange_sha256']].add(u['split'])
    chosen={sig:max(fs,key=lambda s:(s.endswith('_heldout'),s=='selection_dev',s)) for sig,fs in signature_folds.items()}
    removed={u['id'] for u in units.values() if u['split']!=chosen[u['exchange_sha256']]}
    for uid in removed:del units[uid]
    def normalize(seq,recall=False):
        out=[]
        for r in seq:
            ids=[c['unit_id'] for c in r['candidates']] if recall else [r['new'],r['existing']]
            if any(uid not in units for uid in ids):continue
            fs={units[uid]['split'] for uid in ids}
            if len(fs)==1:out.append(r|{'split':next(iter(fs))})
        return out
    kept,qs=normalize(kept),normalize(qs,True)
    write(OUT/'selection-group-topup.json',{'complete':True,'method':'gold-label strata, deterministic whole-group top-up before model loading',
        'group_preference':'minimize duplicate collateral, then moved unit count, then fixed hash',
        'before':dict(before),'after':dict(counts()),'moved_group_hashes':sorted(set(moved)),
        'coding_repository_indivisible':True,'wildchat_raw_ip_components_indivisible':True,'old_heldouts_immutable':True,
        'duplicate_units_removed_after_group_move':len(removed),'duplicate_policy':'preserve heldout, then selection; drop identical train copies',
        'used_model_or_benchmark_scores':False})
    return kept,qs,normalize


def added_local_check(p,units):
    old,new=units[p['existing']],units[p['new']]
    e=p['evidence'];same=old['history']==new['history']
    ordered=same and tuple(old['refs'][0])<tuple(new['refs'][0])
    if old['split']!=new['split'] or old['exchange_sha256']==new['exchange_sha256']:return False
    if p['label']=='throwaway':
        independent=(e['rule']=='whole_exchange_closed_courtesy_independent_existing_memory' and
            old['history']!=new['history'] and old['group_sha256']!=new['group_sha256'])
        return (ordered or independent) and courtesy(new)
    if p['label']=='newer_value':
        return (ordered and old['refs'][0][0]==new['refs'][0][0] and
            e['old_value']!=e['new_value'] and e['old_value'] in old['user'] and e['new_value'] in new['user'] and
            e['old_value'] in p['second'] and e['new_value'] in p['first'] and
            bool(e.get('source_file_sha256')))
    if p['label']=='same_task':
        anchor=e['anchor']
        return ordered and old['refs'][0][0]==new['refs'][0][0] and bool(CONCRETE_KO_TASK.search(new['user'])) and anchor in old['user'] and anchor in new['user'] and anchor in p['first'] and anchor in p['second']
    if p['label']=='unrelated':
        return not same and old['group_sha256']!=new['group_sha256'] and bool(new.get('source_fact_summary_sha256')) and not courtesy(new)
    return False


def public_item(p,units):
    assert not p['source'].startswith('aihub')
    assert all(units[p[k]]['source']==p['source'] and not units[p[k]]['source'].startswith('aihub') for k in ('existing','new')),'AIHUB_OR_CROSS_SOURCE_PAYLOAD_PROHIBITED'
    item=payload(p,units)
    for key in ('existing_source_edit','new_source_edit'):
        if item.get(key):item[key]={k:v for k,v in item[key].items() if k not in ('old_value','new_value')}
    return item


def audit(args):
    mined=read(OUT/'relation-mining.json')
    assert mined['complete'],'RELATION_MINING_NOT_COMPLETE'
    assert mined['script_sha256']==digest(HERE/'librarian_round4b_mine.py'),'MINING_SCRIPT_CHANGED_AFTER_COLLECTION'
    base=PRIVATE/'recovery-before-relation-mining'
    previous=read(base/'audit.json')
    snapshot=PRIVATE/'before-selection-topup'
    if not (snapshot/'complete.json').exists():
        current=read(OUT/'structural-candidates.json')
        assert current['relation_mining_sha256']==digest(OUT/'relation-mining.json')
        assert all(current['files'][name]==digest(PRIVATE/(name+'.jsonl')) for name in ('units','save-candidates','recall-candidates'))
        snapshot.mkdir(exist_ok=True)
        for name in ('units','save-candidates','recall-candidates'):
            shutil.copyfile(PRIVATE/(name+'.jsonl'),snapshot/(name+'.jsonl'))
        shutil.copyfile(OUT/'structural-candidates.json',snapshot/'structural-candidates.json')
        write(snapshot/'complete.json',{'complete':True,'relation_mining_sha256':digest(OUT/'relation-mining.json'),
            'files':{name:digest(snapshot/(name+'.jsonl')) for name in ('units','save-candidates','recall-candidates')}})
    frozen=read(snapshot/'complete.json')
    assert frozen['relation_mining_sha256']==digest(OUT/'relation-mining.json'),'AUDIT_SNAPSHOT_BELONGS_TO_DIFFERENT_MINING_RUN'
    assert all(value==digest(snapshot/(name+'.jsonl')) for name,value in frozen['files'].items())
    units={u['id']:u for u in rows(snapshot/'units.jsonl')}
    ps=rows(snapshot/'save-candidates.jsonl');qs=rows(snapshot/'recall-candidates.jsonl')
    newids=set(read(OUT/'relation-mining.json')['new_pair_ids'])
    long_excluded=Counter()
    nonconcrete_excluded=Counter()
    unchosen_excluded=Counter()
    decision_ack_excluded=Counter()
    bounded=[]
    for p in ps:
        if p['pair_id'] in newids and p['source']=='taskmaster' and p['label']=='throwaway' and not unambiguous_taskmaster_courtesy(units[p['new']]['user']):
            decision_ack_excluded['taskmaster/throwaway']+=1;continue
        if p['pair_id'] in newids and p['source']=='wildchat' and p['evidence']['rule']=='same_conversation_exact_request_template_changed_named_value' and not committed_request(units[p['new']]['user']):
            unchosen_excluded[p['source']+'/'+p['label']]+=1;continue
        if p['pair_id'] in newids and p['source'].startswith('aihub') and p['label']=='same_task' and not CONCRETE_KO_TASK.search(units[p['new']]['user']):
            nonconcrete_excluded[p['source']+'/'+p['label']]+=1;continue
        if p['pair_id'] in newids and not p['source'].startswith('aihub') and any(
            len(units[p[k]]['user'])+len(units[p[k]]['assistant'])>6000 for k in ('existing','new')):
            long_excluded[p['source']+'/'+p['label']]+=1
        else:bounded.append(p)
    ps=bounded
    newrows=[p for p in ps if p['pair_id'] in newids]
    cells=defaultdict(list)
    for p in newrows:cells[(p['source'],p['label'])].append(p)
    answers={x['id']:x for x in rows(PRIVATE/'mining-audit-answers.jsonl')}
    refinement_path=PRIVATE/'taskmaster-courtesy-refinement.json'
    if not refinement_path.exists():
        rejected=read(OUT/'audit.json')['added_cells']['taskmaster/throwaway']
        assert not rejected['retained'],'REFINEMENT_REQUIRES_PREVIOUSLY_REJECTED_POPULATION'
        write(refinement_path,{'prior_audit_sha256':digest(OUT/'audit.json'),
            'excluded_prior_sample_ids':rejected['sample_ids'],
            'previous_population_n':rejected['n'],'previous_sample_n':rejected['sample_n'],
            'previous_agreement':rejected['agreement']})
    refinement=read(refinement_path)
    samples={}
    for cell,seq in sorted(cells.items()):
        strata=defaultdict(list)
        for p in seq:strata['English' if p['language']=='English' else 'Korean'].append(p)
        sample=[]
        for lang,population in sorted(strata.items()):
            required=min(len(population),max(30,math.ceil(.02*len(population))))
            rng=random.Random(SEED+int(h('recovery-audit:'+'/'.join(cell)+'/'+lang)[:8],16))
            if cell==('taskmaster','throwaway'):
                excluded=set(refinement['excluded_prior_sample_ids'])
                population=[p for p in population if p['pair_id'] not in excluded]
                rng=random.Random(SEED+int(h('fresh-taskmaster-courtesy-v2/'+lang)[:8],16))
            sample.extend(rng.sample(sorted(population,key=lambda p:p['pair_id']),min(len(population),required)))
        samples[cell]=sample
    pending=[p for cell,seq in samples.items() if not cell[0].startswith('aihub') for p in seq if p['pair_id'] not in answers]
    remaining=300-sum(x['status']=='started' for x in rows(PRIVATE/'calls.jsonl'))
    batch=max(24,math.ceil(len(pending)/max(1,remaining-1)))
    if batch>64 or (pending and remaining<=0):raise RuntimeError('INSUFFICIENT_ORIGINAL_AUDIT_BUDGET')
    packet_sizes=[len(json.dumps([public_item(p,units) for p in pending[at:at+batch]],ensure_ascii=False)) for at in range(0,len(pending),batch)]
    plan={'remaining_calls':remaining,'new_public_sample_n':len(pending),'planned_public_calls':len(packet_sizes),
        'max_public_packet_characters':max(packet_sizes,default=0),
        'public_batch_size':batch,'new_cells':{'/'.join(k):{'n':len(cells[k]),'sample_n':len(v)} for k,v in samples.items()},
        'aihub_external_text':False,'aihub_sample_n':sum(len(v) for k,v in samples.items() if k[0].startswith('aihub'))}
    write(OUT/'relation-audit-plan.json',plan)
    if args.plan_only:
        print(json.dumps({k:v for k,v in plan.items() if k!='new_cells'}),flush=True)
        return
    for at in range(0,len(pending),batch):
        part=pending[at:at+batch]
        items=[public_item(p,units) for p in part]
        result=external_call(items)
        with (PRIVATE/'mining-audit-answers.jsonl').open('a',encoding='utf-8') as f:
            for r in result:
                answers[r['id']]=r;f.write(json.dumps(r)+'\n')
        print(json.dumps({'mining_audit_done':min(at+batch,len(pending)),'of':len(pending)}),flush=True)
    report={'complete':True,'threshold':.9,'minimum_sample_fraction':.02,'call_limit':300,
        'audit_method':'source-provenance-v2 plus independent structural-recovery-v1 samples',
        'audit_script_sha256':digest(HERE/'librarian_round4b_audit.py'),
        'mining_audit_script_sha256':digest(Path(__file__)),'prior_audit_sha256':digest(base/'audit.json'),
        'sample_stratification':'English and pooled Korean; >=2% and minimum 30 per supported language stratum where available',
        'aihub_external_audit_calls':0,'cells':dict(previous['cells']),'added_cells':{},'dropped_cells':[],
        'new_public_pairs_over_whole_exchange_audit_length_budget_excluded':dict(long_excluded),
        'new_aihub_same_task_without_explicit_concrete_coreference_excluded':dict(nonconcrete_excluded),
        'new_wildchat_no_cue_templates_without_committed_request_excluded':dict(unchosen_excluded),
        'new_taskmaster_decision_acks_excluded':dict(decision_ack_excluded),
        'taskmaster_courtesy_refinement':{k:v for k,v in refinement.items() if k!='excluded_prior_sample_ids'}|{
            'rule':'greeting/thanks/farewell user turn; exclude yes/no/approval tokens',
            'fresh_sample_excludes_previous_sample':True},
        'aihub_audit_kind':'local independent consistency invariants; not human or external-model accuracy'}
    accepted=set();accepted_languages=set();report['dropped_language_subcells']=[]
    for cell,sample in samples.items():
        local=cell[0].startswith('aihub')
        good=sum(added_local_check(p,units) if local else answers[p['pair_id']]['label']==p['label'] and answers[p['pair_id']]['prepared_sufficient'] for p in sample)
        v={'n':len(cells[cell]),'sample_n':len(sample),'sample_fraction':len(sample)/len(cells[cell]),
            'agree_n':good,'agreement':good/len(sample),'audit_kind':'local-consistency' if local else 'blind-Codex',
            'sample_ids':[p['pair_id'] for p in sample],'retained':good/len(sample)>=.9}
        name='/'.join(cell);report['added_cells'][name]=v
        v['language_checks']={}
        for lang in ('English','Korean'):
            part=[p for p in sample if ('English' if p['language']=='English' else 'Korean')==lang]
            if not part:continue
            agree=sum(added_local_check(p,units) if local else answers[p['pair_id']]['label']==p['label'] and answers[p['pair_id']]['prepared_sufficient'] for p in part)
            lv={'sample_n':len(part),'agree_n':agree,'agreement':agree/len(part),'retained':v['retained'] and agree/len(part)>=.9}
            v['language_checks'][lang]=lv
            if lv['retained']:accepted_languages.add((*cell,lang))
            elif v['retained']:report['dropped_language_subcells'].append(name+'/'+lang)
        # Keep a separately visible added-rule cell; old passing populations
        # are not silently rejected if the new rule fails its own audit.
        report['cells'][name+'/structural-recovery-v1']=v
        if v['retained']:accepted.add(cell)
        else:report['dropped_cells'].append(name+'/structural-recovery-v1')
    kept=[]
    for p in ps:
        if p['pair_id'] in newids:
            if (p['source'],p['label']) not in accepted:continue
            if (p['source'],p['label'],'English' if p['language']=='English' else 'Korean') not in accepted_languages:continue
            if p['source'].startswith('aihub') and not added_local_check(p,units):continue
            answer=answers.get(p['pair_id'])
            if answer and (answer['label']!=p['label'] or not answer['prepared_sufficient']):continue
        kept.append(p)
    # Different trajectory/dialog IDs cannot inflate a unique train pair count.
    # Exact exchange duplicates within a split were permitted during mining so
    # that courtesy units retain their true context; identical pairs count once.
    unique={}
    for p in kept:
        key=(p['split'],units[p['existing']]['exchange_sha256'],units[p['new']]['exchange_sha256'])
        if key not in unique:unique[key]=p
        elif unique[key] is not None and unique[key]['label']!=p['label']:unique[key]=None
    kept=[p for p in unique.values() if p is not None]
    kept,qs,normalize=selection_topup(kept,qs,units)
    ps=normalize(ps)
    jsonl(PRIVATE/'units.jsonl',units.values())
    jsonl(PRIVATE/'save-candidates.jsonl',ps);jsonl(PRIVATE/'recall-candidates.jsonl',qs)
    candidates=read(snapshot/'structural-candidates.json')
    candidates.update(unit_counts=dict(Counter('/'.join(u[k] for k in ('source','split','language')) for u in units.values())),
        save_counts=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in ps)),
        recall_counts=dict(Counter('/'.join(q[k] for k in ('source','split','language')) for q in qs)),
        selection_group_topup_sha256=digest(OUT/'selection-group-topup.json'))
    candidates['files']={n:digest(PRIVATE/(n+'.jsonl')) for n in ('units','save-candidates','recall-candidates')}
    write(OUT/'structural-candidates.json',candidates)
    # Fixed cap per language/relation gives every supported class equal room.
    # Groups stay selection-only even when some rows are not selected.
    selection=defaultdict(list)
    for p in kept:
        if p['split']=='selection_dev':selection[('English' if p['language']=='English' else 'Korean',p['label'])].append(p)
    selected=set()
    for seq in selection.values():
        chosen=sorted(seq,key=lambda p:h('selection-row:'+p['pair_id']))[:100]
        selected.update(p['pair_id'] for p in chosen)
    kept=[p for p in kept if p['split']!='selection_dev' or p['pair_id'] in selected]
    jsonl(PRIVATE/'save.jsonl',kept);jsonl(PRIVATE/'recall.jsonl',qs)
    report.update(calls=dict(Counter(x['status'] for x in rows(PRIVATE/'calls.jsonl'))),kept_save=len(kept),kept_recall=len(qs),
        replay_audit_sha256=digest(OUT/'replay-audit.json'))
    assert report['calls'].get('started',0)<=300
    write(OUT/'audit.json',report)
    manifest={'complete':True,'audit_sha256':digest(OUT/'audit.json'),
        'candidate_manifest_sha256':digest(OUT/'structural-candidates.json'),
        'save_counts':dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in kept)),
        'recall_counts':dict(Counter('/'.join(p[k] for k in ('source','split','language')) for p in qs)),
        'files':{n:digest(PRIVATE/(n+'.jsonl')) for n in ('units','save','recall')},
        'unit_builder_sha256':digest(HERE/'librarian_units.py'),'preparation_script_sha256':digest(HERE/'librarian_round4b_data.py'),
        'replay_audit_sha256':digest(OUT/'replay-audit.json'),'relation_mining_sha256':digest(OUT/'relation-mining.json'),
        'aihub_text_external':False,'raw_text_committed':False}
    write(OUT/'manifest.json',manifest)
    train_counts=Counter(p['label'] for p in kept if p['split']=='train' and p['source']!='round3_synthetic')
    selection_counts=Counter(('English' if p['language']=='English' else 'Korean')+'/'+p['label'] for p in kept if p['split']=='selection_dev')
    availability=Counter(('English' if p['language']=='English' else 'Korean')+'/'+p['label'] for p in ps if p['split']=='selection_dev')
    write(OUT/'relation-coverage.json',{'complete':True,'train_real_source_pairs':dict(train_counts),
        'coding_counted_as_agent_generated_not_human':True,'selection_counts':dict(selection_counts),
        'train_human_dialogue_pairs':dict(Counter(p['label'] for p in kept if p['split']=='train' and not p['synthetic'])),
        'train_executed_agent_coding_pairs':dict(Counter(p['label'] for p in kept if p['split']=='train' and p['source']=='coding')),
        'preaudit_selection_available':dict(availability),'train_target_each':1500,'selection_target_each':50,
        'train_shortfalls':{k:{'reached':train_counts[k],'target':1500,'reason':'maximum reached this run under explicit structural rules, input visibility, whole-exchange audit bounds, per-source caps, exact pair dedup, group-disjoint selection/heldout allocation and original 300-call budget; not a claim about an unlimited corpus search'} for k in ('newer_value','throwaway') if train_counts[k]<1500},
        'selection_shortfalls':{lang+'/'+label:{'reached':selection_counts[lang+'/'+label],'target':50} for lang in ('English','Korean') for label in LABELS if selection_counts[lang+'/'+label]<50},
        'no_generated_labels_or_translations':True})
    print(json.dumps({'complete':True,'calls':report['calls'],'train':dict(train_counts),'selection':dict(selection_counts),'dropped':report['dropped_cells']}),flush=True)


if __name__=='__main__':
    lower();ap=argparse.ArgumentParser();ap.add_argument('--plan-only',action='store_true');audit(ap.parse_args())
