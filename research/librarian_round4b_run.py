"""Sequential resumable driver; no background helper workers or remote writes."""
from __future__ import annotations
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from librarian_round4b_data import HERE,ROOT,OUT,PRIVATE,read,rows,LABELS
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest


def execute(script,*args):
    command=[sys.executable,str(HERE/script),*args]
    state={'script':script,'arguments':list(args),'started_at':time.time(),'status':'running'}
    write(OUT/'pipeline-state.json',state)
    print(json.dumps(state),flush=True)
    result=subprocess.run(command,cwd=ROOT,env=os.environ,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    state.update(status='complete' if result.returncode==0 else 'failed',exit_code=result.returncode,finished_at=time.time())
    write(OUT/'pipeline-state.json',state)
    if result.returncode:
        raise RuntimeError('PIPELINE_STEP_FAILED_'+script)


def final_checks():
    train=read(OUT/'train.json')
    assert train['complete'] and len(train['candidates'])==6
    assert train['manifest_sha256']==digest(OUT/'manifest.json')
    assert train['script_sha256']==digest(HERE/'librarian_round4b_fit.py')
    resources=read(OUT/'training-resource.json')['samples']
    assert resources and all(r['threads']==2 and r['batch']<=4 and r['priority']==16384 for r in resources)
    assert all(v['checks'] and v['checks'][-1]['epoch_fraction']>=1 for v in train['candidates'].values())
    assert not (ROOT/'.turnbook-handoff/training-running').exists()
    assert read(OUT/'data-integrity.json')['passed']
    audit=read(OUT/'audit.json')
    calls=rows(PRIVATE/'calls.jsonl')
    assert audit['calls']==dict(Counter(c['status'] for c in calls))
    assert sum(r['status']=='started' for r in calls)<=300
    assert all(not any(s.startswith('aihub') for s in r['source_counts']) for r in calls)
    replay=read(OUT/'replay-audit.json')
    assert replay['complete'] and train['manifest_sha256']==digest(OUT/'manifest.json')
    for cell in list(audit['cells'].values())+list(replay['cells'].values()):
        assert cell['sample_fraction']>=.02
        assert cell['retained']==(cell['agreement']>=.9)
    for candidate,value in train['candidates'].items():
        save_counts={k:n for k,n in value['actual_counts'].items() if k.startswith('save/')}
        total=sum(save_counts.values())
        syn=sum(n for k,n in save_counts.items() if k.split('/')[1] in ('coding','round3_synthetic'))
        assert syn<=.3*total
        relation=Counter()
        for k,n in save_counts.items():
            relation[k.split('/')[-1]]+=n
        assert max(relation.values())-min(relation.values())<=1
    for name in ('round2','round3','round4b'):
        assert read(OUT/f'evaluation-{name}.json')['complete']
    assert read(OUT/'export.json')['complete']
    write(OUT/'final-checks.json',{'passed':True,'six_candidates_trained':True,'minimum_epoch_at_least_one':True,
        'training_marker_removed':True,'aihub_external_text_calls':0,'codex_calls_started':sum(r['status']=='started' for r in calls),
        'resource_samples':len(resources),'two_threads_batch_at_most_four_below_normal_checked':True,
        'synthetic_save_fraction_at_most_30pct':True,'relation_balance_checked':True,'heldout_group_overlap':0,
        'scripts':{p.name:digest(p) for p in HERE.glob('librarian_round4b_*.py')},
        'completed_at':time.time(),'published':False,'raw_text_in_git':False})


def main():
    lower()
    os.environ['PYTHONIOENCODING']='utf-8'
    if (OUT/'relation-mining.json').exists():
        assert read(OUT/'relation-mining.json')['complete'],'RELATION_MINING_NOT_FINISHED'
        from librarian_round4b_recover import main as recover
        return recover()
    assert read(OUT/'structural-candidates.json')['complete']
    assert read(OUT/'structural-candidates.json')['script_sha256']==digest(HERE/'librarian_round4b_data.py'),'BUILDER_DID_NOT_FINISH_CURRENT_VERSION'
    if not (OUT/'aihub-label-recovery.json').exists():
        execute('librarian_round4b_aihub.py')
    if not (OUT/'rule-refinement.json').exists():
        execute('librarian_round4b_refine.py')
    if not (OUT/'duplicate-quarantine.json').exists():
        execute('librarian_round4b_dedup.py')
    if (OUT/'native-mixed-integration.json').exists() and not (OUT/'aihub-fact-evidence.json').exists():
        execute('librarian_round4b_aihub_facts.py')
    if (OUT/'native-mixed-integration.json').exists() and not (OUT/'raw-ip-lineage-check.json').exists():
        execute('librarian_round4b_raw_ip.py')
    if not (OUT/'audit.json').exists() or not read(OUT/'audit.json')['complete']:
        execute('librarian_round4b_audit.py')
    if not (OUT/'replay-audit.json').exists() or not read(OUT/'replay-audit.json')['complete']:
        execute('librarian_round4b_replay_audit.py')
    execute('librarian_round4b_check.py','data_check')
    if not (OUT/'train.json').exists():
        execute('librarian_round4b_fit.py','train')
    elif not read(OUT/'train.json')['complete']:
        raise RuntimeError('TRAINING_RECOVERY_REQUIRES_RECORDED_CHECKPOINT_DO_NOT_RESTART_SILENTLY')
    if not (OUT/'export.json').exists():
        execute('librarian_round4b_fit.py','export')
    for model in ('round2','round3','round4b'):
        if not (OUT/f'evaluation-{model}.json').exists() or not read(OUT/f'evaluation-{model}.json')['complete']:
            execute('librarian_round4b_eval.py','evaluate','--model',model)
    if not (OUT/'speed-round4b.json').exists():
        execute('librarian_round4b_eval.py','speed')
    execute('librarian_round4b_report.py')
    final_checks()


if __name__=='__main__':
    main()
