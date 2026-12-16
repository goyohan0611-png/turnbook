"""Durable sequential recovery driver; local only, one heavy process at a time."""
from __future__ import annotations
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from librarian_round4b_data import HERE,ROOT,OUT,PRIVATE,read,rows,LABELS
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest


def execute(script,*args):
    state={'script':script,'arguments':list(args),'pid':os.getpid(),'status':'running','started_at':time.time()}
    write(OUT/'pipeline-state.json',state)
    print(json.dumps(state),flush=True)
    result=subprocess.run([sys.executable,'-u',str(HERE/script),*args],cwd=ROOT,env=os.environ,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    state.update(status='complete' if result.returncode==0 else 'failed',exit_code=result.returncode,finished_at=time.time())
    write(OUT/'pipeline-state.json',state)
    if result.returncode:raise RuntimeError('RECOVERY_STEP_FAILED_'+script)


def prepare():
    mined=read(OUT/'relation-mining.json')['statistics']
    inventory=read(OUT/'wildchat-complete-inventory.json')
    assert inventory['complete'] and mined['wildchat/shards_scanned']==inventory['target_shards'],'PINNED_WILDCHAT_INVENTORY_NOT_FULLY_SCANNED'
    assert mined['taskmaster/dialogues_scanned']==sum(read(OUT/'taskmaster-source.json')['counts'].values())
    assert mined['coding/trajectories_scanned']==sum(read(OUT/'coding-source.json')['counts'].values())
    assert mined['aihub/files_scanned']>0
    from librarian_round4b_check import data_check,regression
    data_check();regression()
    base=PRIVATE/'recovery-before-relation-mining'
    old=OUT/'train.json'
    if old.exists() and read(old).get('manifest_sha256')!=digest(OUT/'manifest.json'):
        # Keep interrupted history, including its initial/no-gain result.
        assert (base/'train.json').exists()
        old.rename(PRIVATE/'interrupted-pre-mining-train.json')
        for name in ('training-progress','training-resource'):
            path=OUT/(name+'.json')
            if path.exists():path.rename(PRIVATE/('interrupted-pre-mining-'+name+'.json'))
        write(OUT/'training-progress.json',{'stage':'recovered_data_ready','at':time.time()})
    p=OUT/'protocol.json'
    if p.exists() and read(p).get('version')!='round4b-20261110-v5-relation-recovery':
        assert (base/'protocol.json').exists()
        p.rename(PRIVATE/'pre-mining-protocol.json')
    from librarian_round4b_fit import protocol
    protocol()
    write(OUT/'training-data-ready.json',{'manifest_sha256':digest(OUT/'manifest.json'),
        'training_script_sha256':digest(HERE/'librarian_round4b_fit.py'),
        'protocol_sha256':digest(OUT/'protocol.json'),
        'resource_amendment_sha256':digest(OUT/'resource-amendment.json') if (OUT/'resource-amendment.json').exists() else None,
        'data_integrity_sha256':digest(OUT/'data-integrity.json'),'audit_sha256':digest(OUT/'audit.json'),
        'replay_audit_sha256':digest(OUT/'replay-audit.json'),'relation_coverage_sha256':digest(OUT/'relation-coverage.json'),
        'at':time.time(),'codex_calls_started':sum(x['status']=='started' for x in rows(PRIVATE/'calls.jsonl'))})


def checks():
    train=read(OUT/'train.json');settings=read(OUT/'protocol.json')
    assert train['complete'] and len(train['candidates'])==6
    assert all(v.get('complete') and v['checks'] and v['checks'][-1]['epoch_fraction']>=1 for v in train['candidates'].values())
    assert train['manifest_sha256']==digest(OUT/'manifest.json') and train['script_sha256']==digest(HERE/'librarian_round4b_fit.py')
    assert train['protocol_sha256']==digest(OUT/'protocol.json')
    assert not (ROOT/'.turnbook-handoff/training-running').exists()
    assert settings['max_uses_per_row_per_epoch']==3
    preflight=read(OUT/'sampling-preflight.json')
    assert all(e['max_uses_per_unique_row']<=3 for e in preflight['epochs'])
    resources=read(OUT/'training-resource.json')['samples']
    thread_map=settings.get('threads_by_initialization',{'round3':2,'original_base':2})
    assert resources and all(r['threads']==thread_map[r['candidate'].split('/')[0]] and r['batch']==4 and r['priority']==16384 for r in resources)
    if settings.get('resource_amendment_sha256'):
        amendment=read(OUT/'resource-amendment.json')
        assert settings['resource_amendment_sha256']==digest(OUT/'resource-amendment.json')
        assert amendment['current_candidate_restarted'] is False and amendment['manifest_sha256_unchanged']==train['manifest_sha256']
        assert amendment['batch_before']==amendment['batch_after']==amendment['effective_batch_before']==amendment['effective_batch_after']==4
        for key,state in train['candidates'].items():
            expected=amendment['previous_training_script_sha256'] if key.startswith('round3/') else train['script_sha256']
            assert state['training_script_sha256']==expected and state['threads']==thread_map[key.split('/')[0]]
            assert state['batch']==state['effective_batch']==4
    assert read(OUT/'data-integrity.json')['passed']
    audit=read(OUT/'audit.json');calls=rows(PRIVATE/'calls.jsonl')
    assert audit['calls']==dict(Counter(x['status'] for x in calls))
    assert sum(x['status']=='started' for x in calls)<=300
    assert all(not any(s.startswith('aihub') for s in x['source_counts']) for x in calls)
    public_fields=('call','status','source_counts','prompt_sha256','purpose','audit_method','at','exit_code','tool_events','usage')
    write(OUT/'audit-call-ledger.json',{'raw_text_included':False,'aihub_text_included':False,
        'calls_started':sum(x['status']=='started' for x in calls),
        'records':[{k:x[k] for k in public_fields if k in x}|{'item_count':len(x.get('item_ids',[]))} for x in calls]})
    for v in list(audit['cells'].values())+list(read(OUT/'replay-audit.json')['cells'].values()):
        assert v['sample_fraction']>=.02 and v['retained']==(v['agreement']>=.9)
    for state in train['candidates'].values():
        sv={k:n for k,n in state['actual_counts'].items() if k.startswith('save/')}
        assert sum(n for k,n in sv.items() if k.split('/')[1] in ('coding','round3_synthetic'))<=.3*sum(sv.values())
        rc=Counter()
        for k,n in sv.items():rc[k.split('/')[-1]]+=n
        assert len(rc)==4 and len(set(rc.values()))==1
    for name in ('round2','round3','round4b'):
        value=read(OUT/f'evaluation-{name}.json')
        assert value['complete'] and value['real_manifest_sha256']==digest(OUT/'manifest.json')
        assert value['evaluation_script_sha256']==digest(HERE/'librarian_round4b_eval.py')
        assert read(OUT/f'speed-{name}.json')['model_sha256']==value['model_sha256']
    assert read(OUT/'export.json')['complete'] and all(read(OUT/f'speed-{name}.json') for name in ('round2','round3','round4b'))
    selected=read(OUT/'evaluation-round4b.json')
    heldouts=('test','unseen','old_heldout','probe','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout')
    assert set(selected['relatedness_from_recall'])==set(heldouts)
    for split in heldouts:
        cells=selected['splits'][split]['save']
        if cells.get('all',{}).get('n'):assert any(k.startswith('source:') for k in cells)
        for cell in selected['relatedness_from_recall'][split].values():
            assert cell['used_for_training_or_selection'] is False
            if cell['same_task_n'] and cell['unrelated_n']:
                assert 0<=cell['auc']<=1 and 0<=cell['best_threshold_accuracy']<=1
            else:assert cell['auc'] is None and cell['best_threshold_accuracy'] is None
    polarity=read(OUT/'relatedness-polarity.json')
    assert polarity['complete'] and set(polarity['splits'])==set(heldouts)
    assert polarity['model_sha256']==selected['model_sha256']
    assert polarity['evaluation_sha256']==digest(OUT/'evaluation-round4b.json')
    assert polarity['manifest_sha256']==train['manifest_sha256']
    assert polarity['script_sha256']==digest(HERE/'librarian_round4b_relatedness.py')
    for cells in polarity['splits'].values():
        for cell in cells.values():
            assert cell['used_for_training_or_selection'] is False
            if cell['raw_auc'] is not None:
                assert abs(cell['raw_auc']+cell['reversed_auc']-1)<1e-10
                assert cell['best_direction_accuracy']>=cell['higher_threshold_accuracy']
                assert cell['best_direction_accuracy']>=cell['lower_threshold_accuracy']
    quantization=read(OUT/'quantization-check.json')
    assert quantization['complete'] and quantization['used_to_reselect_or_retrain'] is False
    assert quantization['int8_model_sha256']==selected['model_sha256']
    assert quantization['manifest_sha256']==train['manifest_sha256']
    assert quantization['script_sha256']==digest(HERE/'librarian_round4b_quantization_check.py')
    assert abs(quantization['fp32_score_delta_from_training'])<.005,'FP32_EXPORT_SELECTION_METRIC_DRIFT'
    write(OUT/'final-checks.json',{'passed':True,'six_candidates_trained':True,'max_repeat_per_epoch':3,
        'heldout_group_overlap':0,'aihub_external_text_calls':0,'codex_calls_started':sum(x['status']=='started' for x in calls),
        'resource_samples':len(resources),'threads_by_initialization':thread_map,'effective_batch':4,
        'priority':'BelowNormal','training_marker_removed':True,
        'heldout_source_language_relation_breakdown':True,'recall_only_relatedness_diagnostic':True,
        'recall_polarity_checked':True,'fp32_dev_export_checked':True,
        'int8_dev_score_delta_from_fp32':quantization['int8_score_delta_from_fp32'],
        'complete_at':time.time(),'published':False,'raw_text_in_git':False,
        'scripts':{p.name:digest(p) for p in HERE.glob('librarian_round4b_*.py')}})


def main():
    lower();os.environ['PYTHONIOENCODING']='utf-8'
    assert read(OUT/'relation-mining.json')['complete']
    if not (OUT/'relation-coverage.json').exists():execute('librarian_round4b_mining_audit.py')
    prepare()
    try:finished=(OUT/'train.json').exists() and read(OUT/'train.json')['complete']
    except (ValueError,OSError):finished=False
    if not (OUT/'train.json').exists() and not (OUT/'weights/resume.pt').exists():execute('librarian_round4b_fit.py','train')
    elif not finished:
        marker=ROOT/'.turnbook-handoff/training-running'
        if marker.exists():
            import psutil
            assert not psutil.pid_exists(read(marker)['pid']),'TRAINER_STILL_ALIVE'
            marker.unlink()
        execute('librarian_round4b_fit.py','train','--resume')
    if not (OUT/'export.json').exists():execute('librarian_round4b_fit.py','export')
    for model in ('round2','round3','round4b'):
        if not (OUT/f'evaluation-{model}.json').exists() or not read(OUT/f'evaluation-{model}.json')['complete']:
            execute('librarian_round4b_eval.py','evaluate','--model',model)
    if not (OUT/'relatedness-polarity.json').exists() or not read(OUT/'relatedness-polarity.json')['complete']:
        execute('librarian_round4b_relatedness.py')
    if not (OUT/'quantization-check.json').exists() or not read(OUT/'quantization-check.json')['complete']:
        execute('librarian_round4b_quantization_check.py')
    for model in ('round2','round3','round4b'):
        if not (OUT/f'speed-{model}.json').exists():execute('librarian_round4b_eval.py','speed','--model',model)
    execute('librarian_round4b_report.py')
    checks()
    write(OUT/'pipeline-state.json',{'status':'complete','at':time.time(),'local_only':True})


if __name__=='__main__':main()
