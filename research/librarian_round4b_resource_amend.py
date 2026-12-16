"""Apply the coordinator's CPU amendment only after the active trial finishes.

The watcher suspends our trainer at a completed-candidate boundary. The apply
step preserves the completed trials, replaces their no-longer-needed optimizer
checkpoint with a small boundary checkpoint, and starts no model itself.
"""
from __future__ import annotations
import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import time

from librarian_round4b_data import HERE,ROOT,OUT,PRIVATE,read
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest

BACKUP=PRIVATE/'before-physical-core-amendment'
RECEIPT=PRIVATE/'physical-core-boundary.json'
MARKER=ROOT/'.turnbook-handoff/training-running'


def watch():
    import psutil
    assert not RECEIPT.exists(),'BOUNDARY_ALREADY_ARMED'
    marker=read(MARKER)
    assert marker['owner']=='librarian-round4b-20261110'
    trainer=psutil.Process(marker['pid']);created=trainer.create_time()
    parent=psutil.Process(read(OUT/'pipeline-state.json')['pid'])
    receipt={'status':'watching','pid':trainer.pid,'created':created,
        'parent_pid':parent.pid,'parent_created':parent.create_time(),'at':time.time()}
    write(RECEIPT,receipt)
    stamp=None
    while trainer.is_running() and trainer.create_time()==created:
        path=OUT/'train.json'
        current=path.stat().st_mtime_ns
        if current!=stamp:
            stamp=current
            log=read(path)
            states=log['candidates']
            if states.get('round3/full',{}).get('complete'):
                assert all(states.get('round3/'+c,{}).get('complete') for c in ('head_only','top3','full'))
                assert not any(k.startswith('original_base/') for k in states),'NEXT_TRIAL_ALREADY_CHECKPOINTED'
                assert read(MARKER)['pid']==trainer.pid
                trainer.suspend()
                receipt.update(status='suspended_at_completed_candidate_boundary',at=time.time(),
                    completed_candidates=list(states),train_sha256=digest(path),
                    completed_full_epoch=states['round3/full']['checks'][-1]['epoch_fraction'])
                write(RECEIPT,receipt)
                print(json.dumps(receipt),flush=True)
                return
        time.sleep(.25)
    raise RuntimeError('TRAINER_EXITED_BEFORE_BOUNDARY')


def apply():
    import psutil
    receipt=read(RECEIPT);assert receipt['status']=='suspended_at_completed_candidate_boundary'
    trainer=psutil.Process(receipt['pid'])
    assert trainer.create_time()==receipt['created'] and read(MARKER)['pid']==trainer.pid
    assert digest(OUT/'train.json')==receipt['train_sha256']
    original=read(BACKUP/'identity.json');old=read(BACKUP/'protocol.json')
    assert original['manifest_sha256']==digest(OUT/'manifest.json')
    assert digest(OUT/'protocol.json')==original['protocol_sha256']
    log=read(OUT/'train.json')
    assert all(v.get('complete') for v in log['candidates'].values()) and len(log['candidates'])==3
    assert log['script_sha256']==original['fit_sha256']
    physical=psutil.cpu_count(logical=False)
    assert physical and physical>=2
    new_script=digest(HERE/'librarian_round4b_fit.py')
    assert new_script!=original['fit_sha256']
    patch=''.join(difflib.unified_diff((BACKUP/'librarian_round4b_fit.py').read_text(encoding='utf-8').splitlines(True),
        (HERE/'librarian_round4b_fit.py').read_text(encoding='utf-8').splitlines(True),
        fromfile='before-resource-amendment.py',tofile='after-resource-amendment.py'))
    old_tree=ast.parse((BACKUP/'librarian_round4b_fit.py').read_text(encoding='utf-8'))
    new_tree=ast.parse((HERE/'librarian_round4b_fit.py').read_text(encoding='utf-8'))
    unchanged={}
    for name in ('balanced_epoch','training_rows','selection','dev_predict','checked_data','export'):
        dumps=[ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)) for tree in (old_tree,new_tree)]
        assert dumps[0]==dumps[1],'LEARNING_OR_EVAL_FUNCTION_CHANGED_'+name
        unchanged[name]=hashlib.sha256(dumps[0].encode()).hexdigest()
    amendment={'complete':True,'authorized_message_id':'msg_9d223e67e204','applied_at':time.time(),
        'activate_after':'round3/full','next_candidate':'original_base/head_only',
        'physical_cores':physical,'logical_cores':psutil.cpu_count(),
        'threads_before':2,'threads_after':physical,'batch_before':4,'batch_after':4,
        'effective_batch_before':4,'effective_batch_after':4,'gradient_accumulation_steps':1,
        'priority':'BelowNormal','current_candidate_restarted':False,
        'completed_candidates_preserved':receipt['completed_candidates'],
        'completed_full_epoch':receipt['completed_full_epoch'],
        'manifest_sha256_unchanged':original['manifest_sha256'],
        'previous_training_script_sha256':original['fit_sha256'],'training_script_sha256':new_script,
        'previous_protocol_sha256':original['protocol_sha256'],
        'previous_train_log_sha256':receipt['train_sha256'],'code_diff':patch,
        'unchanged_function_ast_sha256':unchanged,
        'method':'completed-trial boundary handoff; no current-trial restart; same batch, LR, data, optimizer and stopping rules'}
    write(OUT/'resource-amendment.json',amendment)
    amended=old|{'resource_amendment_sha256':digest(OUT/'resource-amendment.json'),
        'threads_by_initialization':{'round3':2,'original_base':physical},
        'resource_policy':'user-authorized physical cores from original_base onward; batch and effective batch remain 4'}
    assert {k:v for k,v in amended.items() if k not in ('resource_amendment_sha256','threads_by_initialization','resource_policy')}==old
    write(OUT/'protocol.json',amended)
    from librarian_round4b_fit import protocol,save_resume
    assert protocol()==amended,'RESOURCE_ONLY_PROTOCOL_CHANGE_MISMATCH'
    # This is our suspended process, after its current trial was completed.
    trainer.kill();trainer.wait(timeout=15)
    try:
        parent=psutil.Process(receipt['parent_pid']);assert parent.create_time()==receipt['parent_created']
        parent.wait(timeout=15)
    except psutil.NoSuchProcess:pass
    write(PRIVATE/'physical-core-stopped-pipeline.json',read(OUT/'pipeline-state.json'))
    assert not psutil.pid_exists(receipt['pid'])
    if MARKER.exists():
        assert read(MARKER)['pid']==receipt['pid'];MARKER.unlink()
    for state in log['candidates'].values():
        state.update(training_script_sha256=original['fit_sha256'],threads=2,batch=4,effective_batch=4)
    log.update(script_sha256=new_script,protocol_sha256=digest(OUT/'protocol.json'),
        threads_by_initialization=amended['threads_by_initialization'],effective_batch=4,
        resource_amendments=[{k:v for k,v in amendment.items() if k!='code_diff'}])
    ready=read(BACKUP/'training-data-ready.json')
    ready.update(training_script_sha256=new_script,protocol_sha256=digest(OUT/'protocol.json'),
        resource_amendment_sha256=digest(OUT/'resource-amendment.json'),resource_amended_at=time.time())
    write(OUT/'training-data-ready.json',ready)
    weights=OUT/'weights';checkpoint=weights/'resume.pt';archived=weights/'resume-pre-physical-cores.pt'
    assert checkpoint.resolve().is_relative_to(weights.resolve()) and not archived.exists()
    checkpoint.rename(archived)
    import torch
    torch.set_num_threads(2)
    save_resume(torch,checkpoint,{'boundary_only':True,'key':'original_base/head_only','epoch':0,'next_step':0,
        'manifest_sha256':log['manifest_sha256'],'log':log})
    write(OUT/'train.json',log)
    write(OUT/'training-resource.json',{'samples':log['resource_samples'],'resource_amendments':log['resource_amendments']})
    receipt.update(status='applied',applied_at=time.time(),amendment_sha256=digest(OUT/'resource-amendment.json'))
    write(RECEIPT,receipt)
    print(json.dumps({'applied':True,'current_trial_restarted':False,'next_threads':physical,'effective_batch':4}),flush=True)


if __name__=='__main__':
    lower();parser=argparse.ArgumentParser();parser.add_argument('action',choices=['watch','apply'])
    globals()[parser.parse_args().action]()
