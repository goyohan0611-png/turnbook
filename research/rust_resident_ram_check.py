"""Isolated sequential real-core RAM/CPU measurement, plus Python/Rust lifecycle equality."""
from pathlib import Path
import gc
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
import _isolate  # noqa: E402,F401
from turnbook import librarian, librarian_assets as assets  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.core import Core  # noqa: E402
import psutil  # noqa: E402

SOURCE=ROOT/'research/runs/librarian-units-round3-20261109'
ASSETS=ROOT/'.turnbook-handoff/rust-stage5-20261109/assets'
OUT=ROOT/'research/librarian_resident_metrics.json'
MODEL='onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx'
MINUTES=.1  # six seconds exercises exactly the production idle timer; default remains ten minutes


def profile():
    root=Path(tempfile.mkdtemp(prefix='turnbook-round3-resident-'))
    for key in ('HOME','USERPROFILE','APPDATA','LOCALAPPDATA','XDG_CONFIG_HOME','XDG_DATA_HOME',
                'XDG_CACHE_HOME','XDG_STATE_HOME','XDG_RUNTIME_DIR','XDG_CONFIG_DIRS','XDG_DATA_DIRS',
                'TURNBOOK_HOME'):
        path=root/key;path.mkdir();os.environ[key]=str(path)
    home=Path(os.environ['TURNBOOK_HOME'])
    (home/'config.json').write_text(json.dumps(dict(core=True,librarian_save=True,
        librarian_idle_minutes=MINUTES)),encoding='utf-8')
    folder=assets.folder();folder.mkdir(parents=True)
    for entry in assets.MANIFEST['files']:
        name=entry['name']
        origin=SOURCE/(name if name=='export.json' else 'weights/onnx/'+name)
        os.link(origin,folder/name)
    assert assets.verified(folder)
    return home,folder


def run(name,exe,pair):
    home,folder=profile()
    dbpath=home/'development.sqlite'
    with ConversationMemoryStore(dbpath):
        pass
    args=[str(exe),'--db',str(dbpath),'--model',MODEL,'--tokenizer',str(ASSETS/'model/tokenizer.json'),
          '--onnx',str(ASSETS/'model/onnx/model_q4.onnx'),'--librarian',str(folder)]
    child=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    core=Core(child,home/'core.json')
    result={}
    try:
        proc=psutil.Process(child.pid)
        if hasattr(proc,'cpu_affinity'):
            proc.cpu_affinity(proc.cpu_affinity()[:4])
        until=time.monotonic()+120
        while not core.info.exists():
            assert child.poll() is None,child.stderr.read().decode('utf-8','replace')
            assert time.monotonic()<until,'core startup timeout'
            time.sleep(.1)
        embedded=core.embed(['fixture text for existing piece precision'])
        time.sleep(3)
        idle=proc.memory_info().rss
        states=[]
        if name=='after':
            states.append(core.ask(op='librarian_status')['resident']['ready'])
            core.context('hello',now='2026-11-10T12:00:00',timeout=10)
            try:
                core.rank('q',[],timeout=2)
            except RuntimeError:
                pass
            states.append(core.ask(op='librarian_status')['resident']['ready'])
            assert states==[False,False],'unneeded hook loaded librarian'
        question,texts=pair
        began=time.monotonic()
        first_seconds=None
        while True:
            try:
                scores=core.rank(question,texts,timeout=60)
                break
            except RuntimeError as error:
                assert name=='after' and str(error) in ('no_librarian','librarian_busy'),str(error)
                if first_seconds is None:
                    first_seconds=time.monotonic()-began
                assert time.monotonic()-began<120
                time.sleep(.1)
        if name=='after':
            states.append(core.ask(op='librarian_status')['resident']['ready'])
            assert first_seconds is not None and first_seconds<1.5,'first need blocked on load'
        stop=threading.Event()
        peak=[proc.memory_info().rss]
        def sample():
            while not stop.wait(.01):
                peak[0]=max(peak[0],proc.memory_info().rss)
        sampler=threading.Thread(target=sample);sampler.start()
        try:
            for _ in range(3):
                assert core.rank(question,texts,timeout=60)==scores
                peak[0]=max(peak[0],proc.memory_info().rss)
        finally:
            stop.set();sampler.join()
        time.sleep(MINUTES*60+3)
        after_unload=proc.memory_info().rss
        if name=='after':
            states.append(core.ask(op='librarian_status')['resident']['ready'])
            assert states==[False,False,True,False],states
        # Save workload: all 24 originals and their bytes must survive derived work unchanged.
        cpu0=sum(proc.cpu_times()[:2]);began=time.monotonic();save_peak=after_unload
        with ConversationMemoryStore(dbpath) as store:
            for i in range(24):
                text=(f'The project release date is November {11+i//2}, replacing the previous date.'
                      if i%2==0 else f'Updated the project release date to November {11+i//2}.')
                store.record(dict(turn_id=f'synthetic-{i}',client='fixture',client_session_id='session',
                    scope='fixture',cwd=str(home/'workspace'),happened_at=f'2026-11-10T10:{i:02}:00',
                    known_at=f'2026-11-10T10:{i:02}:00',role='user' if i%2==0 else 'assistant',
                    content_redacted=text,raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    source_path='synthetic-only',source_ordinal=i))
            original=[tuple(r) for r in store.db.execute('SELECT * FROM conversation_turns ORDER BY revision')]
        last_report=-10
        while True:
            elapsed=time.monotonic()-began
            save_peak=max(save_peak,proc.memory_info().rss)
            with sqlite3.connect(dbpath) as db:
                units=db.execute('SELECT count(*) FROM librarian_units').fetchone()[0]
                pending=db.execute('SELECT count(*) FROM librarian_unit_jobs').fetchone()[0]
                relations=db.execute('SELECT count(*) FROM librarian_relation_jobs').fetchone()[0]
            if elapsed-last_report>=10:
                print(name,'save',round(elapsed,1),'units',units,'pending',pending,relations,flush=True)
                last_report=elapsed
            if units==12 and pending==relations==0:
                break
            assert elapsed<180,(name,units,pending,relations)
            time.sleep(.1)
        cpu=sum(proc.cpu_times()[:2])-cpu0
        with sqlite3.connect(dbpath) as db:
            assert db.execute('SELECT * FROM conversation_turns ORDER BY revision').fetchall()==original
            labels=dict(db.execute('SELECT label,count(*) FROM librarian_relations GROUP BY label'))
            if name=='after':
                assert set(labels)<={'newer_value'},labels
        time.sleep(MINUTES*60+3)
        result=dict(executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
            rss_idle_bytes=idle,rss_during_recall_bytes=peak[0],rss_after_unload_bytes=after_unload,
            rss_after_save_unload_bytes=proc.memory_info().rss,peak_save_rss_bytes=save_peak,
            save_wall_seconds=elapsed,save_cpu_seconds=cpu,four_core_average_percent=cpu/elapsed/4*100,
            original_rows_preserved=len(original),derived_units=units,labels=labels,
            lifecycle=states,first_need_fallback_seconds=first_seconds)
        print(name,json.dumps(result),flush=True)
        return result,scores,embedded,folder
    finally:
        core.stop();child.stderr.close()


def python_lifecycle(folder,pair):
    """Reference cache really loads, expires, then reloads the same round-3 model."""
    from unittest import mock
    librarian._loaded.clear()
    states=[False]
    with mock.patch.object(librarian,'folder',return_value=folder):
        assert librarian.scores_here('q',[]) is None
        states.append('session' in librarian._loaded)
        loaded=librarian._session()
        assert loaded is not None
        states.append('session' in librarian._loaded)
        expected=librarian._score(loaded,*pair)
        del loaded
        librarian._loaded['used_at']=time.monotonic()-601
        assert librarian.expire_idle()
        states.append('session' in librarian._loaded)
        gc.collect()
        reloaded=librarian._session()
        assert librarian._score(reloaded,*pair)==expected
        del reloaded
        librarian._loaded.clear()
        gc.collect()
    return states,expected


def main():
    assert not (ROOT/'.turnbook-handoff/training-running').exists()
    row=next(json.loads(line) for line in (SOURCE/'recall.jsonl').read_text('utf-8').splitlines()
             if json.loads(line)['split']=='dev')
    pair=(row['candidates'][0]['first'],[c['second'] for c in row['candidates'][:10]])
    before,bscore,bembed,_=run('before',ROOT/'.turnbook-handoff/librarian-round3-product/before-brain.exe',pair)
    after,ascore,aembed,folder=run('after',ROOT/'native/core/target/release/turnbook-brain.exe',pair)
    # Both native processes have exited before loading the Python reference.
    states,expected=python_lifecycle(folder,pair)
    import numpy as np
    assert np.asarray(bscore,dtype='<f4').tobytes()==np.asarray(ascore,dtype='<f4').tobytes()
    assert np.asarray(bembed,dtype='<f2').tobytes()==np.asarray(aembed,dtype='<f2').tobytes()
    assert states==after['lifecycle']==[False,False,True,False]
    assert max(abs(a-b) for a,b in zip(expected,ascore,strict=True))<.0001
    assert after['four_core_average_percent']<=10,after
    assert after['rss_after_unload_bytes']<after['rss_during_recall_bytes'],after
    report=dict(model_sha256=assets.MANIFEST['files'][0]['sha256'],
        idle_minutes_default=10,idle_minutes_measured=MINUTES,affinity_logical_cores=4,
        before=before,after=after,python_rust_lifecycle_equal=True,
        native_recall_float32_bytes_equal=True,existing_piece_float16_bytes_equal=True)
    OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS: actual idle/recall/unload RSS; save CPU <=10% of four cores; lifecycle/rows/vector bytes equal')


if __name__=='__main__':
    main()
