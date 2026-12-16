"""Isolated, sequential core before/after RSS and four-core-normalized save CPU."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
import _isolate  # noqa: E402,F401
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.core import Core  # noqa: E402
import psutil  # noqa: E402

ASSETS = ROOT/'.turnbook-handoff/rust-stage5-20261109/assets'
MODEL = 'onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx'
OUT = ROOT/'.turnbook-handoff/librarian-product/resources.json'


def profile():
    base=Path(tempfile.mkdtemp(prefix='turnbook-unit-resource-'))
    for k in ('HOME','USERPROFILE','APPDATA','LOCALAPPDATA','XDG_CONFIG_HOME','XDG_DATA_HOME',
              'XDG_CACHE_HOME','XDG_STATE_HOME','XDG_RUNTIME_DIR','XDG_CONFIG_DIRS','XDG_DATA_DIRS',
              'TURNBOOK_HOME'):
        p=base/k;p.mkdir();os.environ[k]=str(p)
    return Path(os.environ['TURNBOOK_HOME'])


def run(name, exe):
    home=profile()
    (home/'config.json').write_text(json.dumps({'core':True,'librarian_save':False}),encoding='utf-8')
    folder=home/'models/librarian';folder.mkdir(parents=True)
    for filename,source in (
        ('tokenizer.json',ROOT/'research/runs/librarian-model/round2-onnx/tokenizer.json'),
        ('model.int8.onnx',ROOT/'research/runs/librarian-model/round2-onnx/model.int8.onnx'),
        ('sentencepiece.bpe.model',ROOT/'research/runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model')):
        os.link(source,folder/filename)
    dbpath=home/'development.sqlite'
    with ConversationMemoryStore(dbpath):
        pass
    args=[str(exe),'--db',str(dbpath),'--model',MODEL,'--tokenizer',str(ASSETS/'model/tokenizer.json'),
          '--onnx',str(ASSETS/'model/onnx/model_q4.onnx'),'--librarian',str(folder)]
    child=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    core=Core(child,home/'core.json')
    try:
        proc=psutil.Process(child.pid)
        if hasattr(proc,'cpu_affinity'):
            available=proc.cpu_affinity();proc.cpu_affinity(available[:4])
        until=time.monotonic()+120
        while not core.info.exists():
            if child.poll() is not None:
                raise AssertionError(child.stderr.read().decode('utf-8','replace'))
            assert time.monotonic()<until
            time.sleep(.1)
        sample_texts=['한국어 프로젝트 설정을 고쳤습니다.', 'The release date is Friday.']
        embedded=core.embed(sample_texts)
        initial=proc.memory_info().rss
        cpu0=sum(proc.cpu_times()[:2]);began=time.monotonic();peak=initial
        with ConversationMemoryStore(dbpath) as s:
            for i in range(24):
                text=(f'프로젝트 설정 {i//2} 를 수정해 줘' if i%2==0 else
                      f'Updated setting {i//2}.\nDid: edited src/main.rs')
                s.record(dict(turn_id=f'synthetic-{i}',client='fixture',client_session_id='session',
                              scope='fixture',cwd=str(home/'workspace'),happened_at='2026-11-09T10:00:00',
                              known_at='2026-11-09T10:00:00',role='user' if i%2==0 else 'assistant',
                              content_redacted=text,raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                              source_path='synthetic-only',source_ordinal=i))
            before=[tuple(row) for row in s.db.execute('SELECT * FROM conversation_turns ORDER BY revision')]
        units=[]
        while True:
            peak=max(peak,proc.memory_info().rss)
            with sqlite3.connect(dbpath) as db:
                units=db.execute('SELECT prepared_text,vector FROM librarian_units ORDER BY id').fetchall()
                pending=db.execute('SELECT count(*) FROM librarian_unit_jobs').fetchone()[0]
            elapsed=time.monotonic()-began
            if elapsed>=12 and (name=='before' or (len(units)==12 and pending==0)):
                break
            assert elapsed<180,(name,len(units),pending)
            time.sleep(.1)
        cpu=sum(proc.cpu_times()[:2])-cpu0
        with sqlite3.connect(dbpath) as db:
            assert db.execute('SELECT * FROM conversation_turns ORDER BY revision').fetchall()==before
            labels=db.execute('SELECT count(*) FROM librarian_relations').fetchone()[0] if name=='after' else 0
        result={'wall_seconds':elapsed,'cpu_seconds':cpu,'four_core_average_percent':cpu/elapsed/4*100,
                'rss_before_save_bytes':initial,'rss_after_save_bytes':proc.memory_info().rss,
                'peak_save_rss_bytes':peak,'units':len(units),'relations_with_default_setting':labels}
        print(name,json.dumps(result),flush=True)
        return result,embedded,units
    finally:
        core.stop()
        child.stderr.close()


def main():
    assert not (ROOT/'.turnbook-handoff/training-running').exists()
    before,bvec,_=run('before',ROOT/'.turnbook-handoff/librarian-product/baseline-brain.exe')
    after,avec,units=run('after',ROOT/'native/core/target/release/turnbook-brain.exe')
    import numpy as np
    assert np.asarray(bvec,dtype='<f2').tobytes()==np.asarray(avec,dtype='<f2').tobytes()
    assert after['four_core_average_percent']<=10,after
    assert after['relations_with_default_setting']==0
    # Both core processes exited before loading the Python model reference.
    from turnbook.librarian_vectors import UnitEncoder
    from unittest import mock
    with mock.patch('turnbook.local_embedder.model_paths',return_value=(
            str(ASSETS/'model/tokenizer.json'),str(ASSETS/'model/onnx/model_q4.onnx'))):
        embedder=UnitEncoder(MODEL)
        for text,blob in units:
            vector=np.asarray(embedder.encode([text])[0],dtype='<f2').astype('<f4').tolist()
            assert struct.pack('<'+'f'*len(vector),*vector)==blob,'actual model vector bytes differ'
    result={'before':before,'after':after,'rss_delta_bytes':after['rss_after_save_bytes']-before['rss_after_save_bytes'],
            'existing_piece_precision_unchanged':True,'actual_unit_vector_bytes_equal':len(units)}
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('PASS: CPU <=10% of four cores; original rows/piece precision; actual unit vector bytes equal')


if __name__=='__main__':
    main()
