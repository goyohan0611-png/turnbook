"""Four save labels, persistence and real five-logit ONNX calls in both products."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
import _isolate  # noqa: E402,F401
from test_librarian_shelving import populate,fixture_score  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook import librarian_shelving as shelves  # noqa: E402
from turnbook import librarian  # noqa: E402
from unittest import mock  # noqa: E402


def native(db,**kwargs):
    exe=ROOT/'native/core/target/release/examples/librarian_shelving_check.exe'
    p=subprocess.run([str(exe)],input=json.dumps({'db':str(db),**kwargs}).encode(),capture_output=True,
                     timeout=120,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    assert p.returncode==0,p.stderr.decode('utf-8','replace')
    return json.loads(p.stdout)


def snapshot(path):
    with sqlite3.connect(path) as db:
        return {t:db.execute('SELECT * FROM '+t+' ORDER BY 1,2').fetchall()
                for t in ('librarian_relations','librarian_relation_jobs','librarian_units','conversation_turns')}


def main():
    root=Path(os.environ['TURNBOOK_HOME'])
    for real_model in (False,True):
        py,rs=(root/(f'{s}-{real_model}.sqlite') for s in ('python','rust'))
        with ConversationMemoryStore(py) as store:
            populate(store.db)
            with sqlite3.connect(rs) as target:
                store.db.backup(target)
            assert shelves.shelve(store.db,fixture_score,'fixture',active=False)==0
            assert native(rs,active=False)['count']==0
            assert snapshot(py)==snapshot(rs)
            kwargs={}
            score,model=fixture_score,'fixture'
            if real_model:
                import onnx
                from onnx import helper,TensorProto
                folder=root/'fixture-librarian';folder.mkdir(parents=True,exist_ok=True)
                weights=helper.make_tensor('values',TensorProto.FLOAT,[1,5],[0.,-1.,2.,1.,0.])
                graph=helper.make_graph([helper.make_node('Constant',[],['logits'],value=weights)],'fixture',
                    [helper.make_tensor_value_info('input_ids',TensorProto.INT64,[1,'tokens']),
                     helper.make_tensor_value_info('attention_mask',TensorProto.INT64,[1,'tokens'])],
                    [helper.make_tensor_value_info('logits',TensorProto.FLOAT,[1,5])])
                net=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)]);net.ir_version=10
                onnx.save(net,folder/'model.int8.onnx')
                shutil.copyfile(ROOT/'research/runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model',
                                folder/'sentencepiece.bpe.model')
                shelves.unload()
                with mock.patch('turnbook.librarian.folder',return_value=folder):
                    score,model=shelves.scorer()
                assert model==hashlib.sha256((folder/'model.int8.onnx').read_bytes()).hexdigest()
                kwargs={'model_folder':str(folder),'model_sha256':model}
            for _ in range(5):
                shelves.shelve(store.db,score,model,active=True,paced=False)
            rust=native(rs,active=True,**kwargs)
            assert rust['labels']==list(shelves.LABELS)
            assert rust['count']==(0 if real_model else 1)
            assert snapshot(py)==snapshot(rs),(snapshot(py),snapshot(rs))
            if real_model:
                assert not snapshot(py)['librarian_relations']
                librarian._loaded.clear()
                with mock.patch('turnbook.librarian_assets.verified',return_value=True), \
                        mock.patch('turnbook.librarian.folder',return_value=folder):
                    loaded=librarian._session()
                texts=['one prepared unit','another prepared unit']
                assert librarian._score(loaded,'query',texts)==[0.,0.]
                p=subprocess.run([str(ROOT/'native/core/target/release/examples/librarian_check.exe'),
                                  str(folder)],input=json.dumps({'question':'query',
                                  'turns':[{'librarian_text':t} for t in texts]}).encode(),
                                  capture_output=True,timeout=120,
                                  creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
                assert p.returncode==0,p.stderr.decode('utf-8','replace')
                assert json.loads(p.stdout)['scores']==[0.,0.]
    print('PASS: explicit OFF; only confident newer labels; byte-equal rows; real five-logit scoring')


if __name__=='__main__':
    main()
