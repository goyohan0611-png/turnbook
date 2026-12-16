"""Existing prepared units, missing round-3 assets: first real save comparison installs them."""
from pathlib import Path
import gc
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
import _isolate  # noqa: E402,F401
from test_librarian_shelving import populate  # noqa: E402
from turnbook import librarian_assets as assets, librarian_shelving as shelves  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.core import Core  # noqa: E402
from rust_librarian_shelving_check import snapshot  # noqa: E402

SOURCE=ROOT/'research/runs/librarian-units-round3-20261109'
ASSETS=ROOT/'.turnbook-handoff/rust-stage5-20261109/assets'
MODEL='onnx-community/embeddinggemma-300m-ONNX@onnx/model_q4.onnx'


def profile():
    root=Path(tempfile.mkdtemp(prefix='turnbook-save-bootstrap-'))
    for key in ('HOME','USERPROFILE','APPDATA','LOCALAPPDATA','XDG_CONFIG_HOME','XDG_DATA_HOME',
                'XDG_CACHE_HOME','XDG_STATE_HOME','XDG_RUNTIME_DIR','XDG_CONFIG_DIRS','XDG_DATA_DIRS',
                'TURNBOOK_HOME'):
        path=root/key;path.mkdir();os.environ[key]=str(path)
    home=Path(os.environ['TURNBOOK_HOME'])
    (home/'config.json').write_text(json.dumps({'core':True,'librarian_save':True}),encoding='utf-8')
    source=home/'release-source';source.mkdir()
    for entry in assets.MANIFEST['files']:
        name=entry['name']
        origin=SOURCE/(name if name=='export.json' else 'weights/onnx/'+name)
        os.link(origin,source/name)
    os.environ['TURNBOOK_LIBRARIAN_SOURCE']=str(source)
    dbpath=home/'development.sqlite'
    with ConversationMemoryStore(dbpath) as store:
        populate(store.db)
        maximum=store.db.execute('SELECT max(revision) FROM conversation_turns').fetchone()[0]
        store.db.execute("INSERT OR REPLACE INTO store_flags VALUES('librarian_seed',?)",(str(maximum),))
        store.db.commit()
        assert not store.db.execute('SELECT 1 FROM librarian_unit_jobs').fetchone()
        original=[tuple(r) for r in store.db.execute('SELECT * FROM conversation_turns ORDER BY 1')]
    assert not assets.folder().exists()
    return home,dbpath,original


def main():
    home,py,original=profile()
    with ConversationMemoryStore(py) as store:
        score,pin=shelves.scorer()
        assert shelves._save_cache is None and not assets.folder().exists()
        assert shelves.shelve(store.db,score,pin,active=True,paced=False)==0
        assert shelves._save_cache is None and not assets.folder().exists()
        for _ in range(4):
            shelves.shelve(store.db,score,pin,active=True,paced=False)
        assert assets.verified(assets.folder())
        assert not store.db.execute('SELECT 1 FROM librarian_relation_jobs').fetchone()
        assert original==[tuple(r) for r in store.db.execute('SELECT * FROM conversation_turns ORDER BY 1')]
    expected=snapshot(py)
    del score
    shelves.unload();gc.collect()  # native model starts only after the reference is released
    home,rs,original=profile()
    child=subprocess.Popen([str(ROOT/'native/core/target/release/turnbook-brain.exe'),
        '--db',str(rs),'--model',MODEL,'--tokenizer',str(ASSETS/'model/tokenizer.json'),
        '--onnx',str(ASSETS/'model/onnx/model_q4.onnx')],
        stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
        creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    core=Core(child,home/'core.json')
    try:
        until=time.monotonic()+120
        while not core.info.exists():
            assert child.poll() is None,child.stderr.read().decode('utf-8','replace')
            assert time.monotonic()<until,'native startup timeout'
            time.sleep(.1)
        until=time.monotonic()+90
        while True:
            with sqlite3.connect(rs) as db:
                pending=db.execute('SELECT count(*) FROM librarian_relation_jobs').fetchone()[0]
            if pending==0:
                break
            assert time.monotonic()<until,('save bootstrap stalled',pending)
            time.sleep(.1)
        assert assets.verified(assets.folder())
        assert core.ask(op='librarian_status')['resident']['ready'] is False
        with sqlite3.connect(rs) as db:
            assert original==db.execute('SELECT * FROM conversation_turns ORDER BY 1').fetchall()
        assert expected==snapshot(rs),'Python/native save effects differ after missing-assets bootstrap'
    finally:
        core.stop();child.stderr.close()
    print('PASS: prepared DB + absent assets; first unit loads nothing; save alone installs pinned assets; byte-equal rows; no recall model load')


if __name__=='__main__':
    main()
