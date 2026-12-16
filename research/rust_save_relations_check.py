"""Round-3 calibrated decisions, advisory rows and recall preference are identical."""
from pathlib import Path
import gc
import json
import os
import sqlite3
import subprocess
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import _isolate  # noqa: E402,F401
from turnbook import librarian_shelving as shelves  # noqa: E402
from turnbook.conversation_memory import ConversationMemoryStore  # noqa: E402
from turnbook.librarian_assets import MANIFEST  # noqa: E402
from test_librarian_shelving import populate, fixture_score  # noqa: E402
from rust_librarian_shelving_check import native as shelve_native, snapshot  # noqa: E402

SOURCE = ROOT / "research/runs/librarian-units-round3-20261109"


def native(case):
    p = subprocess.run([str(ROOT / "native/core/target/release/examples/save_relations_check.exe")],
                       input=json.dumps(case).encode(), capture_output=True, timeout=120,
                       creationflags=getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0))
    assert p.returncode == 0, (p.returncode,p.stdout,p.stderr.decode("utf-8","replace"))
    return json.loads(p.stdout)


def main():
    import numpy as np
    report = json.loads((ROOT / "research/librarian_newer_value_metrics.json").read_text("utf-8"))
    logits = [r["logits"] for r in report["evaluated"]]
    actual = native({"logits":logits})
    assert actual["threshold"] == shelves.THRESHOLD == report["threshold"]
    assert actual["selected"] == [shelves.selected(v) for v in logits]
    home = Path(os.environ["TURNBOOK_HOME"])
    py,rs = home/"py.sqlite",home/"rs.sqlite"
    with ConversationMemoryStore(py) as store:
        populate(store.db)
        original = [tuple(r) for r in store.db.execute("SELECT * FROM conversation_turns ORDER BY 1")]
        with sqlite3.connect(rs) as target:
            store.db.backup(target)
        assert shelves.shelve(store.db,fixture_score,"fixture",active=False) == 0
        assert shelve_native(rs,active=False)["count"] == 0
        assert snapshot(py) == snapshot(rs)
        for _ in range(5):
            shelves.shelve(store.db,fixture_score,"fixture",active=True,paced=False)
        assert shelve_native(rs,active=True)["count"] == 1
        assert snapshot(py) == snapshot(rs)
        assert original == [tuple(r) for r in store.db.execute("SELECT * FROM conversation_turns ORDER BY 1")]
        # Use the actual pin to make these labels eligible for recall preference.
        pin = MANIFEST["files"][0]["sha256"]
        store.db.execute("UPDATE librarian_relations SET model_sha256=?",(pin,));store.db.commit()
        with sqlite3.connect(rs) as target:
            target.execute("UPDATE librarian_relations SET model_sha256=?",(pin,))
        for ids in ((0,2,1),(0,1),(0,2),(1,0,2),tuple(range(12))):
            turns = [{"turn_id":str(i)} for i in ids]
            assert native({"db":str(rs),"turns":turns})["turns"] == shelves.prefer_newer(store.db,turns)
        store.db.execute("UPDATE librarian_relations SET new_source_sha256='stale'");store.db.commit()
        with sqlite3.connect(rs) as target:
            target.execute("UPDATE librarian_relations SET new_source_sha256='stale'")
        turns = [{"turn_id":"0"},{"turn_id":"1"}]
        assert native({"db":str(rs),"turns":turns})["turns"] == shelves.prefer_newer(store.db,turns) == turns
    # Actual product save scoring against the frozen data, one resident model at a time.
    rows = [json.loads(line) for line in (SOURCE / "save.jsonl").read_text("utf-8").splitlines()]
    pairs = [(r["first"],r["second"]) for label in shelves.LABELS for r in
             [next(r for r in rows if r["split"]=="dev" and r["label"]==label)]]
    folder = SOURCE / "weights/onnx"
    shelves.unload()
    with mock.patch("turnbook.librarian.folder",return_value=folder):
        score,_ = shelves.scorer()
        expected = [score(a,b) for a,b in pairs]
    del score
    shelves.unload()
    gc.collect()
    actual = native({"model_folder":str(folder),"pairs":pairs})
    assert max(abs(a-b) for row,other in zip(expected,actual["logits"],strict=True)
               for a,b in zip(row,other,strict=True)) < .0001
    assert np.asarray(expected,dtype='<f4').tobytes() == np.asarray(
        actual['logits'],dtype='<f4').tobytes(), 'save float32 bytes differ'
    assert actual["selected"] == [shelves.selected(v) for v in expected]
    print(f"PASS: {len(logits)} frozen decisions; byte-equal DB rows/originals; bounded newer preference; actual round3 save scores")


if __name__ == "__main__":
    main()
