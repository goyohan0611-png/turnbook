"""Product exchange storage vs the research reference and native core (exit 0 = equal)."""
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
import _isolate  # noqa: E402,F401
sys.path.insert(0, str(ROOT / 'research'))
from turnbook import librarian_units as product  # noqa: E402
from turnbook.librarian_tokenizer import CompactTokenizer  # noqa: E402
import librarian_units as reference  # noqa: E402

MODEL = ROOT / 'research/runs/librarian-base-compare/models/minilm/sentencepiece.bpe.model'
EXE = ROOT / 'native/core/target/release/examples/librarian_units_check.exe'


def native(case):
    p = subprocess.run([str(EXE), str(MODEL)], input=json.dumps(case).encode(),
                       capture_output=True, timeout=300,
                       creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))
    assert p.returncode == 0, p.stderr.decode('utf-8', 'replace')
    return json.loads(p.stdout)


def fixtures():
    yield {'sessions': [{'date': '2026-11-09', 'app': 'codex', 'project_folder': 'C:/demo',
                        'turns': [{'role': 'assistant', 'text': 'orphan'},
                                  {'role': 'user', 'text': '코드를 고쳐 줘 ' * 80},
                                  {'role': 'assistant', 'text': 'Done.\nDid: edited src/main.rs'},
                                  {'role': 'user', 'text': 'thanks'},
                                  {'role': 'user', 'text': 'Which date?'},
                                  {'role': 'assistant', 'text': 'Friday.'}]}]}
    yield {'sessions': [{'date': '2026-11-08', 'files_changed': ['a.py', 'a.py'], 'turns': [
        {'role': 'user', 'text': 'literal <s> text </s> <pad> <unk> <mask>!'},
        {'role': 'assistant', 'text': 'Did: read notes.md\nDid: 수정 한글.py\nDid: updated C:\\src\\a.ts\nDid: edited e\u0301.py ².rs',
         'files_changed': ['z.rs']}]}, {'date': '2026-11-09', 'turns': [
        {'role': 'user', 'text': ''}, {'role': 'assistant', 'text': 'Ｈｅｌｌｏ café e\u0301 🙂'}]}]}


def main():
    tok = CompactTokenizer(MODEL)
    count = 0
    for history in fixtures():
        expected, _ = reference.build_prepared_units(history, 'synthetic', tok)
        actual, _ = product.build_prepared_units(history, 'synthetic', tok)
        rust = native({'history': history, 'id': 'synthetic'})['units']
        assert actual == expected == rust, (expected, rust)
        assert all(len(tok.pieces(u['prepared_text'])) <= 96 for u in actual)
        count += len(actual)
    from turnbook.conversation_memory import ConversationMemoryStore
    base = Path(os.environ['TURNBOOK_HOME'])
    py, rs = base / 'python.sqlite', base / 'rust.sqlite'
    with ConversationMemoryStore(py) as store:
        for i, (role, text) in enumerate([('assistant','orphan'), ('user','Fix the code'),
                                         ('assistant','Did: edited main.rs'), ('user','한국어')]):
            store.record(dict(turn_id=str(i), client='codex', client_session_id='s', scope='s',
                              cwd='C:/demo', happened_at='2026-11-09T10:00:00',
                              known_at='2026-11-09T10:00:00', role=role, content_redacted=text,
                              raw_sha256=hashlib.sha256(text.encode()).hexdigest(), source_path='fake',
                              source_ordinal=i))
        store.db.backup(sqlite3.connect(rs))
        embed = lambda texts: [[float(len(t)), .5] for t in texts]
        assert product.backfill(store.db, tok, 'fixture', embed, 'fixture', paced=False) == 2
    assert native({'db': str(rs)})['count'] == 2
    def snapshot(path):
        with sqlite3.connect(path) as db:
            return {name: db.execute('SELECT * FROM '+name+' ORDER BY 1').fetchall()
                    for name in ('conversation_turns','conversation_turns_fts','librarian_units','librarian_unit_jobs','store_flags')}
    assert snapshot(py) == snapshot(rs), (snapshot(py), snapshot(rs))
    with ConversationMemoryStore(py) as store:
        originals = store.db.execute('SELECT * FROM conversation_turns').fetchall()
        store.db.execute('DELETE FROM librarian_units')
        store.db.execute("DELETE FROM store_flags WHERE name='librarian_seed'")
        store.db.commit()
        assert product.backfill(store.db, tok, 'fixture', embed, 'fixture', paced=False) == 2
        assert store.db.execute('SELECT * FROM conversation_turns').fetchall() == originals
        store.db.execute("DELETE FROM conversation_turns WHERE turn_id='2'")
        assert store.db.execute('SELECT count(*) FROM librarian_units').fetchone()[0] == 0
    print(f'PASS: {count} reference units; Python/Rust tables, JSON and float32 vector bytes equal')


if __name__ == '__main__':
    main()
