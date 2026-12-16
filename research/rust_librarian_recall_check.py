"""SentencePiece/HF IDs on every base-comparison input; product recall score parity."""
from pathlib import Path
import json
import os
import subprocess
import sys

from rust_librarian_units_check import ROOT, MODEL, native, fixtures


def main():
    import numpy as np
    from tokenizers import Tokenizer
    from turnbook import librarian, librarian_units
    from turnbook.librarian_tokenizer import CompactTokenizer
    base = ROOT / 'research/runs/librarian-base-compare'
    dataset = json.loads((base / 'dataset.json').read_text(encoding='utf-8'))
    pairs = [(row['query'], c['text']) for row in dataset['recall'] for c in row['candidates']]
    pairs += [(row['query'], row['text']) for row in dataset['save']]
    pairs += [(f[task], text) for f in dataset['speed'].values()
              for task in ('recall', 'save') for text in f['candidates']]
    pairs += [(s, s[::-1]) for s in ('', ' ', 'abc\tdef\n한국어 test',
                                   'literal <s> text </s> <pad> <unk> <mask>!',
                                   'Ｈｅｌｌｏ café e\u0301 🙂', 'same length ' * 100)]
    hf = Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    compact = CompactTokenizer(MODEL)
    checked = 0
    for maximum in (128, 256, 512):
        hf.enable_truncation(maximum)
        compact.enable_truncation(maximum)
        rust = native({'pairs': pairs, 'maximum': maximum})['ids']
        for (a, b), ids in zip(pairs, rust, strict=True):
            expected = hf.encode(a, b).ids
            assert expected == compact.encode(a, b).ids == ids, (a[:100], b[:100], maximum)
            checked += 1
    print(f'PASS: {checked} Rust/SentencePiece/HF pair IDs (all comparison inputs, 128/256/512)')
    compact.enable_truncation(128)
    folder = librarian.folder()
    folder.mkdir(parents=True)
    import shutil
    run = ROOT / 'research/runs/librarian-units-round3-20261109'
    for name, source in [('sentencepiece.bpe.model', run/'weights/onnx/sentencepiece.bpe.model'),
                         ('model.int8.onnx',run/'weights/onnx/model.int8.onnx'),
                         ('export.json',run/'export.json')]:
        shutil.copyfile(source, folder / name)
    loaded = librarian._session()
    assert loaded is not None
    units, _ = librarian_units.build_prepared_units(next(fixtures()), 'synthetic', compact)
    texts = [u['prepared_text'] for u in units]
    turns = [{'librarian_text': text} for text in texts]
    exe = ROOT / 'native/core/target/release/examples/librarian_check.exe'
    for question in ('코드를 무엇으로 고쳤어?', 'Which date?', 'request ' * 100):
        python = librarian._score(loaded, question, texts)
        p = subprocess.run([str(exe), str(folder)],
                           input=json.dumps({'question': question, 'turns': turns}).encode(),
                           capture_output=True, timeout=300,
                           creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))
        assert p.returncode == 0, p.stderr.decode('utf-8', 'replace')
        actual = json.loads(p.stdout)
        assert actual['texts'] == texts
        assert max(abs(a-b) for a,b in zip(python, actual['scores'], strict=True)) < .0001
        assert np.asarray(python,dtype='<f4').tobytes() == np.asarray(
            actual['scores'],dtype='<f4').tobytes(), 'recall float32 bytes differ'
        assert sorted(range(len(texts)), key=lambda i:-python[i]) == sorted(
            range(len(texts)), key=lambda i:-actual['scores'][i])
    print('PASS: prepared unit text, Korean/English/long query scores and order; TOP=10 TOKENS=128')
    assert librarian.TOP == 10 and librarian.TOKENS == 128


if __name__ == '__main__':
    main()
