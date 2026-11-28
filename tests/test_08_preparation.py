"""Crash-after-commit replay, exact deduplication, screening and corruption rejection."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken
from drm.data.shard import file_sha256
from drm.part08 import FixedStream


def test_preparation_restart_and_tamper(tmp_path, monkeypatch):
    from drm import part08_preparation as prep
    monkeypatch.chdir(tmp_path)
    reference = tmp_path / 'raw.parquet'
    texts = [f'Unique document number {i} is a tiny test.' for i in range(17000)]
    texts[1] = texts[0]
    texts[2] = 'heldout document'
    texts[3] = ' '.join(str(i) for i in range(20))
    pq.write_table(pa.table({'text': texts}), reference)
    refs = tmp_path / 'data/references'
    refs.mkdir(parents=True)
    source = {'repo': 'test/fineweb-edu', 'repo_type': 'dataset', 'revision': 'fixture',
              'files': [{'path': 'source.parquet', 'size': reference.stat().st_size,
                         'lfs_sha256': file_sha256(reference)}]}
    (refs / 'pins.json').write_text(json.dumps({'assets': [source]}))
    monkeypatch.setattr(prep, 'HORIZON', 1)
    monkeypatch.setattr(prep, 'TARGETS_PER_UPDATE', 100000)
    monkeypatch.setattr(prep, 'hf_hub_download', lambda *a, **kw: reference)
    def evaluation():
        prep.ENCODER = tiktoken.get_encoding('gpt2')
        prep.EXACT = {prep.document_hash(texts[2])}
        prep.GRAMS = prep.ngram_hashes(texts[3])
        return {'tokenizer_sha256': 'fixture'}
    monkeypatch.setattr(prep, 'frozen_evaluation', evaluation)
    monkeypatch.setattr(sys, 'argv', ['prepare', '--workers', '2'])
    original = prep.atomic_json
    def interruption(path, value):
        original(path, value)
        if path.name == 'receipt-00000.json':
            raise RuntimeError('injected interruption after commit')
    monkeypatch.setattr(prep, 'atomic_json', interruption)
    with pytest.raises(RuntimeError, match='injected'):
        prep.main()
    folder = tmp_path / 'data/train-full-horizon'
    first = (folder / 'shard-00000.bin').read_bytes()
    monkeypatch.setattr(prep, 'atomic_json', original)
    prep.main()
    assert first == (folder / 'shard-00000.bin').read_bytes()
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['counts']['duplicate'] == 1
    assert manifest['counts']['evaluation_exact'] == 1
    assert manifest['counts']['evaluation_13gram'] == 1
    assert manifest['scorable_targets'] >= 100000
    stream = FixedStream(folder / 'manifest.json')
    assert stream.read(0, 3)[0] == 50256
    committed = (folder / 'manifest.json').read_bytes()
    prep.main()
    assert (folder / 'manifest.json').read_bytes() == committed
    with (folder / 'shard-00000.bin').open('r+b') as f:
        f.write(b'\x00\x00')
    with pytest.raises(ValueError, match='committed artifact differs'):
        prep.main()
