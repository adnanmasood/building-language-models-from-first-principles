"""Recover the already-frozen evaluation bytes, never select a new split.

Run from the extracted study-source directory with datasets installed. This
helper lives outside src/tools/tests so it does not alter the sealed runner.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
EXPECTED = {
    'fineweb': '9b1678f1a4d209ddba92dbd7cc9ea317b48fe2e4fbf6a41f4798b21ef2355ff1',
    'tinystories': 'd12c50ee49d60f30751e3093b29663c580eee0663abc3d62a5ba991b360ae2c5',
}


def restore(name, output_root, max_rows):
    from datasets import load_dataset
    manifest = json.loads((HERE / f'{name}-heldout-manifest.json').read_text())
    target = output_root / name / 'documents.jsonl'
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != EXPECTED[name]:
            raise ValueError(f'{name}: existing frozen file differs; refusing replacement')
        print(f'{name}: existing document file verified')
        return
    requested = [row['sha256'] for row in manifest['documents']]
    if len(requested) != len(set(requested)):
        raise ValueError('frozen document identities must be unique')
    wanted, found = set(requested), {}
    source = manifest['source']
    kwargs = dict(split=source['split'], revision=source['revision'], streaming=True)
    if 'subset' in source:
        kwargs['name'] = source['subset']
    stream = load_dataset(source['dataset'], **kwargs)
    for index, row in enumerate(stream):
        if index >= max_rows:
            raise ValueError('bounded source scan exhausted before frozen identities were recovered')
        text = row.get('text')
        if not isinstance(text, str):
            continue
        key = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if key in wanted:
            found[key] = text
        if len(found) == len(wanted):
            break
    if len(found) != len(wanted):
        raise ValueError('pinned source did not contain every frozen document')
    texts = [found[key] for key in requested]
    for text, record in zip(texts, manifest['documents']):
        if len(text.encode('utf-8')) != record['bytes']:
            raise ValueError('frozen byte count differs')
    content = ''.join(texts).encode('utf-8')
    if len(content) != manifest['actual_bytes'] or hashlib.sha256(content).hexdigest() != manifest['sha256']:
        raise ValueError('ordered raw content differs')
    payload = ''.join(json.dumps({'text': text}, ensure_ascii=False) + '\n' for text in texts).encode('utf-8')
    if hashlib.sha256(payload).hexdigest() != EXPECTED[name]:
        raise ValueError('frozen JSONL serialization differs')
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='documents-', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f'{name}: restored {len(texts)} exact frozen documents, {len(content)} source bytes; SHA256 passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', choices=['all', *EXPECTED], default='all')
    parser.add_argument('--output-root', type=Path, default=Path('data/heldout'))
    parser.add_argument('--max-source-rows', type=int, default=100000)
    args = parser.parse_args()
    if args.max_source_rows < 1:
        parser.error('max-source-rows must be positive')
    for name in EXPECTED if args.corpus == 'all' else [args.corpus]:
        restore(name, args.output_root, args.max_source_rows)
