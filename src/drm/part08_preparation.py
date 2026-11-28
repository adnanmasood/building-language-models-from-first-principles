"""Restartable, whole-document FineWeb prefix sufficient for the full 20N horizon.

Each source batch commits token bytes, document accounting, rejection records,
and a receipt last. On restart committed bytes are rehashed and unfinished files
are preserved under an orphan name before deterministic replay. No training data
is sampled with replacement. Raw public parquet remains in the download cache.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import uuid
import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download
from drm.data.shard import file_sha256
from drm.eval.contamination import document_hash, ngram_hashes
from drm.part08 import HORIZON, TARGETS_PER_UPDATE, EOT, hellaswag_fields
from drm.train.target_budget import atomic_json

GRAMS = set()
EXACT = set()
ENCODER = None


def initialize_worker(grams: set, exact: set) -> None:
    global GRAMS, EXACT, ENCODER
    GRAMS, EXACT = grams, exact
    ENCODER = tiktoken.get_encoding('gpt2')


def process_document(record: tuple) -> tuple:
    index, text, digest = record
    if digest in EXACT:
        return index, digest, 'evaluation_exact', None, len(text.encode()), 0
    matches = len(ngram_hashes(text, 13) & GRAMS)
    if matches:
        return index, digest, 'evaluation_13gram', None, len(text.encode()), matches
    ids = ENCODER.encode_ordinary(text)
    if EOT in ids:
        raise ValueError('ordinary tokenizer emitted EOT')
    return index, digest, 'accepted', np.asarray(ids + [EOT], dtype='<u2').tobytes(), len(text.encode()), 0


def frozen_evaluation() -> dict:
    global GRAMS, EXACT, ENCODER
    ENCODER = tiktoken.get_encoding('gpt2')
    assert ENCODER.n_vocab == 50257 and ENCODER.eot_token == EOT
    files = {'fineweb': ('9b1678f1a4d209ddba92dbd7cc9ea317b48fe2e4fbf6a41f4798b21ef2355ff1', 970, 4648929),
             'tinystories': ('d12c50ee49d60f30751e3093b29663c580eee0663abc3d62a5ba991b360ae2c5', 1278, 999513)}
    texts, info = [], {}
    for name, (expected, count, byte_count) in files.items():
        path = Path(f'data/heldout/{name}/documents.jsonl')
        assert file_sha256(path) == expected
        rows = [json.loads(line)['text'] for line in path.open()]
        assert len(rows) == count and sum(len(s.encode()) for s in rows) == byte_count
        targets = sum(len(ENCODER.encode_ordinary(s)) + 1 for s in rows)
        if name == 'fineweb':
            assert targets == 1000085
        info[name] = {'sha256': expected, 'documents': count, 'bytes': byte_count, 'targets': targets}
        texts.extend(rows)
    hs_path = Path('data/references/hellaswag/data/validation-00000-of-00001.parquet')
    rows = pq.read_table(hs_path).to_pylist()
    assert len(rows) == 10042
    for row in rows:
        context, endings, _ = hellaswag_fields(row)
        texts.extend([row['ctx'], *row['endings'], *[row['ctx'] + ' ' + s for s in row['endings']],
                      context, *endings, *[context + s for s in endings]])
    info['hellaswag'] = {'sha256': file_sha256(hs_path), 'validation_rows': len(rows),
                          'settings': 'zero shot; all four choices; raw and normalized benchmark text screened'}
    for text in texts:
        EXACT.add(document_hash(text))
        GRAMS.update(ngram_hashes(text, 13))
    info['screening'] = {'n': 13, 'evaluation_exact_texts': len(EXACT), 'evaluation_unique_ngrams': len(GRAMS),
        'policy': 'exclude any exact evaluation document or any matching normalized 13-word gram',
        'limits': 'Exact Unicode casefolded word ngrams only; excludes punctuation, no cross-document grams; '
                  'does not rule out paraphrases, translations, short or semantic overlap; may exclude boilerplate.',
        'implementation_sha256': file_sha256('src/drm/eval/contamination.py')}
    tokenizer = {'name': 'published tiktoken gpt2', 'version': tiktoken.__version__, 'vocab_size': 50257,
                 'eot_id': EOT, 'ordinary_encoding': True, 'pattern': ENCODER._pat_str,
                 'mergeable_ranks_sha256': hashlib.sha256(b''.join(
                     len(k).to_bytes(4, 'little') + k + v.to_bytes(4, 'little')
                     for k, v in sorted(ENCODER._mergeable_ranks.items(), key=lambda x: x[1]))).hexdigest()}
    atomic_json(Path('data/references/tokenizer-identity.json'), tokenizer)
    info['tokenizer_sha256'] = file_sha256('data/references/tokenizer-identity.json')
    return info


def recover(folder: Path) -> tuple:
    receipts, seen, offset, counters = [], set(), 0, Counter()
    for path in sorted(folder.glob('receipt-*.json')):
        r = json.loads(path.read_text())
        if r['index'] != len(receipts) or r['offset_before'] != offset:
            raise ValueError('receipt gap or token offset mismatch')
        for item in r['files']:
            p = folder / item['file']
            if p.stat().st_size != item['bytes'] or file_sha256(p) != item['sha256']:
                raise ValueError(f'committed artifact differs: {p}')
        with (folder / r['source_hashes_file']).open() as f:
            seen.update(line.strip() for line in f)
        offset = r['offset_after']
        counters.update(r['counts'])
        receipts.append(r)
    return receipts, seen, offset, counters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    folder = Path('data/train-full-horizon')
    folder.mkdir(parents=True, exist_ok=True)
    evaluation = frozen_evaluation()
    atomic_json(folder / 'evaluation-screen.json', evaluation)
    pins = json.loads(Path('data/references/pins.json').read_text())
    source = next(a for a in pins['assets'] if a['repo'].endswith('fineweb-edu'))
    source_files = sorted([f for f in source['files'] if f['path'].endswith('.parquet')], key=lambda x: x['path'])
    receipts, seen, offset, counts = recover(folder)
    print(json.dumps({'stage': 'recovered', 'commits': len(receipts), 'tokens': offset,
                      'seen_documents': len(seen), 'screen': evaluation}), flush=True)
    target = HORIZON * TARGETS_PER_UPDATE
    start = time.monotonic()
    if not args.verify_only and offset - 1 < target:
        completed = {(r['source_file'], r['source_batch']) for r in receipts}
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                                   initializer=initialize_worker, initargs=(GRAMS, EXACT))
        try:
            for entry in source_files:
                if offset - 1 >= target:
                    break
                print(json.dumps({'stage': 'download', 'file': entry['path'], 'bytes': entry['size']}), flush=True)
                raw = Path(hf_hub_download(source['repo'], entry['path'], repo_type='dataset',
                    revision=source['revision'], token=False))
                assert raw.stat().st_size == entry['size'] and file_sha256(raw) == entry['lfs_sha256']
                parquet = pq.ParquetFile(raw)
                row_start = 0
                for batch_index, batch in enumerate(parquet.iter_batches(batch_size=8192, columns=['text'], use_threads=False)):
                    if offset - 1 >= target:
                        break
                    strings = batch.column('text').to_pylist()
                    if (entry['path'], batch_index) in completed:
                        row_start += len(strings)
                        continue
                    index = len(receipts)
                    paths = [folder / f'{kind}-{index:05d}.{ext}' for kind, ext in
                             [('shard', 'bin'), ('documents', 'jsonl'), ('source-hashes', 'txt'), ('rejections', 'jsonl')]]
                    for p in paths:
                        for existing in [p, p.with_suffix(p.suffix + '.tmp')]:
                            if existing.exists():
                                existing.rename(existing.with_name(existing.name + '.orphan-' + uuid.uuid4().hex))
                    pending, batch_hashes, rejected, stats = [], [], [], Counter()
                    for i, text in enumerate(strings):
                        stats['source_rows'] += 1
                        if not isinstance(text, str) or not text.strip():
                            stats['empty'] += 1
                            continue
                        digest = document_hash(text)
                        if digest in seen:
                            stats['duplicate'] += 1
                            rejected.append({'source_row': row_start+i, 'sha256': digest, 'reason': 'duplicate'})
                            continue
                        seen.add(digest)
                        batch_hashes.append(digest)
                        pending.append((row_start+i, text, digest))
                    before = offset
                    docs = []
                    temp = paths[0].with_suffix('.bin.tmp')
                    with temp.open('wb') as output:
                        if offset == 0:
                            output.write(np.asarray([EOT], dtype='<u2').tobytes())
                            offset = 1
                        for row_index, digest, reason, token_bytes, content_bytes, matches in pool.map(process_document, pending, chunksize=16):
                            if offset - 1 >= target:
                                # Complete source batch is screened; only an ordered whole-document prefix is retained.
                                stats['after_horizon_not_retained'] += 1
                                continue
                            stats[reason] += 1
                            if reason != 'accepted':
                                rejected.append({'source_row': row_index, 'sha256': digest, 'reason': reason,
                                                 'matching_ngrams': matches})
                                continue
                            size = len(token_bytes) // 2
                            docs.append({'sha256': digest, 'start': offset, 'tokens': size - 1,
                                         'source_row': row_index, 'bytes': content_bytes})
                            output.write(token_bytes)
                            offset += size
                            stats['content_bytes'] += content_bytes
                            stats['targets'] += size
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temp, paths[0])
                    paths[1].write_text(''.join(json.dumps(d, separators=(',', ':')) + '\n' for d in docs))
                    paths[2].write_text(''.join(d + '\n' for d in batch_hashes))
                    paths[3].write_text(''.join(json.dumps(d, separators=(',', ':')) + '\n' for d in rejected))
                    artifacts = []
                    for p in paths:
                        with p.open('rb') as f:
                            os.fsync(f.fileno())
                        artifacts.append({'file': p.name, 'bytes': p.stat().st_size, 'sha256': file_sha256(p)})
                    receipt = {'index': index, 'source_file': entry['path'], 'source_sha256': entry['lfs_sha256'],
                        'source_batch': batch_index, 'source_row_start': row_start, 'source_rows': len(strings),
                        'offset_before': before, 'offset_after': offset, 'counts': dict(stats), 'files': artifacts,
                        'source_hashes_file': paths[2].name, 'documents_file': paths[1].name}
                    atomic_json(folder / f'receipt-{index:05d}.json', receipt)
                    with (folder / f'receipt-{index:05d}.json').open('rb') as f:
                        os.fsync(f.fileno())
                    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
                    os.fsync(fd)
                    os.close(fd)
                    receipts.append(receipt)
                    counts.update(stats)
                    row_start += len(strings)
                    print(json.dumps({'stage': 'committed', 'blocks': len(receipts), 'targets': offset-1,
                        'required_targets': target, 'counts': dict(counts), 'seconds_this_launch': time.monotonic()-start}), flush=True)
        finally:
            pool.shutdown(wait=True)
    receipts, _, offset, counts = recover(folder)
    if offset - 1 < target:
        raise ValueError(f'Insufficient verified unique corpus: {offset - 1} < {target}')
    manifest = {'schema_version': 1, 'dtype': 'uint16', 'byte_order': 'little', 'vocab_size': 50257,
        'eot_id': EOT, 'split': 'train', 'tokens': offset, 'scorable_targets': offset-1,
        'required_horizon_targets': target, 'targets_per_update': TARGETS_PER_UPDATE,
        'source': source, 'counts': dict(counts), 'evaluation_screen': evaluation,
        'packing': 'one initial EOT; each complete ordinary document plus terminal EOT shared as next input start',
        'ordering': 'lexicographic pinned parquet path, physical row order, first eligible exact-unique whole documents reaching horizon',
        'repetition': False, 'tokenizer_sha256': evaluation['tokenizer_sha256'],
        'shards': [dict(r['files'][0], tokens=r['files'][0]['bytes']//2) for r in receipts if r['files'][0]['bytes']],
        'documents': [{'file': r['documents_file'], 'sha256': r['files'][1]['sha256']} for r in receipts],
        'receipts': [{'file': f'receipt-{r["index"]:05d}.json',
                      'sha256': file_sha256(folder / f'receipt-{r["index"]:05d}.json')} for r in receipts]}
    path = folder / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        atomic_json(path, manifest)
    print(json.dumps({'status': 'verified', 'manifest_sha256': file_sha256(path),
                      'targets': offset-1, 'counts': dict(counts)}), flush=True)


if __name__ == '__main__':
    main()
