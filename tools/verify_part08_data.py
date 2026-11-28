"""Independent full token/UTF-8/boundary/overlap audit of the committed corpus."""
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import tiktoken
from drm import part08_preparation as prep
from drm.data.shard import file_sha256
from drm.part08 import FixedStream, HORIZON, TARGETS_PER_UPDATE, EOT
from drm.train.target_budget import atomic_json


def check_document(record):
    raw, expected = record
    tokens = np.frombuffer(raw, dtype='<u2').tolist()
    payload = prep.ENCODER.decode_bytes(tokens)
    assert len(payload) == expected['bytes']
    assert hashlib.sha256(payload).hexdigest() == expected['sha256']
    text = payload.decode('utf-8', errors='strict')
    assert prep.document_hash(text) not in prep.EXACT
    assert not (prep.ngram_hashes(text, 13) & prep.GRAMS)
    assert prep.ENCODER.encode_ordinary(text) == tokens
    return len(payload), len(tokens) + 1


def main():
    start = time.perf_counter()
    evaluation = prep.frozen_evaluation()
    folder = Path('data/train-full-horizon')
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text())
    assert manifest['evaluation_screen'] == evaluation
    assert manifest['required_horizon_targets'] == HORIZON * TARGETS_PER_UPDATE
    stream = FixedStream(path)
    receipts, _, offset, counts = prep.recover(folder)
    assert offset == manifest['tokens'] and dict(counts) == manifest['counts']
    assert offset - 1 >= HORIZON * TARGETS_PER_UPDATE
    assert stream.read(0, 1)[0] == EOT
    seen, position, content_bytes, targets = set(), 1, 0, 0
    for item in manifest['receipts']:
        assert file_sha256(folder / item['file']) == item['sha256']
    previous = None
    for receipt in receipts:
        if previous is None or receipt['source_file'] != previous['source_file']:
            assert receipt['source_row_start'] == 0 and receipt['source_batch'] == 0
            if previous is not None:
                assert receipt['source_file'] > previous['source_file']
        else:
            assert receipt['source_row_start'] == previous['source_row_start'] + previous['source_rows']
            assert receipt['source_batch'] == previous['source_batch'] + 1
        previous = receipt
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context('spawn'),
                             initializer=prep.initialize_worker, initargs=(prep.GRAMS, prep.EXACT)) as pool:
        for receipt in receipts:
            pending = []
            last_row = receipt['source_row_start'] - 1
            for line in (folder / receipt['documents_file']).open():
                doc = json.loads(line)
                assert doc['start'] == position
                assert doc['sha256'] not in seen
                seen.add(doc['sha256'])
                assert last_row < doc['source_row'] < receipt['source_row_start'] + receipt['source_rows']
                last_row = doc['source_row']
                tokens = stream.read(position, doc['tokens'] + 1)
                assert tokens[-1] == EOT and (tokens[:-1] < EOT).all()
                pending.append((tokens[:-1].astype('<u2').tobytes(), doc))
                position += len(tokens)
            for byte_count, target_count in pool.map(check_document, pending, chunksize=16):
                content_bytes += byte_count
                targets += target_count
            assert position == receipt['offset_after']
            if receipt['index'] % 20 == 0:
                print(json.dumps({'verified_blocks': receipt['index']+1, 'documents': len(seen), 'targets': targets}), flush=True)
    assert position == offset and len(seen) == counts['accepted']
    assert content_bytes == counts['content_bytes'] and targets == counts['targets'] == offset-1
    output = {'status': 'passed', 'manifest_sha256': file_sha256(path), 'all_shard_hashes_passed': True,
        'all_receipt_hashes_passed': True, 'all_document_token_byte_roundtrips_passed': True,
        'accepted_document_exact_duplicates': 0, 'accepted_evaluation_exact_matches': 0,
        'accepted_evaluation_13gram_matches': 0, 'document_boundaries_and_source_order_passed': True,
        'documents': len(seen), 'source_bytes': content_bytes, 'scorable_targets': targets,
        'token_payload_bytes': offset*2, 'required_full_horizon_targets': HORIZON*TARGETS_PER_UPDATE,
        'rejections_and_counts': dict(counts), 'evaluation_screen': evaluation,
        'elapsed_seconds': time.perf_counter()-start}
    atomic_json(Path('results/part08/preparation-verification.json'), output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    main()
