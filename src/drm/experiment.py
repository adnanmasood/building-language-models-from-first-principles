"""Shared experiment inputs and auditable artifact publication."""
import hashlib
import json
from pathlib import Path
import torch
from .data import fixtures
from .data.split import verify_disjoint, document_hash, ordered_documents_hash
from .tokenizers import CharTokenizer, BPETokenizer
from .provenance import write_json


def read_documents(path):
    with Path(path).open() as stream:
        return [json.loads(line)['text'] for line in stream if line.strip()]


def load_tokenizer(path):
    data = json.loads(Path(path).read_text())
    return (CharTokenizer if data['type'] == 'character' else BPETokenizer).load(path)


def load_corpus(config, root):
    root = Path(root)
    tier = config.get('tier', 'smoke')
    data = config.get('data', {})
    if tier == 'smoke' and not data.get('train_jsonl'):
        train, validation = fixtures.TRAIN, fixtures.VALIDATION
        source = {'kind': 'original smoke fixture', 'publication_eligible': False}
    else:
        if not data.get('train_jsonl') or not data.get('validation_jsonl'):
            raise ValueError('lesson/spark runs require explicit prepared train_jsonl and validation_jsonl')
        train = read_documents(root / data['train_jsonl'])
        validation = read_documents(root / data['validation_jsonl'])
        source = {'kind': data.get('dataset', 'prepared corpus'), 'publication_eligible': True,
                  'train_path': data['train_jsonl'], 'validation_path': data['validation_jsonl']}
        if data.get('manifest'):
            source['manifest'] = json.loads((root / data['manifest']).read_text())
    verify_disjoint(train, validation)
    tokenizer = load_tokenizer(root / data['tokenizer']) if data.get('tokenizer') else CharTokenizer.from_texts(train, byte_fallback=True)
    metadata = dict(source, train_documents=len(train), validation_documents=len(validation),
                    train_bytes=sum(len(t.encode('utf-8')) for t in train),
                    validation_bytes=sum(len(t.encode('utf-8')) for t in validation),
                    validation_sha256=hashlib.sha256(''.join(validation).encode('utf-8')).hexdigest(),
                    validation_documents_sha256=ordered_documents_hash(validation),
                    train_document_hashes_sha256=hashlib.sha256(''.join(sorted(document_hash(t) for t in train)).encode()).hexdigest(),
                    vocab_size=tokenizer.vocab_size)
    return train, validation, tokenizer, metadata


def save_episode_result(record, metrics, title):
    result = record.finish(metrics)
    part, tier = record.config['part'], record.config['tier']
    folder = record.root / 'results' / f'part{part:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f'latest-{tier}.json', result)
    text = f'# {title}\n\nRun: `{record.run_id}`. Tier: **{tier}**.\n\n'
    if tier == 'smoke':
        text += 'This is an offline pipeline/correctness demonstration. It is not publication training evidence.\n\n'
    text += '```json\n' + json.dumps(result, indent=2, ensure_ascii=False, default=str) + '\n```\n'
    (folder / f'results-{tier}.md').write_text(text)
    return result


def seed_all(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

