import hashlib
import json
import random
from pathlib import Path


def document_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def ordered_documents_hash(documents):
    """Bind bytes, order, and document boundaries used by causal evaluation."""
    digest = hashlib.sha256(b'drm-ordered-utf8-documents-v1\0')
    for text in documents:
        raw = text.encode('utf-8')
        digest.update(len(raw).to_bytes(8, 'big'))
        digest.update(raw)
    return digest.hexdigest()


def split_documents(documents, validation_fraction=0.1, seed=42):
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must lie strictly between zero and one')
    unique = {document_hash(text): text for text in documents if text}
    keys = sorted(unique)
    if len(keys) < 2:
        raise ValueError('need at least two unique nonempty documents')
    random.Random(seed).shuffle(keys)
    n = min(len(keys) - 1, max(1, round(len(keys) * validation_fraction)))
    return [unique[k] for k in keys[n:]], [unique[k] for k in keys[:n]]


def freeze_heldout(documents, directory, target_bytes=1_000_000, source=None):
    """Freeze complete documents up to a target. Never claim an exact rounded byte count."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    selected, size = [], 0
    for text in documents:
        n = len(text.encode('utf-8'))
        if not n:
            continue
        if selected and size + n > target_bytes:
            break
        selected.append(text)
        size += n
        if size >= target_bytes:
            break
    if not selected:
        raise ValueError('no heldout documents')
    raw = ''.join(selected).encode('utf-8')
    manifest = {'schema_version': 1, 'source': source or {}, 'target_bytes': target_bytes,
                'actual_bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                'documents': [{'sha256': document_hash(t), 'bytes': len(t.encode('utf-8'))} for t in selected],
                'serialization': 'raw document concatenation; boundaries stored in documents.jsonl',
                'scoring': 'EOT input at start; content and terminal EOT scored once; contexts reset'}
    target = directory / 'manifest.json'
    serialized = json.dumps(manifest, indent=2, sort_keys=True) + '\n'
    if target.exists() and target.read_text() != serialized:
        raise ValueError('refusing to replace an immutable heldout manifest')
    (directory / 'text.txt').write_bytes(raw)
    (directory / 'documents.jsonl').write_text(''.join(json.dumps({'text': t}, ensure_ascii=False) + '\n' for t in selected))
    target.write_text(serialized)
    return selected, manifest


def verify_disjoint(train, validation):
    overlap = {document_hash(t) for t in train} & {document_hash(t) for t in validation}
    if overlap:
        raise ValueError(f'{len(overlap)} exact document hashes overlap')
    return True

