"""Immutable memory-mapped token documents with replayable byte accounting.

Unlike a concatenated stream, sampling stays uniform over documents, matching
the small teaching sampler. EOT framing is added only to the selected document.
"""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def token_bytes(tokenizer):
    vocabulary = getattr(tokenizer, 'id_to_bytes', None)
    if vocabulary is None:
        vocabulary = tokenizer.vocab
    result = np.zeros(tokenizer.vocab_size, dtype=np.int64)
    for index, payload in vocabulary.items():
        result[index] = len(payload)
    result[tokenizer.eot_id] = 0
    return result


def write_token_documents(texts, tokenizer, directory, *, source):
    """Publish a complete store atomically; retain interrupted staging for inspection."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('token document output already exists')
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=directory.name + '.staging-', dir=directory.parent))
    manifest = _write_token_documents(texts, tokenizer, staging, source=source)
    staging.rename(directory)
    return manifest


def _write_token_documents(texts, tokenizer, directory, *, source):
    """Write ordinary token IDs, offsets, raw byte lengths, and immutable hashes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError('token document output must be empty')
    if tokenizer.vocab_size > 65536:
        raise ValueError('uint16 document storage requires vocabulary <= 65536')
    tokenizer.save(directory / 'tokenizer.json')
    offsets, raw_lengths = [0], []
    ordered = hashlib.sha256(b'drm-ordered-utf8-documents-v1\0')
    byte_lengths = token_bytes(tokenizer)
    with (directory / 'ids.bin').open('wb') as stream:
        for text in texts:
            if not text:
                raise ValueError('empty training documents must be removed before tokenization')
            raw = text.encode('utf-8')
            values = np.asarray(tokenizer.encode(text), dtype=np.int64)
            if (values < 0).any() or (values >= tokenizer.vocab_size).any() or (values == tokenizer.eot_id).any():
                raise ValueError('document contains invalid or special token IDs')
            if int(byte_lengths[values].sum()) != len(raw) or tokenizer.decode(values) != text:
                raise ValueError('tokenization is not a lossless raw-byte round trip')
            stream.write(values.astype('<u2').tobytes())
            offsets.append(offsets[-1] + len(values))
            raw_lengths.append(len(raw))
            ordered.update(len(raw).to_bytes(8, 'big'))
            ordered.update(raw)
    if len(offsets) == 1:
        raise ValueError('no documents')
    np.save(directory / 'offsets.npy', np.asarray(offsets, dtype=np.int64))
    np.save(directory / 'raw_bytes.npy', np.asarray(raw_lengths, dtype=np.int64))
    np.save(directory / 'token_bytes.npy', byte_lengths)
    files = ['ids.bin', 'offsets.npy', 'raw_bytes.npy', 'token_bytes.npy', 'tokenizer.json']
    manifest = {'schema_version': 1, 'split': 'train', 'source': source,
                'documents': len(raw_lengths), 'ordinary_tokens': offsets[-1],
                'raw_bytes': sum(raw_lengths), 'ordered_documents_sha256': ordered.hexdigest(),
                'eot_id': tokenizer.eot_id, 'vocab_size': tokenizer.vocab_size,
                'dtype': '<u2', 'files': {name: file_hash(directory / name) for name in files}}
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


class TokenDocumentStore:
    def __init__(self, directory, *, verify=True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        if self.manifest.get('schema_version') != 1 or self.manifest.get('split') != 'train':
            raise ValueError('expected schema-1 training document store')
        if verify:
            for name, digest in self.manifest['files'].items():
                if file_hash(self.directory / name) != digest:
                    raise ValueError(f'corrupt token document file: {name}')
        self.ids = np.memmap(self.directory / 'ids.bin', mode='r', dtype='<u2')
        self.offsets = np.load(self.directory / 'offsets.npy', mmap_mode='r')
        self.byte_lengths = np.load(self.directory / 'token_bytes.npy')
        self.eot_id = self.manifest['eot_id']
        self.fingerprint = file_hash(self.directory / 'manifest.json')
        if len(self.offsets) != self.manifest['documents'] + 1 or self.offsets[-1] != len(self.ids):
            raise ValueError('document offsets disagree with stored token count')
        if self.offsets[0] != 0 or np.any(np.diff(self.offsets) <= 0):
            raise ValueError('document offsets must be strictly increasing from zero')

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        return self.ids[self.offsets[index]:self.offsets[index + 1]]


class AccountedDocumentSampler:
    """DocumentSampler's draws, with memory mapping and per-window provenance."""
    def __init__(self, store, seed):
        self.store, self.eot_id = store, store.eot_id
        self.rng = np.random.default_rng(seed)
        self.samples = 0

    def next_batch(self, batch_size, context_length):
        x = np.full((batch_size, context_length), self.eot_id, dtype=np.int64)
        y = np.full_like(x, -100)
        records = []
        for row in range(batch_size):
            index = int(self.rng.integers(len(self.store)))
            doc = np.concatenate(([self.eot_id], self.store[index], [self.eot_id]))
            start = int(self.rng.integers(max(1, len(doc) - context_length)))
            window = doc[start:start + context_length + 1]
            count = len(window) - 1
            x[row, :count], y[row, :count] = window[:-1], window[1:]
            records.append([index, start, count])
            self.samples += 1
        return torch.from_numpy(x), torch.from_numpy(y), records

    def state_dict(self):
        return {'documents_sha256': self.store.fingerprint, 'rng': self.rng.bit_generator.state,
                'samples': self.samples, 'sampling': 'uniform document and full-window start; pad short documents'}

    def load_state_dict(self, state):
        if state['documents_sha256'] != self.store.fingerprint:
            raise ValueError('checkpoint belongs to different token documents')
        self.rng.bit_generator.state = state['rng']
        self.samples = state['samples']


def exact_target_batches(sampler, target_count, batch_size, context_length):
    """Collect exactly target_count scored targets, not padded/executed slots.

    Masking a final microbatch consumes its sampler draws; those unused rows
    are recorded as zero scored targets. This behavior is stable on resume.
    """
    if min(target_count, batch_size, context_length) <= 0:
        raise ValueError('target and batch sizes must be positive')
    batches, ledger, remaining = [], [], target_count
    content_bytes = slots = 0
    while remaining:
        x, y, records = sampler.next_batch(batch_size, context_length)
        positions = (y.flatten() != -100).nonzero().flatten()
        count = min(remaining, positions.numel())
        if count == 0:
            raise ValueError('sampler produced no targets')
        y.flatten()[positions[count:]] = -100
        for row, record in enumerate(records):
            valid = y[row][y[row] != -100].numpy()
            raw_bytes = int(sampler.store.byte_lengths[valid].sum())
            ledger.append(record + [len(valid), raw_bytes])
            content_bytes += raw_bytes
        batches.append((x, y))
        remaining -= count
        slots += y.numel()
    return batches, {'valid_targets': target_count, 'content_target_bytes': content_bytes,
                     'executed_positions': slots, 'sampled_windows': ledger,
                     'window_fields': ['document_index', 'start', 'available_targets', 'scored_targets', 'content_bytes']}
