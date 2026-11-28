"""Explicit public-dataset preparation with pinned revisions and document provenance."""
from collections import deque
import json
from pathlib import Path
from .split import document_hash, freeze_heldout, verify_disjoint
from ..provenance import write_json


def prepare_names(directory, revision=None):
    """Pin Karpathy's public SSA-derived teaching names file and retain its license."""
    import hashlib
    import ssl
    import urllib.request
    import certifi
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'names.txt').exists():
        raise FileExistsError('refusing to overwrite names data')
    def fetch(url):
        request = urllib.request.Request(url, headers={'User-Agent': 'drm-lm-data-preparation'})
        with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
            return response.read()
    from urllib.parse import quote
    revision = json.loads(fetch('https://api.github.com/repos/karpathy/makemore/commits/' + quote(revision or 'master', safe='')))['sha']
    base = f'https://raw.githubusercontent.com/karpathy/makemore/{revision}'
    raw, license_text = fetch(base + '/names.txt'), fetch(base + '/LICENSE')
    names = raw.decode('utf-8').splitlines()
    if not names or any(not name or any(c not in 'abcdefghijklmnopqrstuvwxyz' for c in name) for name in names):
        raise ValueError('expected nonempty lowercase ASCII names')
    (directory / 'names.txt').write_bytes(raw)
    (directory / 'LICENSE.source').write_bytes(license_text)
    result = {'source': 'https://github.com/karpathy/makemore', 'revision': revision,
              'upstream_attribution': 'SSA 2018 names, as described by the source README',
              'names': len(names), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
              'repository_license': 'MIT', 'use': 'separate 27-symbol names illustration; not the TinyStories scoreboard'}
    write_json(directory / 'manifest.json', result)
    return result


def prepare_tinystories(directory, train_documents=2000, heldout_bytes=1_000_000, revision=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    repo = 'roneneldan/TinyStories'
    revision = HfApi().dataset_info(repo, revision=revision).sha
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    validation_stream = load_dataset(repo, split='validation', streaming=True, revision=revision)
    validation, manifest = freeze_heldout((r['text'] for r in validation_stream), directory / 'heldout',
                                         target_bytes=heldout_bytes,
                                         source={'dataset': repo, 'revision': revision, 'split': 'validation'})
    heldout_hashes = {document_hash(t) for t in validation}
    train_stream = load_dataset(repo, split='train', streaming=True, revision=revision)
    seen, count, raw_bytes = set(), 0, 0
    train_path = directory / 'train.jsonl'
    if train_path.exists():
        raise FileExistsError(f'refusing to overwrite prepared corpus {train_path}')
    with train_path.open('w') as output:
        for row in train_stream:
            text = row['text']
            key = document_hash(text)
            if key in seen or key in heldout_hashes or not text:
                continue
            seen.add(key)
            output.write(json.dumps({'text': text, 'sha256': key}, ensure_ascii=False) + '\n')
            count += 1
            raw_bytes += len(text.encode('utf-8'))
            if train_documents and count >= train_documents:
                break
    result = {'dataset': repo, 'revision': revision, 'train_documents': count, 'train_bytes': raw_bytes,
              'train_document_hashes': sorted(seen), 'heldout': manifest,
              'license': 'cdla-sharing-1.0', 'source_url': f'https://huggingface.co/datasets/{repo}',
              'training_subset': f'first {count} unique non-overlapping documents in pinned stream order'}
    write_json(directory / 'manifest.json', result)
    return result


def prepare_fineweb(directory, tokenizer, token_budget, heldout_tokens=1_000_000,
                    revision=None, shard_tokens=10_000_000):
    """Hash-deduplicated document split before tokenization; never holds the corpus in RAM."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from .shard import write_shards, file_sha256
    repo, subset = 'HuggingFaceFW/fineweb-edu', 'sample-10BT'
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('FineWeb output must be new or empty; preserve existing data/tokenizer')
    if token_budget <= 0 or heldout_tokens <= 0:
        raise ValueError('positive training and validation token budgets required')
    revision = HfApi().dataset_info(repo, revision=revision).sha
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(directory / 'tokenizer.json')
    tokenizer_digest = file_sha256(directory / 'tokenizer.json')
    stream = iter(load_dataset(repo, name=subset, split='train', streaming=True, revision=revision))
    validation, val_tokens, seen = [], 0, set()
    while val_tokens < heldout_tokens:
        row = next(stream)
        text = row['text']
        key = document_hash(text)
        if key in seen:
            continue
        seen.add(key)
        validation.append(text)
        val_tokens += len(tokenizer.encode(text)) + 1
    freeze_heldout(validation, directory / 'heldout', target_bytes=sum(len(t.encode('utf-8')) for t in validation),
                   source={'dataset': repo, 'subset': subset, 'revision': revision,
                           'selection': 'first unique documents reaching validation token target',
                           'actual_tokens_including_eot': val_tokens})
    val_hashes = set(seen)
    train_tokens, train_count = 0, 0
    pending_hashes = deque()
    hashes_path = directory / 'training-document-hashes.txt'
    def token_documents():
        nonlocal train_tokens, train_count
        with hashes_path.open('w') as hash_file:
            for row in stream:
                text = row['text']
                key = document_hash(text)
                if key in seen or not text:
                    continue
                seen.add(key)
                ids = tokenizer.encode(text)
                if not ids:
                    continue
                hash_file.write(key + '\n')
                pending_hashes.append(key)
                train_tokens += len(ids) + 1
                train_count += 1
                yield ids
                if train_tokens >= token_budget:
                    break
    def raw_hashes():
        # write_shards consumes one hash immediately after each yielded document.
        while pending_hashes:
            yield pending_hashes.popleft()
    source = {'dataset': repo, 'subset': subset, 'revision': revision,
              'license': 'odc-by', 'validation_hashes': sorted(val_hashes),
              'exact_deduplication': True, 'near_duplicate_audit': 'separate analysis required'}
    shard_manifest = write_shards(token_documents(), directory / 'shards', vocab_size=tokenizer.vocab_size,
                                  eot_id=tokenizer.eot_id, shard_tokens=shard_tokens, source=source, split='train',
                                  document_hashes=raw_hashes(), tokenizer_sha256=tokenizer_digest)
    result = dict(source, training_tokens=train_tokens, training_documents=train_count,
                  requested_token_budget=token_budget, shard_manifest=str(shard_manifest),
                  training_hashes_path=str(hashes_path))
    write_json(directory / 'manifest.json', result)
    return result

