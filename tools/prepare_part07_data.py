"""Stage the full Part 7 training corpus and a separate heldout-only FineWeb set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from drm.data.split import document_hash, freeze_heldout, ordered_documents_hash
from drm.data.token_documents import file_hash, write_token_documents, TokenDocumentStore
from drm.tokenizers import CharTokenizer, BPETrainer, BPETokenizer

TINY_REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
HELDOUT_FILE_SHA = 'd12c50ee49d60f30751e3093b29663c580eee0663abc3d62a5ba991b360ae2c5'


def documents(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)['text']


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def prepare_full(directory, heldout_path):
    from datasets import load_dataset
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / 'manifest.json'
    target = directory / 'train.jsonl'
    if file_hash(heldout_path) != HELDOUT_FILE_SHA:
        raise ValueError('the frozen TinyStories heldout file changed')
    if manifest_path.exists():
        result = json.loads(manifest_path.read_text())
        if result['revision'] != TINY_REVISION or file_hash(target) != result['file_sha256']:
            raise ValueError('existing full training manifest/file differs')
        return result
    excluded = {document_hash(t) for t in documents(heldout_path)}
    partial = directory / 'train.partial.jsonl'
    # Recover the narrow crash window between the completed-file rename and
    # manifest publication. Re-scan the pinned source to establish completion.
    if target.exists():
        if partial.exists():
            raise ValueError('ambiguous interrupted acquisition: both files exist')
        target.rename(partial)
    seen = set()
    raw_bytes = 0
    # Resume data acquisition from completed JSONL records. No generated result
    # or immutable completed file is overwritten.
    if partial.exists():
        with partial.open('rb+') as stream:
            while True:
                boundary = stream.tell()
                line = stream.readline()
                if not line:
                    break
                try:
                    row = json.loads(line)
                    if not line.endswith(b'\n') or row['sha256'] != document_hash(row['text']):
                        raise ValueError('incomplete record')
                except (ValueError, KeyError):
                    if stream.read(1):
                        raise ValueError('corrupt nonterminal training record')
                    stream.truncate(boundary)
                    break
                if row['sha256'] in seen or row['sha256'] in excluded:
                    raise ValueError('duplicate/overlapping resumed training record')
                seen.add(row['sha256'])
                raw_bytes += len(row['text'].encode('utf-8'))
    source = load_dataset('roneneldan/TinyStories', split='train', streaming=True, revision=TINY_REVISION)
    with partial.open('a') as output:
        for row in source:
            text = row['text']
            if not text:
                continue
            key = document_hash(text)
            if key in seen or key in excluded:
                continue
            output.write(json.dumps({'text': text, 'sha256': key}, ensure_ascii=False) + '\n')
            seen.add(key)
            raw_bytes += len(text.encode('utf-8'))
            if len(seen) % 100000 == 0:
                output.flush()
                print(f'TRAIN DATA documents={len(seen)} bytes={raw_bytes}', flush=True)
        output.flush()
        os.fsync(output.fileno())
    if not seen:
        raise ValueError('empty full corpus')
    partial.replace(target)
    result = {'dataset': 'roneneldan/TinyStories', 'revision': TINY_REVISION,
              'split': 'train', 'selection': 'all nonempty exact-deduplicated train documents in source order',
              'documents': len(seen), 'raw_bytes': raw_bytes,
              'excluded_heldout_sha256': HELDOUT_FILE_SHA,
              'ordered_documents_sha256': ordered_documents_hash(documents(target)),
              'file_sha256': file_hash(target), 'license': 'cdla-sharing-1.0'}
    atomic_json(manifest_path, result)
    return result


def prepare_fineweb_heldout(directory, *, excluded_hashes=(), target_tokens=1_000_000):
    """Select whole documents by published GPT-2 length; never acquire training shards."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    import tiktoken
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    selection_path = directory / 'selection.json'
    source_path = directory / 'source.json'
    exclusion_digest = hashlib.sha256('\n'.join(sorted(excluded_hashes)).encode()).hexdigest()
    if selection_path.exists():
        result = json.loads(selection_path.read_text())
        if result['target_tokens'] != target_tokens or result['excluded_hashes_sha256'] != exclusion_digest:
            raise ValueError('frozen FineWeb selection policy changed')
        if file_hash(directory / 'heldout/documents.jsonl') != result['documents_file_sha256']:
            raise ValueError('frozen FineWeb document file changed')
        return result
    if source_path.exists():
        source = json.loads(source_path.read_text())
    else:
        revision = HfApi().dataset_info('HuggingFaceFW/fineweb-edu').sha
        source = {'dataset': 'HuggingFaceFW/fineweb-edu', 'subset': 'sample-10BT',
                  'revision': revision, 'split': 'train', 'use': 'heldout only', 'license': 'odc-by',
                  'selection': 'first unique nonempty whole documents reaching GPT-2 target including terminal EOT',
                  'target_tokens': target_tokens, 'tokenizer': 'published tiktoken GPT-2'}
        source['excluded_hashes_sha256'] = exclusion_digest
        atomic_json(source_path, source)
    if source['target_tokens'] != target_tokens or source['excluded_hashes_sha256'] != exclusion_digest:
        raise ValueError('cannot change frozen FineWeb selection target')
    tokenizer = tiktoken.get_encoding('gpt2')
    seen = set(excluded_hashes)
    selected, tokens = [], 0
    stream = load_dataset(source['dataset'], name=source['subset'], split='train', streaming=True,
                          revision=source['revision'])
    for row in stream:
        text = row['text']
        key = document_hash(text)
        if not text or key in seen:
            continue
        selected.append(text)
        tokens += len(tokenizer.encode_ordinary(text)) + 1
        seen.add(key)
        if tokens >= target_tokens:
            break
    if tokens < target_tokens:
        raise ValueError('FineWeb stream ended before target')
    byte_count = sum(len(t.encode('utf-8')) for t in selected)
    _, manifest = freeze_heldout(selected, directory / 'heldout', target_bytes=byte_count, source=source)
    result = dict(source, actual_tokens_including_eot=tokens, raw_bytes=byte_count,
                  documents=len(selected), ordered_documents_sha256=ordered_documents_hash(selected),
                  documents_file_sha256=file_hash(directory / 'heldout/documents.jsonl'),
                  heldout_manifest_sha256=file_hash(directory / 'heldout/manifest.json'),
                  tiktoken_version=tiktoken.__version__)
    atomic_json(selection_path, result)
    print(f'FINEWEB HELDOUT documents={len(selected)} GPT2_targets={tokens} bytes={byte_count}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'data/part07-full')
    parser.add_argument('--teaching-root', type=Path, default=ROOT / 'data/tinystories')
    parser.add_argument('--stage', choices=['all', 'corpus', 'tokenizers', 'fineweb'], default='all')
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    frozen = args.teaching_root / 'heldout/documents.jsonl'
    if file_hash(frozen) != HELDOUT_FILE_SHA:
        raise ValueError('frozen heldout identity differs')
    if args.stage in ['all', 'corpus']:
        corpus = prepare_full(root / 'tinystories', frozen)
        print(f'FULL CORPUS complete documents={corpus["documents"]} bytes={corpus["raw_bytes"]}', flush=True)
    else:
        corpus = json.loads((root / 'tinystories/manifest.json').read_text())
    train_path = root / 'tinystories/train.jsonl'
    if args.stage in ['all', 'tokenizers']:
        tok_dir = root / 'tokenizers'
        tok_dir.mkdir(exist_ok=True)
        char_path, bpe_path = tok_dir / 'character.json', tok_dir / 'bpe.json'
        if not char_path.exists():
            char = CharTokenizer.from_texts(documents(args.teaching_root / 'train.jsonl'), byte_fallback=True)
            if char.vocab_size != 337:
                raise ValueError('expected frozen 337-entry character tokenizer')
            char.save(char_path)
        if not bpe_path.exists():
            print('BPE TRAIN START target_vocabulary=8192 minimum_pair_frequency=2', flush=True)
            bpe = BPETrainer(8192, min_frequency=2).train(documents(train_path))
            bpe.save(bpe_path)
            print(f'BPE TRAIN COMPLETE vocabulary={bpe.vocab_size} merges={len(bpe.merges)}', flush=True)
        for name, tokenizer in [('character', CharTokenizer.load(char_path)), ('bpe', BPETokenizer.load(bpe_path))]:
            destination = root / 'encoded' / name
            if (destination / 'manifest.json').exists():
                store = TokenDocumentStore(destination)
                if store.manifest['source']['file_sha256'] != corpus['file_sha256']:
                    raise ValueError('existing token store belongs to another corpus')
            else:
                print(f'TOKENIZE START {name}', flush=True)
                write_token_documents(documents(train_path), tokenizer, destination, source=corpus)
            print(f'TOKENIZE COMPLETE {name}', flush=True)
    if args.stage in ['all', 'fineweb']:
        excluded = {document_hash(text) for text in documents(train_path)}
        excluded.update(document_hash(text) for text in documents(frozen))
        prepare_fineweb_heldout(root / 'fineweb', excluded_hashes=excluded)
    atomic_json(root / 'preparation-status.json', {'stage_completed': args.stage, 'corpus': corpus})


if __name__ == '__main__':
    main()
