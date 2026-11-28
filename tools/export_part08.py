"""Immutable metadata/code/evidence transfer; corpus and checkpoints stay on Spark."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from drm.data.shard import file_sha256
from part08_experiments import ROOT, settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['early','final'], required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    if not args.name.replace('-', '').replace('_', '').isalnum():
        raise ValueError('simple export name required')
    destination = ROOT/'exports'/args.name
    if destination.exists():
        raise FileExistsError('export is immutable; preserve existing transport')
    identity = settings()
    pilot = json.loads((ROOT/'pilot/pilot.json').read_text())
    assert pilot['status'] == 'passed' and pilot['identity'] == identity
    if args.stage == 'final':
        result = json.loads((ROOT/'final-verification.json').read_text())
        assert result['status'] == 'passed' and result['article_study_complete']
    destination.mkdir(parents=True)
    members = {}
    excluded = []
    def add(path, name):
        members[name] = path.read_bytes()
    for base in ['src','tools','tests']:
        for path in sorted(Path(base).rglob('*.py')):
            add(path, 'code/'+str(path))
    for path in [Path('DECISIONS.md'), Path('REPLAY.md')]:
        add(path, 'code/'+str(path))
    for path in sorted(Path('/run/part08-control').glob('*.sh')):
        # Replay controls contain original local mount roots, kept private.
        add(path, 'private/controls/'+path.name)
    for path in sorted(Path('provenance').glob('*')):
        if path.is_file() and path.suffix in ['.json','.log','.txt','.sha256']:
            add(path, 'private/provenance/'+path.name)
    for path in [Path('data/train-full-horizon/manifest.json'), Path('data/references/pins.json'),
                 Path('data/references/tokenizer-identity.json')]:
        add(path, 'public/'+str(path))
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if not path.is_file() or relative.parts[0] in ['exports','terminal']:
            continue
        if path.suffix not in ['.json','.jsonl','.csv']:
            continue
        if args.stage == 'early' and relative.parts[0] in ['training','evaluation']:
            continue
        if 'trace' in path.name or path.stat().st_size > 10_000_000:
            excluded.append({'file': str(relative), 'bytes': path.stat().st_size, 'sha256': file_sha256(path),
                             'reason': 'large diagnostic retained on Spark'})
            continue
        add(path, 'public/results/'+str(relative))
    for capture in sorted((ROOT/'terminal').glob('*/capture.json')):
        directory = capture.parent
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix in ['.json','.log','.md']:
                add(path, 'private/terminal/'+directory.name+'/'+path.name)
        excerpt = directory/'article-excerpt.md'
        if excerpt.exists():
            content = excerpt.read_text()
            content = content.replace(str(Path.cwd().resolve()),'<part08>')
            # Inventory/control details are private; metric and test excerpts only.
            if not any(label in directory.name for label in ['readiness','dependencies','acquire']):
                members['public/terminal/'+directory.name+'.md'] = content.encode()
    manifest = {'schema': 1, 'stage': args.stage, 'article_study_complete': args.stage == 'final',
        'full_campaign_complete': False, 'payload_files': {name: {'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()} for name, data in sorted(members.items())},
        'retained_large_diagnostics': excluded,
        'excluded': ['all corpus payloads', 'all checkpoint binaries', 'unfinished terminal captures'],
        'privacy': 'public/ summaries and code/ may be used for the article; private/ holds original local provenance'}
    members['MANIFEST.json'] = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode()
    archive = destination/'evidence.tar.gz'
    with archive.open('wb') as file:
        with gzip.GzipFile(filename='', fileobj=file, mode='wb', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as tar:
                for name, data in sorted(members.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = len(data), 0o644, 0
                    tar.addfile(info, io.BytesIO(data))
    raw = archive.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    chunks = []
    for index, offset in enumerate(range(0, len(raw), 8000), 1):
        data = raw[offset:offset+8000]
        chunk_hash = hashlib.sha256(data).hexdigest()
        name = f'chunk-{index:03d}.txt'
        envelope = (f'PART08_{args.stage.upper()}_CHUNK {index} bytes={len(data)} sha256={chunk_hash}\n'
            f'Archive SHA256 {digest}\nBEGIN_PART08_CHUNK_{index}\n'
            + base64.b64encode(data).decode()+f'\nEND_PART08_CHUNK_{index}\n')
        (destination/name).write_text(envelope)
        chunks.append({'index': index, 'file': name, 'bytes': len(data), 'sha256': chunk_hash})
    transfer = {'archive': archive.name, 'bytes': len(raw), 'sha256': digest,
                'members': len(members), 'payload_files': len(manifest['payload_files']), 'chunks': chunks}
    (destination/'TRANSFER.json').write_text(json.dumps(transfer, indent=2)+'\n')
    # Verify the generated transport and all tar payloads immediately.
    assert b''.join(base64.b64decode((destination / c['file']).read_text().splitlines()[3], validate=True)
                   for c in chunks) == raw
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == set(members)
        for member in tar:
            assert member.isfile() and tar.extractfile(member).read() == members[member.name]
    print(json.dumps({k:v for k,v in transfer.items() if k != 'chunks'} | {'directory': str(destination),
        'chunk_count': len(chunks), 'transport_self_verification': 'passed'}), flush=True)


if __name__ == '__main__':
    main()
