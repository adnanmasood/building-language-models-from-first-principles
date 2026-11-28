"""Record exact isolated dependencies and replay controls, without environment secrets."""
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import torch
from drm.data.shard import file_sha256
from drm.train.target_budget import atomic_json


def main():
    distributions = []
    for distribution in metadata.distributions():
        records = [p for p in distribution.files or [] if str(p).endswith('.dist-info/RECORD')]
        distributions.append({'name': distribution.metadata['Name'], 'version': distribution.version,
            'record_sha256': [file_sha256(distribution.locate_file(p)) for p in records]})
    controls = {}
    for path in sorted(Path('/run/part08-control').glob('*.sh')):
        controls[path.name] = {'sha256': file_sha256(path), 'text': path.read_text()}
    result = {'image': 'nvcr.io/nvidia/pytorch@sha256:3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112',
        'python': platform.python_version(), 'architecture': platform.machine(), 'torch': torch.__version__,
        'cuda_build': torch.version.cuda, 'packages': sorted(distributions, key=lambda d: (d['name'], d['version'])),
        'controls': controls, 'source_files': {str(p): file_sha256(p) for base in ['src', 'tools', 'tests']
                                           for p in sorted(Path(base).rglob('*.py'))},
        'documents': {str(p): file_sha256(p) for p in [Path('DECISIONS.md'), Path('REPLAY.md')]},
        'environment_policy': 'pinned NVIDIA image plus isolated Part 8 public PyPI packages; no host changes'}
    atomic_json(Path('provenance/production-dependencies.json'), result)
    print(json.dumps({'packages': len(distributions), 'source_files': len(result['source_files']),
        'manifest_sha256': file_sha256('provenance/production-dependencies.json')}))


if __name__ == '__main__':
    main()
