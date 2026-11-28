"""Versioned evidence records with explicit run tier and actual environment."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid
import torch


def git_output(*args, cwd=None):
    result = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def environment(root=None):
    root = Path(root or Path.cwd())
    versions = {}
    for name in ('drm-lm', 'torch', 'numpy', 'matplotlib', 'transformers', 'datasets', 'tiktoken'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source_hash = hashlib.sha256()
    for path in sorted((root / 'src').rglob('*.py')):
        source_hash.update(str(path.relative_to(root)).encode())
        source_hash.update(path.read_bytes())
    return {'python': sys.version, 'os': platform.platform(), 'machine': platform.machine(),
            'hostname': platform.node(), 'packages': versions, 'cuda_runtime': torch.version.cuda,
            'cuda_available': torch.cuda.is_available(), 'mps_available': torch.backends.mps.is_available(),
            'devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'git_commit': git_output('rev-parse', 'HEAD', cwd=root),
            'git_dirty': bool(git_output('status', '--porcelain', cwd=root)),
            'source_sha256': source_hash.hexdigest()}


def json_safe(value):
    """Strict JSON preserves nonfinite measurements as named states, never fake numbers."""
    import math
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite': 'nan' if math.isnan(value) else ('positive_infinity' if value > 0 else 'negative_infinity')}
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            stream.write(json.dumps(json_safe(data), indent=2, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class RunRecord:
    def __init__(self, root, part, tier, config, run_id=None):
        if tier not in ('smoke', 'lesson', 'spark', 'fidelity'):
            raise ValueError('explicit recognized tier required')
        self.root = Path(root)
        self.run_id = run_id or f'ep{part:02d}_{tier}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}'
        self.directory = self.root / 'results' / 'runs' / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.config = dict(config, part=part, tier=tier, run_id=self.run_id)
        write_json(self.directory / 'config.json', self.config)
        write_json(self.directory / 'env.json', environment(self.root))
        write_json(self.directory / 'status.json', {'status': 'running', 'run_id': self.run_id})

    def finish(self, metrics):
        result = dict(metrics, run_id=self.run_id, tier=self.config['tier'], part=self.config['part'])
        write_json(self.directory / 'metrics.json', result)
        write_json(self.directory / 'status.json', {'status': 'complete', 'run_id': self.run_id,
                                                   'finished_at': datetime.now(timezone.utc).isoformat()})
        return result

