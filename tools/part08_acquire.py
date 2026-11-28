"""Pin required public assets, then acquire only their selected files."""
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from drm.data.shard import file_sha256
from drm.train.target_budget import atomic_json

ROOT = Path('data/references')
ROOT.mkdir(parents=True, exist_ok=True)
api = HfApi(token=False)
pin_path = ROOT / 'pins.json'
if not pin_path.exists():
    assets = []
    for repo, kind, revision, license_name in (
        ('HuggingFaceFW/fineweb-edu', 'dataset', '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9', 'odc-by'),
        ('Rowan/hellaswag', 'dataset', None, 'MIT'),
        ('openai-community/gpt2', 'model', None, 'MIT')):
        info = api.repo_info(repo, repo_type=kind, revision=revision, files_metadata=True, token=False)
        if revision is not None:
            assert info.sha == revision
        files = []
        for entry in info.siblings:
            name = entry.rfilename
            choose = (name.startswith('sample/10BT/') and name.endswith('.parquet')) if repo.endswith('fineweb-edu') else (
                ('validation' in name and name.endswith('.parquet')) if repo.endswith('hellaswag') else
                name in {'config.json', 'model.safetensors', 'tokenizer.json', 'vocab.json', 'merges.txt', 'tokenizer_config.json'})
            if choose or name in {'README.md', 'LICENSE', 'LICENSE.txt'}:
                lfs = entry.lfs
                files.append({'path': name, 'size': entry.size,
                              'lfs_sha256': getattr(lfs, 'sha256', None) if lfs else None})
        assets.append({'repo': repo, 'repo_type': kind, 'revision': info.sha, 'license': license_name, 'files': files})
    atomic_json(pin_path, {'schema': 1, 'assets': assets})
pins = json.loads(pin_path.read_text())
print(json.dumps(pins, indent=2), flush=True)
receipts = []
for asset in pins['assets']:
    for entry in asset['files']:
        # FineWeb's large files are acquired in source order by the restartable preparer.
        if entry['path'].endswith('.parquet') and asset['repo'].endswith('fineweb-edu'):
            continue
        dest = ROOT / asset['repo'].split('/')[-1]
        path = Path(hf_hub_download(asset['repo'], entry['path'], revision=asset['revision'],
                                   repo_type=asset['repo_type'], local_dir=dest, token=False))
        digest = file_sha256(path)
        assert entry['size'] is None or path.stat().st_size == entry['size']
        assert entry['lfs_sha256'] is None or digest == entry['lfs_sha256']
        receipts.append({'repo': asset['repo'], 'revision': asset['revision'], 'file': str(path),
                         'bytes': path.stat().st_size, 'sha256': digest})
        print(json.dumps(receipts[-1]), flush=True)
atomic_json(ROOT / 'acquisition.json', receipts)
