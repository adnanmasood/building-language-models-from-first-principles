"""Read-only runtime/source inventory, executed through the terminal recorder."""
import hashlib
import importlib
import inspect
import json
import platform
import subprocess
from pathlib import Path

import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
record = {'python': platform.python_version(), 'torch': torch.__version__,
          'cuda': torch.version.cuda, 'dependencies': {}, 'attention_apis': {},
          'imported_sources': {}, 'missing_part08': ['restartable full-horizon corpus preparation',
          'fixed-effective-batch runner and optimization measurements', 'full HellaSwag scoring',
          'Part 8 resume/verification/export entry point']}
for name in ('numpy', 'pytest', 'tiktoken', 'datasets', 'pyarrow', 'huggingface_hub',
             'transformers', 'safetensors', 'flash_attn'):
    try:
        module = importlib.import_module(name)
        record['dependencies'][name] = getattr(module, '__version__', 'present')
    except ImportError as error:
        record['dependencies'][name] = str(error)
for name in ('torch.nn.attention.varlen', 'torch.nn.attention.flex_attention'):
    try:
        module = importlib.import_module(name)
        funcs = {key: str(inspect.signature(getattr(module, key))) for key in
                 ('varlen_attn', 'flex_attention', 'create_block_mask') if hasattr(module, key)}
        record['attention_apis'][name] = funcs
        if hasattr(module, 'varlen_attn'):
            Path('provenance/varlen-runtime-source.txt').write_text(inspect.getsource(module.varlen_attn))
    except ImportError as error:
        record['attention_apis'][name] = str(error)
for relative, expected in json.loads(Path('provenance/imported-source-files.json').read_text()).items():
    actual = hashlib.sha256(Path(relative).read_bytes()).hexdigest()
    assert actual == expected, relative
    record['imported_sources'][relative] = actual
for command in (['df', '-h', '.'], ['free', '-h'], ['cat', '/proc/driver/nvidia/version']):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    record[' '.join(command)] = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
Path('provenance/readiness.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({k: v for k, v in record.items() if k != 'imported_sources'}, indent=2))
print('Verified imported source files:', len(record['imported_sources']))
