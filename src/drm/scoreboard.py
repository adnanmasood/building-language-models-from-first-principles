"""Keep demonstration and publishable evidence in separate scoreboards."""
import csv
import json
from pathlib import Path


def rebuild(root):
    root = Path(root)
    rows = []
    for path in sorted((root / 'results' / 'runs').glob('*/metrics.json')):
        status = json.loads((path.parent / 'status.json').read_text())
        if status.get('status') != 'complete': continue
        record = json.loads(path.read_text())
        for model in record.get('models', []):
            value = model.get('bpb')
            rows.append({key: model.get(key) for key in ('model', 'params_total', 'params_nonembed',
                         'tokens_seen', 'context_tokens', 'vocab_size')} | {
                         'bpb': value if isinstance(value, (int, float)) else json.dumps(value),
                         'run_id': record['run_id'], 'part': record['part'], 'tier': record['tier'],
                         'validation_sha256': record.get('data', record.get('corpus', {})).get('validation_sha256', ''),
                         'validation_documents_sha256': record.get('data', record.get('corpus', {})).get('validation_documents_sha256', '')})
    fields = ['part', 'model', 'tier', 'run_id', 'params_total', 'params_nonembed', 'tokens_seen',
              'vocab_size', 'context_tokens', 'bpb', 'validation_sha256', 'validation_documents_sha256']
    folder = root / 'results'
    folder.mkdir(exist_ok=True)
    paths = []
    for name, selected in [('scoreboard-smoke.csv', [r for r in rows if r['tier'] == 'smoke']),
                           ('scoreboard.csv', [r for r in rows if r['tier'] in ('lesson', 'spark')])]:
        path = folder / name
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
        paths.append(str(path))
    return {'rows': len(rows), 'files': paths}
