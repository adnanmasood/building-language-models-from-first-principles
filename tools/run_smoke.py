"""Execute real CPU smoke configurations and preserve each command's log."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--parts', type=int, nargs='+', choices=range(11), default=list(range(11)))
args = parser.parse_args()
suite_id = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}'
folder = root / 'results' / 'smoke-suite' / suite_id
folder.mkdir(parents=True, exist_ok=False)
rows = []
for part in args.parts:
    command = [sys.executable, '-m', 'drm', 'run', '--config', f'configs/part{part:02d}/smoke.yaml']
    started = time.perf_counter()
    recorded_command = [sys.executable, 'tools/capture_terminal.py', '--part', str(part),
                        '--label', 'smoke-suite', '--', *command]
    with (folder / f'part{part:02d}.log').open('w') as output:
        completed = subprocess.run(recorded_command, cwd=root, stdout=output, stderr=subprocess.STDOUT)
    row = {'part': part, 'command': command, 'seconds': time.perf_counter() - started,
           'exit_code': completed.returncode, 'log': f'results/smoke-suite/{suite_id}/part{part:02d}.log'}
    rows.append(row)
    print(json.dumps(row), flush=True)
    (folder / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    if completed.returncode: raise SystemExit(completed.returncode)
