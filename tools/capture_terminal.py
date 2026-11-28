"""Record a command's raw merged output and an article-ready text excerpt.

Example: python tools/capture_terminal.py --part 0 --label environment -- python -m drm probe
This is a plain terminal transcript, not a screenshot or interactive PTY replay.
"""
import argparse
import codecs
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shlex
import signal
import subprocess
import sys
import time
import uuid


def _write_json(path, value):
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def terminal_lines(raw):
    return re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', raw.decode('utf-8', errors='replace')).splitlines()


def render_excerpt(metadata, raw, limit=36):
    lines = terminal_lines(raw)
    limit = max(7, limit)
    if len(lines) > limit:
        tail = min(6, limit - 2)
        head = limit - tail - 1
        omitted = len(lines) - head - tail
        lines = lines[:head] + [f'[… {omitted} recorded lines omitted; full output.log retained …]'] + lines[-tail:]
    output = '\n'.join(lines)
    command = metadata['command_display']
    longest = max((len(x) for x in re.findall(r'`+', command + output)), default=0)
    fence = '`' * max(3, longest + 1)
    text = (f'# Terminal capture: {metadata["label"]}\n\nCaptured {metadata["started_at"]}; exit status {metadata["exit_code"]}. '
            f'Capture ID: `{metadata["capture_id"]}`.\n\nWorking directory: `{metadata["cwd"]}`.\n\n'
            f'{fence}bash\n{command}\n{fence}\n\n')
    if raw:
        text += f'{fence}text\n{output}\n{fence}\n\n'
    else:
        text += 'The command produced no stdout or stderr.\n\n'
    if metadata.get('launcher_error'):
        text += f'Launcher error: {metadata["launcher_error"]}\n\n'
    return text + (f'Full transcript: `results/part{metadata["part"]:02d}/terminal/{metadata["capture_id"]}/output.log`. '
                   f'SHA-256: `{metadata["output_sha256"]}`.\n')


class CaptureInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum


def _stop_and_drain(process, signum, consume, grace):
    """Bounded escalation affects only this recorder's new child process group."""
    actions = []
    fd = process.stdout.fileno()
    os.set_blocking(fd, False)
    selector = selectors.DefaultSelector()
    selector.register(fd, selectors.EVENT_READ)
    eof = False
    def group_exists():
        if os.name != 'posix': return process.poll() is None
        try: os.killpg(process.pid, 0)
        except ProcessLookupError: return False
        return True
    try:
        for current in (signum, signal.SIGTERM, signal.SIGKILL):
            try:
                if os.name == 'posix': os.killpg(process.pid, current)
                else: process.send_signal(current)
                actions.append(signal.Signals(current).name)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                if not eof:
                    for _, _ in selector.select(min(.05, max(0, deadline - time.monotonic()))):
                        chunk = os.read(fd, 65536)
                        if chunk: consume(chunk)
                        else:
                            eof = True
                            selector.unregister(fd)
                else:
                    time.sleep(.01)
                if eof and process.poll() is not None and not group_exists():
                    return actions, True
        return actions, process.poll() is not None and eof
    finally:
        selector.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', type=int, required=True, choices=range(11))
    parser.add_argument('--label', required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1], help='Artifact root')
    parser.add_argument('--cwd', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--excerpt-lines', type=int, default=36)
    parser.add_argument('--termination-grace', type=float, default=2., help='Seconds for each interrupt/TERM/KILL drain stage')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command: parser.error('a command after -- is required')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.label): parser.error('label must be letters, numbers, underscores or hyphens')
    if not math.isfinite(args.termination_grace) or args.termination_grace <= 0:
        parser.error('--termination-grace must be finite and positive')
    root = args.root.resolve()
    captured_at = datetime.now(timezone.utc)
    capture_id = f'{captured_at:%Y%m%dT%H%M%SZ}_{args.label}_{uuid.uuid4().hex[:6]}'
    folder = root / 'results' / f'part{args.part:02d}' / 'terminal' / capture_id
    folder.mkdir(parents=True, exist_ok=False)
    log_path = folder / 'output.log'
    start = time.perf_counter()
    metadata = {'schema_version': 2, 'capture_id': capture_id, 'part': args.part, 'label': args.label,
                'started_at': captured_at.isoformat(), 'cwd': str(args.cwd.resolve()),
                'argv': command, 'command_display': shlex.join(command), 'status': 'running',
                'format': 'raw merged stdout/stderr bytes; UTF-8 replacement only for displayed excerpts; not a screenshot',
                'started_process': False, 'pid': None, 'termination_grace_seconds': args.termination_grace}
    _write_json(folder / 'capture.json', metadata)
    process, exit_code, interrupted = None, 1, False
    previous_handlers = {}
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    echo_enabled = True
    def handle_signal(signum, frame):
        raise CaptureInterrupted(signum)
    def echo(chunk, final=False):
        nonlocal echo_enabled
        text = decoder.decode(chunk, final=final)
        if echo_enabled:
            try: print(text, end='', flush=True)
            except (BrokenPipeError, UnicodeEncodeError): echo_enabled = False
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, handle_signal)
        with log_path.open('wb') as output:
            def consume(chunk):
                output.write(chunk); output.flush(); echo(chunk)
            try:
                process = subprocess.Popen(command, cwd=args.cwd, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, bufsize=0, start_new_session=os.name == 'posix')
                metadata.update(pid=process.pid, started_process=True)
                _write_json(folder / 'capture.json', metadata)
                while chunk := os.read(process.stdout.fileno(), 65536): consume(chunk)
                child_code = process.wait()
                exit_code = child_code if child_code >= 0 else 128 - child_code
                metadata['termination_reason'] = 'child_exit' if child_code >= 0 else 'child_signal'
            except KeyboardInterrupt as error:
                interrupted = True
                sig = getattr(error, 'signum', signal.SIGINT)
                exit_code = 128 + sig
                metadata.update(termination_reason='recorder_interrupted', interrupt_signal=signal.Signals(sig).name)
                for caught in previous_handlers: signal.signal(caught, signal.SIG_IGN)
                if process is not None:
                    actions, finished = _stop_and_drain(process, sig, consume, args.termination_grace)
                    metadata.update(termination_actions=actions, process_group_drained=finished)
            except (OSError, ValueError) as error:
                metadata['launcher_error' if process is None else 'recorder_error'] = f'{type(error).__name__}: {error}'
                metadata['termination_reason'] = 'launch_error' if process is None else 'recorder_error'
                exit_code = 127 if isinstance(error, FileNotFoundError) else 126
                if process is not None:
                    actions, finished = _stop_and_drain(process, signal.SIGTERM, consume, args.termination_grace)
                    metadata.update(termination_actions=actions, process_group_drained=finished)
            finally:
                output.flush(); os.fsync(output.fileno())
                if process is not None:
                    metadata['child_returncode'] = process.poll()
                    process.stdout.close()
                echo(b'', final=True)
    finally:
        for sig, handler in previous_handlers.items(): signal.signal(sig, handler)
        metadata.update(exit_code=exit_code, status='interrupted' if interrupted else 'complete' if exit_code == 0 else 'failed',
                        finished_at=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - start)
        raw = log_path.read_bytes() if log_path.exists() else b''
        metadata.update(output_sha256=hashlib.sha256(raw).hexdigest(), output_bytes=len(raw))
        candidates = set(re.findall(rb'\bep\d{2}_(?:smoke|lesson|spark|fidelity)_[A-Za-z0-9_-]+\b', raw))
        metadata['run_ids'] = sorted(value.decode('ascii') for value in candidates if (root / 'results/runs' / value.decode('ascii')).is_dir())
        _write_json(folder / 'capture.json', metadata)
        (folder / 'article-excerpt.md').write_text(render_excerpt(metadata, raw, args.excerpt_lines), encoding='utf-8')
    print(f'\nTerminal capture saved: {folder}', flush=True)
    return exit_code


if __name__ == '__main__': raise SystemExit(main())
