"""Preflight, pilot and resume the isolated Part 9 short-budget study on Spark."""
import argparse
import fcntl
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import tempfile
import time

import torch

from drm.data.shard import file_sha256
from drm.part08 import FixedStream, Part08GPT, TARGETS_PER_UPDATE, optimizer_for
from drm.part08_training import (
    Engine, compile_numerical, restore_progress, save_progress, seed_all, tensor_comparison,
)
from drm.part09_training import (
    ANCHOR_IDENTITY_SHA256, ANCHOR_NAME, BACKEND, EFFECTIVE_BATCH, FINEWEB_HELDOUT_SHA256,
    SEED, STUDY_ID, TRAIN_MANIFEST_SHA256, ladder_plan, model_config, verify_anchor,
    verify_input_pins, verify_update_rows,
)
from drm.train.checkpoint import capture_rng_state, load_checkpoint
from drm.train.schedule import scheduled_lr
from drm.train.target_budget import atomic_json


ROOT = Path(__file__).resolve().parents[1]
PILOT_WARMUP = 5
PILOT_UPDATES = 13
ROLLING_INTERVAL = 50


def read_json(path):
    return json.loads(path.read_text())


def append_row(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def relative(path):
    return os.path.relpath(path, ROOT)


def check_runtime(anchor_identity):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('native CUDA BF16 is required for the Spark short study')
    device = torch.cuda.get_device_name(0)
    if 'GB10' not in device:
        raise RuntimeError('matched short study requires the Part 8 GB10 device type')
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    if not all(callable(item) for item in (torch.compile, create_block_mask, flex_attention)):
        raise RuntimeError('compiled FlexAttention is unavailable')
    dependencies = {name: importlib.metadata.version(name) for name in anchor_identity['dependencies']}
    if dependencies != anchor_identity['dependencies'] or torch.version.cuda != '13.2':
        raise RuntimeError('runtime package/build versions differ from the Part 8 anchor')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    runtime = {'device': device, 'device_capability': list(torch.cuda.get_device_capability(0)),
               'python': platform.python_version(), 'cuda_build': torch.version.cuda,
               'package_versions': dependencies, 'bf16_native': True, 'tf32': False}
    return runtime, {'free_cuda_bytes_at_check': free, 'total_cuda_bytes': total}


def source_identity(anchor_identity):
    sealed = anchor_identity['source_files']
    names = [name for name in sealed if name.startswith('src/drm/models/')]
    names += ['src/drm/data/pack.py', 'src/drm/data/shard.py', 'src/drm/part08.py',
              'src/drm/train/checkpoint.py', 'src/drm/train/schedule.py']
    hashes = {name: file_sha256(ROOT / name) for name in names}
    if any(hashes[name] != sealed[name] for name in names):
        raise ValueError('matched model, masks, shard code or schedule changed since the Part 8 run')
    for name in ['src/drm/part08_training.py', 'src/drm/part09_training.py', 'tools/train_part09.py']:
        hashes[name] = file_sha256(ROOT / name)
    return hashes


def preflight(args):
    """Verify the real data and retained checkpoint before allocating a model."""
    manifest = verify_input_pins(args.train_manifest, args.heldout)
    anchor_path, anchor_receipt, anchor_identity, anchor_timing = verify_anchor(args.anchor_root)
    runtime, resources = check_runtime(anchor_identity)
    source = source_identity(anchor_identity)
    stream = FixedStream(args.train_manifest)
    if stream.fingerprint != TRAIN_MANIFEST_SHA256 or stream.cursor:
        raise ValueError('training stream did not open at the verified prefix')
    disk_free = shutil.disk_usage(args.output).free
    if disk_free < 8_000_000_000:
        raise RuntimeError('need 8 GB of available study storage for retained and rolling checkpoints')
    resources['available_study_disk_bytes_at_check'] = disk_free
    ladder = ladder_plan()
    identity = {'schema_version': 1, 'study_id': STUDY_ID,
                'source_sha256': source, 'runtime': runtime,
                'fineweb_heldout_sha256': FINEWEB_HELDOUT_SHA256,
                'train_manifest_sha256': TRAIN_MANIFEST_SHA256,
                'part08_anchor_identity_sha256': ANCHOR_IDENTITY_SHA256,
                'part08_anchor_checkpoint_sha256': anchor_receipt['sha256'],
                'backend': BACKEND, 'seed': SEED, 'context_length': 2048,
                'effective_batch': EFFECTIVE_BATCH, 'precision': 'bf16_autocast_fp32_weights',
                'targets_per_update': TARGETS_PER_UPDATE, 'optimizer': anchor_identity['optimizer'],
                'rungs': [rung.as_record() for rung in ladder], 'publication_eligible_for_flagship': False}
    path = args.output / 'preflight.json'
    if path.exists() and read_json(path)['identity'] != identity:
        raise ValueError('preflight lineage changed; retain this study and choose a new output directory')
    anchor = dict(ladder[-1].as_record(), **anchor_timing,
                  source='part08-retained', run_id='part08-500m-v1-update-763',
                  checkpoint_path=relative(anchor_path), checkpoint_sha256=anchor_receipt['sha256'],
                  checkpoint_bytes=anchor_receipt['bytes'], reused=True)
    atomic_json(path, {'status': 'passed', 'identity': identity, 'anchor': anchor,
                       'shards_verified': len(manifest['shards']), 'resources': resources})
    print(json.dumps({'stage': 'preflight', 'status': 'passed', 'anchor_targets': anchor['target_count'],
                      'shards_verified': len(manifest['shards']), 'device': runtime['device'],
                      'new_training_targets': sum(rung.target_count for rung in ladder[:-1])}), flush=True)
    return identity, anchor, stream


def make_engine(stream, rung):
    stream.cursor = 0
    seed_all(SEED)
    model = Part08GPT(model_config(rung.name), backend=BACKEND['backend']).cuda()
    if sum(parameter.numel() for parameter in model.parameters()) != rung.params_total:
        raise ValueError(f'{rung.name} parameter count differs from the plan')
    optimizer = optimizer_for(model, fused=BACKEND['fused'])
    compile_numerical(model, mlp=BACKEND['compiled_mlp'], backend=BACKEND['backend'])
    return Engine(model, optimizer, stream, microbatch=BACKEND['microbatch'],
                  effective_batch=EFFECTIVE_BATCH, backend=BACKEND['backend'],
                  aggregate_scalars=BACKEND['aggregate_scalars'], schedule=rung.schedule())


def clean_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def pilot_rung(root, stream, identity, rung):
    run_dir = Path(tempfile.mkdtemp(prefix=f'{rung.name}-', dir=root))
    ledger = run_dir / 'updates.jsonl'
    ledger.touch(exist_ok=False)
    rung_identity = {'purpose': 'pilot_only', 'study': identity, 'rung': rung.as_record()}
    engine = make_engine(stream, rung)
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    rows = []
    previous_receipt = None
    for index in range(PILOT_UPDATES):
        row = engine.update(index)
        append_row(ledger, row)
        rows.append(row)
        if index + 1 == PILOT_UPDATES - 1:
            previous_receipt = save_progress(engine, run_dir, step=index + 1,
                                             identity=rung_identity, milestone=False)
    perf = verify_update_rows(rows, rung, PILOT_UPDATES)
    perf.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                warmup_and_compilation_seconds=sum(row['update_seconds'] for row in rows[:PILOT_WARMUP]),
                median_timed_update_seconds=statistics.median(row['update_seconds'] for row in rows[PILOT_WARMUP:]),
                pilot_loop_wall_seconds=time.perf_counter() - began)
    receipt = save_progress(engine, run_dir, step=PILOT_UPDATES, identity=rung_identity, milestone=False)
    del engine
    clean_cuda()
    # Replay in an isolated branch. Both original checkpoint receipts and
    # the uninterrupted ledger remain intact for audit.
    resume_dir = run_dir / 'resume-check'
    (resume_dir / 'checkpoints').mkdir(parents=True)
    checkpoint = previous_receipt['file']
    os.link(run_dir / checkpoint, resume_dir / checkpoint)
    atomic_json(resume_dir / 'latest.json', previous_receipt)
    with ledger.open('rb') as source:
        (resume_dir / 'updates.jsonl').write_bytes(source.read(previous_receipt['ledger_bytes']))
    expected = load_checkpoint(run_dir / receipt['file'])
    resumed_engine = make_engine(stream, rung)
    restored = restore_progress(resumed_engine, resume_dir, identity=rung_identity)
    if restored != PILOT_UPDATES - 1:
        raise ValueError(f'{rung.name} pilot restored the wrong update')
    resumed = resumed_engine.update(restored)
    append_row(resume_dir / 'updates.jsonl', resumed)
    recovery = {
        'model': tensor_comparison(expected['model'], resumed_engine.model.state_dict(), atol=1e-6, rtol=1e-5),
        'optimizer': tensor_comparison(expected['optimizer'], resumed_engine.optimizer.state_dict(), atol=1e-8, rtol=1e-4),
        'rng': tensor_comparison(expected['rng'], capture_rng_state(), atol=0, rtol=0),
        'schedule_equal': expected['scheduler'] == resumed_engine.scheduler_state(PILOT_UPDATES),
        'cursor_equal': expected['data_state'] == resumed_engine.stream.state_dict(),
        'loss_close': math.isclose(rows[-1]['loss'], resumed['loss'], abs_tol=1e-6, rel_tol=1e-5),
    }
    del resumed_engine, expected
    clean_cuda()
    passed = all(recovery[key]['passed'] for key in ('model', 'optimizer', 'rng')) and all(
        recovery[key] for key in ('schedule_equal', 'cursor_equal', 'loss_close'))
    result = {'status': 'passed' if passed else 'failed', 'identity': identity, 'rung': rung.as_record(),
              'performance': perf, 'resume': recovery, 'pilot_run_dir': relative(run_dir),
              'predicted_active_training_seconds': perf['median_timed_update_seconds'] * rung.stop_updates}
    atomic_json(run_dir / 'result.json', result)
    if not passed:
        raise RuntimeError(f'{rung.name} GPU pilot failed the interruption/resume comparison')
    print(json.dumps({'stage': 'pilot', 'model': rung.name, 'status': 'passed', 'resume': True,
                      'timed_updates': PILOT_UPDATES - PILOT_WARMUP, **perf}), flush=True)
    return result


def pilot(args, identity, stream):
    root = args.output / 'pilot'
    root.mkdir(exist_ok=True)
    results = []
    for rung in ladder_plan()[:-1]:
        report = root / f'{rung.name}.json'
        if report.exists():
            result = read_json(report)
            if result['status'] != 'passed' or result['identity'] != identity or result['rung'] != rung.as_record():
                raise ValueError('stored pilot does not match this study')
        else:
            result = pilot_rung(root, stream, identity, rung)
            atomic_json(report, result)
        results.append(result)
    seconds = sum(result['predicted_active_training_seconds'] for result in results)
    atomic_json(args.output / 'pilot.json', {'status': 'passed', 'identity': identity,
                'rungs': results, 'estimated_active_training_seconds': seconds})
    print(json.dumps({'stage': 'pilot', 'status': 'passed', 'rungs': len(results),
                      'estimated_active_training_seconds': seconds}), flush=True)


def final_row(folder, rung, identity):
    receipt = read_json(folder / 'latest.json')
    path = folder / receipt['file']
    ledger = folder / 'updates.jsonl'
    if (receipt['step'] != rung.stop_updates or receipt['targets'] != rung.target_count
            or receipt['milestone'] is not True or path.stat().st_size != receipt['bytes']
            or file_sha256(path) != receipt['sha256'] or ledger.stat().st_size != receipt['ledger_bytes']
            or file_sha256(ledger) != receipt['ledger_sha256']):
        raise ValueError(f'{rung.name} final checkpoint or ledger integrity check failed')
    timing = verify_update_rows([json.loads(line) for line in ledger.read_text().splitlines()], rung, rung.stop_updates)
    state = load_checkpoint(path)
    scheduler = {'horizon': rung.horizon_updates, 'completed_updates': rung.stop_updates,
                 'next_update_lr': scheduled_lr(rung.stop_updates, rung.schedule())}
    if (state['config'] != identity or state['model_config'] != model_config(rung.name).to_dict()
            or state['step'] != rung.stop_updates or state['targets'] != rung.target_count
            or state['scheduler'] != scheduler
            or state['data_state'] != {'manifest_sha256': TRAIN_MANIFEST_SHA256,
                                       'cursor': rung.target_count, 'epochs': 0}
            or state['ledger_sha256'] != receipt['ledger_sha256']
            or state['ledger_bytes'] != receipt['ledger_bytes']):
        raise ValueError(f'{rung.name} checkpoint state differs from the verified run')
    if not all(torch.isfinite(value).all().item() for value in state['model'].values()):
        raise FloatingPointError(f'{rung.name} checkpoint contains nonfinite parameters')
    return dict(rung.as_record(), **timing, source='new-training', run_id=identity['run_id'],
                checkpoint_path=relative(path), checkpoint_sha256=receipt['sha256'],
                checkpoint_bytes=receipt['bytes'], reused=False)


def train_rung(root, stream, identity, rung, interrupted):
    folder = root / rung.name
    folder.mkdir(exist_ok=True)
    rung_identity = {'purpose': 'measured_short_study', 'study': identity, 'rung': rung.as_record(),
                     'run_id': f'{STUDY_ID}-{rung.name}'}
    identity_path = folder / 'identity.json'
    if identity_path.exists() and read_json(identity_path) != rung_identity:
        raise ValueError(f'{rung.name} training identity changed')
    atomic_json(identity_path, rung_identity)
    ledger = folder / 'updates.jsonl'
    latest = folder / 'latest.json'
    if latest.exists() and read_json(latest)['step'] == rung.stop_updates:
        return final_row(folder, rung, rung_identity)
    engine = make_engine(stream, rung)
    if latest.exists():
        step = restore_progress(engine, folder, identity=rung_identity)
    else:
        if ledger.exists() and ledger.stat().st_size:
            raise ValueError(f'{rung.name} has an uncheckpointed ledger; preserve it for review')
        ledger.touch(exist_ok=True)
        step = 0
        save_progress(engine, folder, step=0, identity=rung_identity, milestone=False)
    began = time.perf_counter()
    while step < rung.stop_updates and not interrupted:
        row = engine.update(step)
        append_row(ledger, row)
        step += 1
        final = step == rung.stop_updates
        if final or step % ROLLING_INTERVAL == 0 or interrupted:
            save_progress(engine, folder, step=step, identity=rung_identity, milestone=final)
        if step % 10 == 0 or final or interrupted:
            heartbeat = {'stage': 'training', 'model': rung.name, 'step': step, 'planned_updates': rung.stop_updates,
                         'targets': row['committed_candidate_targets'], 'loss': row['loss'],
                         'update_seconds': row['update_seconds'], 'launch_elapsed_seconds': time.perf_counter() - began}
            atomic_json(root.parent / 'heartbeat.json', heartbeat)
            print(json.dumps(heartbeat), flush=True)
    if interrupted and read_json(latest)['step'] != step:
        save_progress(engine, folder, step=step, identity=rung_identity, milestone=False)
    del engine
    clean_cuda()
    if interrupted:
        print(f'{rung.name} interrupted after durable update {step}', flush=True)
        raise SystemExit(128 + interrupted[0])
    result = final_row(folder, rung, rung_identity)
    atomic_json(folder / 'result.json', result)
    return result


def train(args, identity, anchor, stream):
    pilot_path = args.output / 'pilot.json'
    if not pilot_path.is_file():
        raise RuntimeError('the same-identity five-shape pilot and resume gate must complete before training')
    report = read_json(pilot_path)
    expected = [rung.as_record() for rung in ladder_plan()[:-1]]
    if (report['status'] != 'passed' or report['identity'] != identity
            or [row['rung'] for row in report['rungs']] != expected
            or any(row['status'] != 'passed' for row in report['rungs'])):
        raise ValueError('pilot is incomplete or belongs to a different study')
    root = args.output / 'ladder'
    root.mkdir(exist_ok=True)
    interrupted = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, _: interrupted.append(number))
    models = [train_rung(root, stream, identity, rung, interrupted) for rung in ladder_plan()[:-1]]
    models.append(anchor)
    manifest = {'schema_version': 1, 'status': 'completed', 'study_id': STUDY_ID,
                'tier': 'short-study', 'publication_eligible_for_flagship': False,
                'fineweb_heldout_sha256': FINEWEB_HELDOUT_SHA256, 'identity': identity,
                'new_training_targets': sum(row['target_count'] for row in models if not row['reused']),
                'models': models}
    atomic_json(args.output / 'training-manifest.json', manifest)
    print(json.dumps({'stage': 'train', 'status': 'completed', 'models': len(models),
                      'new_training_targets': manifest['new_training_targets']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'pilot', 'train', 'plan'))
    parser.add_argument('--train-manifest', type=Path)
    parser.add_argument('--heldout', type=Path)
    parser.add_argument('--anchor-root', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/part09/short-study')
    args = parser.parse_args()
    if args.mode == 'plan':
        print(json.dumps({'study_id': STUDY_ID, 'publication_eligible_for_flagship': False,
                          'rungs': [rung.as_record() for rung in ladder_plan()]}, indent=2))
        return
    for name in ('train_manifest', 'heldout', 'anchor_root', 'output'):
        value = getattr(args, name)
        if value is None:
            parser.error('preflight, pilot and train require --train-manifest, --heldout and --anchor-root')
        setattr(args, name, value.resolve())
    if (args.output.is_relative_to(args.anchor_root) or not args.output.is_relative_to(ROOT / 'results/part09')
            or args.output == ROOT / 'results/part09'):
        parser.error('--output must be an isolated subdirectory under this checkout\'s results/part09')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.study.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('another process holds this Part 9 study lock') from None
        identity, anchor, stream = preflight(args)
        if args.mode == 'pilot':
            pilot(args, identity, stream)
        if args.mode == 'train':
            train(args, identity, anchor, stream)


if __name__ == '__main__':
    main()
