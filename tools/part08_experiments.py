"""Replayable Part 8 gates, sustained pilot, and the approved 500M milestone."""
import argparse
from dataclasses import replace
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time
import torch
import tiktoken
from drm.part08 import Part08GPT, canonical_config, FixedStream, optimizer_for, HORIZON, STOP_UPDATE, TARGETS_PER_UPDATE
from drm.part08_training import Engine, seed_all, compile_numerical, save_progress, restore_progress, tensor_comparison
from drm.part08_evaluation import evaluate_bpb
from drm.data.shard import file_sha256
from drm.train.checkpoint import load_checkpoint
from drm.train.target_budget import atomic_json

ROOT = Path('results/part08')
MANIFEST = Path('data/train-full-horizon/manifest.json')
MILESTONES = {763, 2289, 3815}


def lineage():
    return {str(p): file_sha256(p) for base in ['src', 'tools', 'tests'] for p in sorted(Path(base).rglob('*.py'))}


def settings():
    selection = ROOT/'optimization/selected.json'
    selected = json.loads(selection.read_text())
    verify = json.loads((ROOT/'preparation-verification.json').read_text())
    digest = file_sha256(MANIFEST)
    assert selected['data_manifest_sha256'] == verify['manifest_sha256'] == digest
    assert verify['status'] == 'passed'
    assert verify['scorable_targets'] >= HORIZON * TARGETS_PER_UPDATE
    probe = json.loads((ROOT/'backend-probe-v2/probe.json').read_text())
    actual = next(row for row in probe['cases'] if row['backend'] == selected['selected']['backend'])
    assert actual['status'] == 'passed' and actual['observed_attention_events']
    dependencies = Path('provenance/production-dependencies.json')
    pinned = json.loads(dependencies.read_text())
    assert pinned['source_files'] == lineage()
    for path, expected in pinned['documents'].items():
        assert file_sha256(path) == expected
    identity = {'protocol': 'part08-500m-v1', 'seed': 42, 'source_files': lineage(),
        'dependencies_manifest_sha256': file_sha256(dependencies),
        'backend_probe_sha256': file_sha256(ROOT/'backend-probe-v2/probe.json'),
        'selection_sha256': file_sha256(selection), 'data_manifest_sha256': digest,
        'preparation_verification_sha256': file_sha256(ROOT/'preparation-verification.json'),
        'model': canonical_config().to_dict(), 'parameters': 125226240,
        'optimizer': {'type': 'AdamW', 'lr': .0006, 'betas': [.9, .999], 'eps': 1e-8,
                      'matrix_weight_decay': .1, 'other_weight_decay': 0., 'gradient_clip': 1.},
        'schedule': {'horizon_updates': HORIZON, 'warmup_updates': 100, 'minimum_ratio': .1},
        'article_stop_updates': STOP_UPDATE, 'effective_batch': 64, 'targets_per_update': TARGETS_PER_UPDATE,
        'precision': 'BF16 autocast with FP32 model and optimizer',
        'selected': selected['selected'],
        'dependencies': {p: importlib.metadata.version(p) for p in ['torch','numpy','tiktoken','safetensors']}}
    return identity


def make_engine(identity):
    seed_all(42)
    config = identity['selected']
    model = Part08GPT(canonical_config(), backend=config['backend']).cuda()
    assert sum(p.numel() for p in model.parameters()) == 125226240
    optimizer = optimizer_for(model, fused=config['fused'])
    compile_numerical(model, mlp=config['compiled_mlp'], backend=config['backend'])
    stream = FixedStream(MANIFEST)
    return Engine(model, optimizer, stream, microbatch=config['microbatch'], backend=config['backend'],
                  aggregate_scalars=config['aggregate_scalars'])


def append(path, record):
    with Path(path).open('a') as f:
        f.write(json.dumps(record, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def run_resume(identity):
    root = ROOT/'resume-check'
    if root.exists():
        raise FileExistsError('preserve existing resume evidence; use a reviewed new gate folder')
    root.mkdir(parents=True)
    paths = []
    for name in ['uninterrupted', 'resumed']:
        folder = root/name
        folder.mkdir()
        engine = make_engine(identity)
        for index in range(3):
            row = engine.update(index)
            append(folder/'updates.jsonl', row)
            if name == 'resumed' and index == 0:
                save_progress(engine, folder, step=1, identity=identity, milestone=False)
                del engine
                gc.collect()
                torch.cuda.empty_cache()
                engine = make_engine(identity)
                assert restore_progress(engine, folder, identity=identity) == 1
        cp = save_progress(engine, folder, step=3, identity=identity, milestone=True)
        paths.append(folder/cp['file'])
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    a, b = [load_checkpoint(p) for p in paths]
    result = {'status': 'running', 'identity': identity,
        'model': tensor_comparison(a['model'], b['model'], atol=1e-6, rtol=1e-5),
        'optimizer': tensor_comparison(a['optimizer'], b['optimizer'], atol=1e-8, rtol=1e-4),
        'rng': tensor_comparison(a['rng'], b['rng'], atol=0, rtol=0),
        'schedule_equal': a['scheduler'] == b['scheduler'],
        'cursor_equal': a['data_state'] == b['data_state'],
        'targets': a['targets'], 'canonical_state_keys': not any('_orig_mod' in k for k in a['model']),
        'checkpoint_sha256': [file_sha256(p) for p in paths]}
    passed = all(result[k]['passed'] for k in ['model','optimizer','rng']) and all(
        result[k] for k in ['schedule_equal','cursor_equal','canonical_state_keys'])
    result['status'] = 'passed' if passed else 'failed'
    atomic_json(root/'resume-check.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'identity'}), flush=True)
    if not passed:
        raise ValueError('full-shape selected-path resume gate failed')


def power_sample():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=power.draw,utilization.gpu,temperature.gpu',
            '--format=csv,noheader,nounits'], text=True, timeout=3).strip().split(',')
        watts, utilization, temperature = (float(x.strip()) for x in out)
        if not all(math.isfinite(x) for x in [watts, utilization, temperature]):
            raise ValueError('nonfinite telemetry')
        return {'device_watts': watts, 'gpu_utilization_percent': utilization, 'temperature_c': temperature,
                'measurement': 'nvidia-smi device estimate; not wall power; sparse samples, no energy integral'}
    except Exception as exc:
        return {'unavailable': repr(exc), 'device_or_wall_energy_claimed': False}


def validate_subset(engine):
    texts = [json.loads(line)['text'] for line in Path('data/heldout/fineweb/documents.jsonl').open()][:32]
    # Use canonical eager FP32 evaluation without compiling a second family of
    # shapes/precision or consuming RNG to construct a duplicate model.
    compiled = [(module, module.__dict__.pop('forward')) for module in engine.model.modules()
                if 'forward' in module.__dict__]
    try:
        score = evaluate_bpb(engine.model, texts, tiktoken.get_encoding('gpt2'), context=1024)
    finally:
        for module, forward in compiled:
            module.forward = forward
        engine.model.train()
    score['selection'] = 'fixed first 32 frozen FineWeb documents; monitoring only, no model selection'
    return score


def run_training(identity, *, pilot):
    gate = json.loads((ROOT/'resume-check/resume-check.json').read_text())
    assert gate['status'] == 'passed' and gate['identity'] == identity
    if not pilot:
        prior = json.loads((ROOT/'pilot/pilot.json').read_text())
        assert prior['status'] == 'passed' and prior['identity'] == identity
        assert prior['measured_seconds_including_overheads'] >= 900
    folder = ROOT/('pilot' if pilot else 'training')
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'identity.json').exists():
        assert json.loads((folder/'identity.json').read_text()) == identity
    else:
        atomic_json(folder/'identity.json', identity)
    engine = make_engine(identity)
    step = restore_progress(engine, folder, identity=identity) if (folder/'latest.json').exists() else 0
    ledger = folder/'updates.jsonl'
    if not step and ledger.exists() and ledger.stat().st_size:
        raise ValueError('uncheckpointed initial ledger exists; preserve and review before starting')
    ledger.touch(exist_ok=True)
    interrupted = []
    def stop(signum, frame):
        interrupted.append(signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    launch_start = time.perf_counter()
    measurement_start = None
    rows, checkpoint_seconds, validation_seconds = [], 0., 0.
    torch.cuda.reset_peak_memory_stats()
    while step < STOP_UPDATE:
        row = engine.update(step)
        step += 1
        row['unix_time'] = time.time()
        append(ledger, row)
        rows.append(row)
        if pilot and len(rows) == 5:
            measurement_start = time.perf_counter()
        measured = 0. if measurement_start is None else time.perf_counter()-measurement_start
        finish_pilot = pilot and measured >= 900
        checkpoint = step % 50 == 0 or step in MILESTONES or finish_pilot or bool(interrupted)
        if checkpoint:
            receipt = save_progress(engine, folder, step=step, identity=identity, milestone=step in MILESTONES)
            checkpoint_seconds += receipt['checkpoint_seconds']
        if step % 500 == 0 and not pilot:
            began = time.perf_counter()
            score = validate_subset(engine)
            elapsed = time.perf_counter()-began
            validation_seconds += elapsed
            append(folder/'monitor-validation.jsonl', dict(step=step, targets=engine.stream.cursor,
                                                          seconds=elapsed, fineweb_32=score))
        if step % 10 == 0:
            append(folder/'telemetry.jsonl', dict(step=step, unix_time=time.time(), **power_sample()))
        heartbeat = {'stage': 'pilot' if pilot else 'training', 'step': step, 'targets': engine.stream.cursor,
            'article_target': STOP_UPDATE*TARGETS_PER_UPDATE, 'loss': row['loss'],
            'latest_update_seconds': row['update_seconds'], 'unix_time': time.time(),
            'launch_elapsed_seconds': time.perf_counter()-launch_start}
        atomic_json(folder/'heartbeat.json', heartbeat)
        print(json.dumps(heartbeat), flush=True)
        if interrupted or finish_pilot:
            break
    if interrupted:
        atomic_json(folder/'interruption.json', {'signals': interrupted, 'step': step,
            'checkpoint': json.loads((folder/'latest.json').read_text()), 'resume_required': True})
        raise SystemExit(128+interrupted[0])
    if pilot:
        measured_rows = rows[5:]
        elapsed = time.perf_counter()-measurement_start
        targets = sum(r['valid_targets'] for r in measured_rows)
        rate = targets/elapsed
        result = {'status': 'passed', 'identity': identity, 'warmup_updates': 5,
            'warmup_seconds_including_compilation': sum(r['update_seconds'] for r in rows[:5]),
            'measured_updates': len(measured_rows), 'measured_valid_targets': targets,
            'measured_seconds_including_overheads': elapsed, 'end_to_end_valid_targets_per_second': rate,
            'update_seconds_median': statistics.median(r['update_seconds'] for r in measured_rows),
            'update_seconds_min': min(r['update_seconds'] for r in measured_rows),
            'update_seconds_max': max(r['update_seconds'] for r in measured_rows),
            'checkpoint_seconds_this_launch': checkpoint_seconds, 'validation_seconds_this_launch': validation_seconds,
            'cpu_data_preparation_seconds': sum(r['cpu_data_preparation_seconds'] for r in measured_rows),
            'cuda_forward_backward_seconds': sum(r['forward_backward_cuda_seconds'] for r in measured_rows),
            'allocated_peak': torch.cuda.max_memory_allocated(), 'reserved_peak': torch.cuda.max_memory_reserved(),
            'finite_loss_and_gradient_checks': all(r['finite_checks_passed'] for r in rows),
            'estimated_500m_training_seconds': STOP_UPDATE*TARGETS_PER_UPDATE/rate,
            'eta_limits': 'projection includes observed checkpoint overhead; excludes final evaluation/export and future interruptions',
            'pilot_is_separate_from_article_training': True}
        atomic_json(folder/'pilot.json', result)
        print(json.dumps({k:v for k,v in result.items() if k != 'identity'}), flush=True)
    else:
        assert step == STOP_UPDATE and engine.stream.cursor == 500039680
        latest = json.loads((folder/'latest.json').read_text())
        final = load_checkpoint(folder/latest['file'])
        assert final['step'] == STOP_UPDATE and final['targets'] == 500039680
        assert all(torch.isfinite(p).all().item() for p in final['model'].values())
        atomic_json(folder/'campaign.json', {'status': 'article_milestone_complete', 'identity': identity,
            'completed_updates': step, 'targets': final['targets'], 'parameters': 125226240,
            'tokens_per_parameter': final['targets']/125226240, 'full_campaign_complete': False,
            'full_horizon_updates': HORIZON, 'checkpoint': latest, 'source_files': lineage()})
        print('ARTICLE MILESTONE COMPLETE: 500039680 targets; full 20N campaign intentionally incomplete.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['resume-check','pilot','train'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = settings()
    if args.mode == 'resume-check':
        run_resume(identity)
    else:
        run_training(identity, pilot=args.mode == 'pilot')


if __name__ == '__main__':
    main()
