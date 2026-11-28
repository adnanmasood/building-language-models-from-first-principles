"""Bounded, paired full-shape effective-batch timings and separate capacity probes."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import traceback
import numpy as np
import torch
from drm.data.shard import file_sha256
from drm.part08 import Part08GPT, FixedStream, canonical_config, optimizer_for, EOT
from drm.part08_training import Engine, compile_numerical, seed_all
from drm.train.target_budget import atomic_json


def fingerprint(model):
    return torch.cat([p.detach().flatten()[::max(1, p.numel() // 2048)].float().cpu()
                      for p in model.parameters()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('results/part08/optimization'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # FlashAttention accumulation is not promised bitwise deterministic. A
    # separate restart gate declares and checks numerical tolerances.
    folder = Path('data/train-full-horizon')
    manifest = folder / 'manifest.json'
    if not manifest.exists():
        raise ValueError('finish immutable full-horizon preparation before timing')
    verified = json.loads(Path('results/part08/preparation-verification.json').read_text())
    assert verified['status'] == 'passed' and verified['manifest_sha256'] == file_sha256(manifest)
    stream = FixedStream(manifest)
    common_ids = stream.read(0, 8 * 64 * 2048 + 1)
    output = {'status': 'running', 'warmup_updates': 2, 'timing_windows': 3,
              'source_files': {str(p): file_sha256(p) for base in ['src','tools','tests']
                               for p in sorted(Path(base).rglob('*.py'))},
              'updates_per_window': 2, 'common_updates': 8,
              'input_sha256': hashlib.sha256(common_ids.astype('<u2').tobytes()).hexdigest(),
              'data_manifest_sha256': file_sha256(manifest), 'cases': [], 'capacity_probes': [],
              'quality_tolerance': {'loss_abs': .03, 'sampled_parameter_max_abs': .0003,
                                    'sampled_parameter_rms': .00003},
              'clock': 'synchronized end-to-end update; warmup/compilation separately retained',
              'optimization_limit_seconds': 14400}
    began = time.perf_counter()
    reference = None

    def run(case, context=2048, effective_batch=64, updates=8, capacity=False):
        nonlocal reference
        if time.perf_counter() - began > output['optimization_limit_seconds']:
            raise TimeoutError('bounded optimization budget exhausted')
        seed_all()
        stream.cursor = 0
        model = Part08GPT(canonical_config(context), backend=case['backend']).cuda()
        optimizer = optimizer_for(model, fused=case['fused'])
        compile_numerical(model, mlp=case['compiled_mlp'], backend=case['backend'])
        engine = Engine(model, optimizer, stream, microbatch=case['microbatch'], backend=case['backend'],
                        effective_batch=effective_batch, aggregate_scalars=case['aggregate_scalars'])
        torch.cuda.reset_peak_memory_stats()
        row = dict(case, context=context, effective_batch=effective_batch, precision='bf16',
                   model_state_precision='float32', accumulation=effective_batch // case['microbatch'])
        start = time.perf_counter()
        try:
            rows = [engine.update(i) for i in range(updates)]
            values = [sum(r['update_seconds'] for r in rows[i:i+2]) / 2 for i in range(2, updates, 2)]
            if capacity:
                values = [r['update_seconds'] for r in rows[1:]]
            row.update(status='passed', updates=rows, total_elapsed_seconds=time.perf_counter()-start,
                       warmup_seconds=sum(r['update_seconds'] for r in rows[:2 if not capacity else 1]),
                       windows_seconds_per_update=values, median_seconds_per_update=statistics.median(values),
                       min_seconds_per_update=min(values), max_seconds_per_update=max(values),
                       median_valid_targets_per_second=effective_batch*context/statistics.median(values),
                       allocated_peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved())
            if not capacity:
                fp = fingerprint(model)
                if reference is None:
                    reference = (fp, rows[-1]['loss'])
                delta = (fp-reference[0]).abs()
                rms, maximum = delta.square().mean().sqrt().item(), delta.max().item()
                loss_delta = abs(rows[-1]['loss']-reference[1])
                passed = rms <= .00003 and maximum <= .0003 and loss_delta <= .03
                row['quality'] = {'passed': passed, 'sampled_parameter_max_abs': maximum,
                                  'sampled_parameter_rms': rms, 'final_loss_abs_difference': loss_delta}
                if not passed:
                    row['status'] = 'quality_gate_failed'
        except Exception as exc:
            row.update(status='failed', error=repr(exc), traceback=traceback.format_exc(),
                       total_elapsed_seconds=time.perf_counter()-start)
            print(traceback.format_exc(), flush=True)
        finally:
            del engine, optimizer, model
            gc.collect()
            torch.cuda.empty_cache()
        output['capacity_probes' if capacity else 'cases'].append(row)
        atomic_json(args.output / 'benchmark.json', output)
        print(json.dumps({k: v for k, v in row.items() if k not in ['updates', 'traceback']}), flush=True)
        return row

    base = {'backend': 'sdpa', 'microbatch': 4, 'fused': False,
            'compiled_mlp': False, 'aggregate_scalars': False}
    initial = [run(dict(base, backend=b, label=f'attention-{b}')) for b in ['sdpa', 'varlen', 'flex']]
    if initial[0]['status'] != 'passed':
        raise ValueError('dense reference baseline did not pass')
    def select(rows):
        valid = [r for r in rows if r['status'] == 'passed']
        if not valid:
            raise ValueError('no correct measured configuration')
        best = min(valid, key=lambda r: r['median_seconds_per_update'])
        return {k: best[k] for k in base}
    chosen = select(initial)
    # Each paired candidate changes one option; the comparison base is retained.
    for flag in ['aggregate_scalars', 'fused', 'compiled_mlp']:
        baseline = run(dict(chosen, label=f'{flag}-control'))
        candidate = run(dict(chosen, **{flag: True}, label=f'{flag}-enabled'))
        chosen = select([baseline, candidate])
    batch_cases = [run(dict(chosen, microbatch=m, label=f'batch-{m}')) for m in [4, 8, 16, 32]]
    chosen = select(batch_cases)
    output['selected'] = chosen
    selected_row = min([r for r in batch_cases if r['status'] == 'passed'],
                       key=lambda r: r['median_seconds_per_update'])
    data_fraction = sum(r['cpu_data_preparation_seconds'] for r in selected_row['updates'][2:]) / sum(
        r['update_seconds'] for r in selected_row['updates'][2:])
    output['input_prefetch'] = {'implemented': False, 'measured_cpu_data_fraction': data_fraction,
        'reason': 'bounded exploration prioritizes measured dominant costs; synchronous mmap preparation retained with exact order'}
    # Independent model position tables; these never change the canonical model.
    for context in [1024, 2048, 4096]:
        for microbatch in [4, 8]:
            run(dict(chosen, microbatch=microbatch, label=f'capacity-{context}-{microbatch}'),
                context=context, effective_batch=microbatch, updates=4, capacity=True)
    output['status'] = 'complete'
    output['total_elapsed_seconds'] = time.perf_counter()-began
    atomic_json(args.output / 'benchmark.json', output)
    atomic_json(args.output / 'selected.json', {'selected': chosen, 'benchmark_sha256': file_sha256(args.output/'benchmark.json'),
                'data_manifest_sha256': file_sha256(manifest), 'article_stop_updates': 3815, 'schedule_horizon_updates': 19109})
    print(json.dumps({'status': 'complete', 'selected': chosen}), flush=True)


if __name__ == '__main__':
    main()
