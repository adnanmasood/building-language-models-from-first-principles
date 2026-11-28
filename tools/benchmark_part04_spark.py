"""Fresh-weight synthetic recurrent training throughput; no corpus or checkpoints."""
import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from drm.models.rnn import RecurrentLM


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hash(state):
    return hashlib.sha256(''.join(k + tensor_hash(v) for k, v in sorted(state.items())).encode()).hexdigest()


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8,
                            weight_decay=.01, foreach=False, fused=False)


def update(model, opt, inputs, targets):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
    loss.backward()
    opt.step()
    return loss


def check_one_step(canonical, tokens, candidate_device='cuda'):
    """Check computation and each AdamW step without assuming identical FP32 updates.

    A retained v1 diagnostic showed that near-zero gradient rounding can be
    amplified by Adam's epsilon. Keep the original forward/gradient tolerances,
    add an FP64 gradient oracle, and verify each optimizer against its own
    recorded gradient. Cross-device parameter disagreement remains reported.
    """
    models = {'cpu': copy.deepcopy(canonical),
              'candidate': copy.deepcopy(canonical).to(candidate_device),
              'oracle': copy.deepcopy(canonical).double()}
    x, y = tokens[:2, :8], tokens[:2, 1:9]
    logits, losses, gradients, optimizers = {}, {}, {}, {}
    for key, model in models.items():
        device = next(model.parameters()).device
        optimizers[key] = optimizer(model)
        optimizers[key].zero_grad(set_to_none=True)
        prediction = model(x.to(device))
        loss = F.cross_entropy(prediction.flatten(0, 1), y.to(device).flatten())
        loss.backward()
        logits[key] = prediction.detach().cpu()
        losses[key] = loss.detach().cpu()
        gradients[key] = {name: p.grad.detach().cpu().clone()
                          for name, p in model.named_parameters()}
        assert all(torch.isfinite(g).all() for g in gradients[key].values())
        del prediction, loss
    torch.testing.assert_close(logits['cpu'], logits['candidate'], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(losses['cpu'], losses['candidate'], rtol=2e-4, atol=2e-5)
    for key in ['cpu', 'candidate']:
        torch.testing.assert_close(logits[key].double(), logits['oracle'], rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(losses[key].double(), losses['oracle'], rtol=2e-4, atol=2e-5)
        optimizers[key].step()
    updated = {key: dict(model.named_parameters()) for key, model in models.items()}
    rows = []
    for name, initial in canonical.named_parameters():
        cg, gg, og = (gradients[key][name] for key in ['cpu', 'candidate', 'oracle'])
        torch.testing.assert_close(cg, gg, rtol=1e-3, atol=2e-5)
        row = {'name': name, 'elements': initial.numel()}
        for key, gradient in [('cpu', cg), ('candidate', gg)]:
            error = gradient.double() - og
            oracle_norm = torch.linalg.vector_norm(og).item()
            error_norm = torch.linalg.vector_norm(error).item()
            relative = error_norm / oracle_norm if oracle_norm else error_norm
            assert relative <= 1e-4, 'Gradient disagrees with FP64 oracle: ' + name
            torch.testing.assert_close(gradient.double(), og, rtol=1e-3, atol=2e-5)
            g = gradient.double()
            expected = initial.detach().double() * (1 - .001 * .01) - .001 * g / (g.abs() + 1e-8)
            actual = updated[key][name].detach().cpu().double()
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            row[key + '_gradient_oracle_relative_l2'] = relative
            row[key + '_gradient_oracle_max_abs'] = error.abs().max().item()
            row[key + '_adamw_formula_max_abs'] = (actual - expected).abs().max().item()
        cp = updated['cpu'][name].detach().cpu()
        gp = updated['candidate'][name].detach().cpu()
        row['cross_device_parameter_max_abs'] = (cp - gp).abs().max().item()
        row['original_parameter_tolerance_mismatches'] = int(
            (~torch.isclose(cp, gp, rtol=1e-3, atol=2e-5)).sum().item())
        rows.append(row)
    return {'candidate_device': candidate_device,
            'forward_backward_and_adamw_formula': 'passed',
            'logits_loss_tolerance': {'rtol': 2e-4, 'atol': 2e-5},
            'gradient_tolerance': {'rtol': 1e-3, 'atol': 2e-5},
            'oracle_relative_l2_limit': 1e-4,
            'adamw_formula_tolerance': {'rtol': 1e-6, 'atol': 1e-7},
            'original_parameter_tolerance': {'rtol': 1e-3, 'atol': 2e-5},
            'cross_device_parameters_are_diagnostic_only': True,
            'named_parameters': rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true', help='CPU-only implementation check; not publication benchmark')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError('CUDA required: refusing CPU-only benchmark fallback')
    tokens = torch.randint(1, 337, (64, 257), generator=torch.Generator().manual_seed(42))
    tokens[:, 0] = 0
    devices = ['cpu'] if args.smoke else ['cpu', 'cuda']
    warmup, measured, repeats = (1, 2, 1) if args.smoke else (5, 20, 5)
    batches = [8] if args.smoke else [8, 64]
    lengths = [32] if args.smoke else [32, 64, 128, 256]
    result = {'protocol': 'part04-fresh-recurrent-v2', 'status': 'running', 'smoke': args.smoke,
        'environment': {'platform': platform.platform(), 'python': sys.version, 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'cpu_threads': 2, 'interop_threads': 1, 'tf32': False},
        'config': {'seed': 42, 'vocab': 337, 'embedding': 32, 'hidden': 128, 'dtype': 'float32',
            'warmup_updates': warmup, 'measured_updates': measured, 'repeats': repeats,
            'optimizer': {'name': 'AdamW', 'lr': .001, 'betas': [.9, .999], 'eps': 1e-8,
                          'weight_decay': .01, 'foreach': False, 'fused': False},
            'clipping': False, 'autocast': False, 'compile': False},
        'source_sha256': {name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
             for name in ['tools/benchmark_part04_spark.py', 'src/drm/models/rnn.py', 'src/drm/models/base.py']},
        'input_sha256': tensor_hash(tokens), 'checks': [], 'cases': []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2) + '\n')
        tmp.replace(args.output)
    begin = time.monotonic()
    try:
        for architecture in ['rnn', 'lstm']:
            torch.manual_seed(42)
            canonical = RecurrentLM(337, 32, 128, architecture)
            initial = copy.deepcopy(canonical.state_dict())
            params = sum(x.numel() for x in canonical.parameters())
            assert params == {'rnn': 74865, 'lstm': 136689}[architecture]
            if not args.smoke:
                check = check_one_step(canonical, tokens)
                result['checks'].append(dict(architecture=architecture, **check))
            for device in devices:
                for batch in batches:
                    for length in lengths:
                        x = tokens[:batch, :length].contiguous().to(device)
                        y = tokens[:batch, 1:length+1].contiguous().to(device)
                        case = {'architecture': architecture, 'device': device, 'batch': batch, 'length': length,
                            'parameters': params, 'initial_state_sha256': state_hash(initial),
                            'input_sha256': tensor_hash(x), 'target_sha256': tensor_hash(y), 'trials': []}
                        for repeat in range(repeats):
                            if time.monotonic() - begin > 1800:
                                raise TimeoutError('30-minute active benchmark budget reached')
                            model = copy.deepcopy(canonical).to(device)
                            assert state_hash(model.state_dict()) == state_hash(initial)
                            opt = optimizer(model)
                            for _ in range(warmup):
                                loss = update(model, opt, x, y)
                            assert torch.isfinite(loss).item()
                            if device == 'cuda':
                                torch.cuda.synchronize()
                                torch.cuda.reset_peak_memory_stats()
                            start = time.perf_counter()
                            for _ in range(measured):
                                loss = update(model, opt, x, y)
                            if device == 'cuda':
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter() - start
                            assert torch.isfinite(loss).item()
                            case['trials'].append({'repeat': repeat, 'elapsed_seconds': elapsed,
                                'tokens_per_second': measured * batch * length / elapsed,
                                'ms_per_update': 1000 * elapsed / measured, 'final_loss': loss.item(),
                                'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
                                'peak_reserved_bytes': torch.cuda.max_memory_reserved() if device == 'cuda' else None})
                            del model, opt, loss
                        rates = [r['tokens_per_second'] for r in case['trials']]
                        case.update(median_tokens_per_second=statistics.median(rates),
                                    min_tokens_per_second=min(rates), max_tokens_per_second=max(rates))
                        result['cases'].append(case)
                        save()
                        print(f'{architecture:4s} {device:4s} B={batch:2d} T={length:3d} median={statistics.median(rates):.2f} tokens/s', flush=True)
            del canonical
        result['status'] = 'complete'
    except BaseException as error:
        result.update(status='failed', error=type(error).__name__ + ': ' + str(error))
        save()
        raise
    result['active_seconds'] = time.monotonic() - begin
    save()
    print(f'COMPLETE: {len(result["cases"])} cases, {repeats} repeats per case', flush=True)


if __name__ == '__main__':
    main()
