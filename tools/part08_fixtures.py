"""Checked teaching calculations for Part 8; these are not GPU measurements."""
from pathlib import Path
import json
import math
import torch
from torch.nn import functional as F
from drm.models.gpt3_configs import get_config, parameter_counts


def run():
    counts = parameter_counts(get_config('drm-gpt-125m'))
    n = counts['params_total']
    assert n == 125_226_240
    per_update = 64 * 2048
    full_steps = math.ceil(20 * n / per_update)
    article_steps = math.ceil(500_000_000 / per_update)
    text = 'café'
    encoded = list(text.encode('utf-8'))
    x = torch.tensor([[1., 2.], [3., -1.], [-2., 1.], [0.5, 3.]], dtype=torch.float64)
    y = torch.tensor([0, 1, 1, 0])
    initial = torch.tensor([[.2, -.3], [.4, .1]], dtype=torch.float64)
    full = initial.clone().requires_grad_()
    full_loss = F.cross_entropy(x @ full, y)
    full_loss.backward()
    split = initial.clone().requires_grad_()
    split_loss = 0.
    for a, b in [(0, 3), (3, 4)]:
        loss = F.cross_entropy(x[a:b] @ split, y[a:b], reduction='sum') / len(y)
        loss.backward()
        split_loss += loss.item()
    gap = (full.grad - split.grad).abs().max().item()
    assert gap < 1e-14
    assert abs(full_loss.item() - split_loss) < 1e-14
    weight = torch.tensor([1.], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.AdamW([weight], lr=.1, betas=(.9, .999), eps=1e-8, weight_decay=.01,
                           foreach=False, fused=False)
    weight.grad = torch.tensor([.2], dtype=torch.float64)
    opt.step()
    expected = 1 * (1 - .1 * .01) - .1 * .2 / (.2 + 1e-8)
    assert abs(weight.item() - expected) < 1e-14
    return {
        'classification': 'verified teaching fixtures and configured budgets; no Spark performance results',
        'model_counts': counts,
        'budget': {'theoretical_20N': 20*n, 'targets_per_update': per_update,
                   'full_steps': full_steps, 'full_rounded_targets': full_steps*per_update,
                   'article_steps': article_steps, 'article_targets': article_steps*per_update,
                   'article_tokens_per_parameter': article_steps*per_update/n,
                   'minimum_uint16_stream_payload_bytes': (full_steps*per_update+1)*2},
        'utf8': {'text': text, 'codepoints': len(text), 'bytes': encoded, 'byte_count': len(encoded),
                 'note': 'UTF-8 bytes are not GPT-2 token IDs; no tokenization claim is made'},
        'accumulation': {'x': x.tolist(), 'y': y.tolist(), 'initial_weights': initial.tolist(),
                         'full_loss': full_loss.item(), 'split_loss': split_loss,
                         'full_gradient': full.grad.tolist(), 'split_gradient': split.grad.tolist(),
                         'maximum_gradient_gap': gap, 'uneven_targets': [3, 1],
                         'toy_loss_sums': [6., .2], 'correct_target_mean': 6.2/4,
                         'incorrect_mean_of_microbatch_means': ((6/3)+(.2/1))/2},
        'adamw': {'initial_weight': 1., 'gradient': .2, 'learning_rate': .1,
                  'weight_decay': .01, 'beta1': .9, 'beta2': .999, 'epsilon': 1e-8,
                  'first_m': .02, 'first_v': .00004, 'bias_corrected_m': .2,
                  'bias_corrected_v': .04, 'new_weight': weight.item()},
        'precision': {'fp32_bits': {'sign':1,'exponent':8,'fraction':23},
                      'bf16_bits': {'sign':1,'exponent':8,'fraction':7},
                      'fp32_weights_bytes': n*4, 'bf16_weight_copy_bytes': n*2,
                      'warning': 'BF16 autocast does not halve all training state; weights and AdamW states remain FP32'},
        'roofline_toy': {'bandwidth_GB_s':100, 'arithmetic_intensity_FLOP_byte':100,
                         'compute_ceiling_TFLOP_s':100, 'bandwidth_ceiling_TFLOP_s':10,
                         'attainable_upper_bound_TFLOP_s':10,
                         'note':'hypothetical device, not Spark specifications or a measured result'},
    }


if __name__ == '__main__':
    result = run()
    path = Path(__file__).resolve().parents[1] / 'articles/part08/verified-examples.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('PART08 FIXTURES PASSED: budgets, UTF-8, accumulation gradients, AdamW, precision, roofline toy')
