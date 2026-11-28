"""A toy two-layer copy diagnostic with held-out sequences and head ablations."""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from drm.models.attention_only import AttentionOnlyLM, induction_score
from drm.models.gpt import GPTConfig


@dataclass(frozen=True)
class ProbeConfig:
    vocab_size: int = 128
    width: int = 64
    heads: int = 4
    steps: int = 1200
    batch_size: int = 32
    eval_every: int = 100
    calibration_per_length: int = 32
    test_per_length: int = 64
    bootstrap_draws: int = 1000
    learning_rate: float = 0.002
    seed: int = 42


CALIBRATION_LENGTHS = (12, 18, 24, 30)
TEST_LENGTHS = (13, 19, 25, 31)
TRAIN_LENGTHS = tuple(length for length in range(8, 33) if length not in TEST_LENGTHS)


def draw_pairs(rng: np.random.Generator, *, batch: int, length: int,
               vocab_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw distinct IDs per row and create two examples with one shared prefix."""
    if length < 2 or vocab_size < 2 * length or batch < 1:
        raise ValueError('need at least two tokens per span and 2*length vocabulary slots')
    rows = np.broadcast_to(np.arange(vocab_size), (batch, vocab_size))
    distinct = rng.permuted(rows, axis=1)[:, : 2 * length].copy()
    fresh = torch.as_tensor(distinct, device=device, dtype=torch.long)
    first = fresh[:, :length]
    return torch.cat((first, first), dim=-1), fresh


@contextmanager
def ablate_head(model: AttentionOnlyLM, layer: int, head: int):
    """Zero one head's contribution before the shared output projection."""
    attention = model.blocks[layer].attn
    if not 0 <= head < attention.n_heads:
        raise ValueError('head index out of range')
    start = head * attention.head_dim
    end = start + attention.head_dim

    def remove_slice(_module, inputs):
        (heads,) = inputs
        masked = heads.clone()
        masked[..., start:end] = 0
        return (masked,)

    handle = attention.out_proj.register_forward_pre_hook(remove_slice)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def _measure(model, panel, *, intervention=None, maps=False):
    losses = {'repeated': [], 'fresh': []}
    correct = {'repeated': [], 'fresh': []}
    mass = {'repeated': [], 'fresh': []}
    previous = {'repeated': [], 'fresh': []}
    context = ablate_head(model, *intervention) if intervention is not None else nullcontext()
    with context:
        for length, repeated, fresh in panel:
            for key, tokens in [('repeated', repeated), ('fresh', fresh)]:
                # Query at L+i predicts token at L+i+1. Omit the final query,
                # which has no target in this example.
                logits = model(tokens[:, :-1])[:, length:]
                target = tokens[:, length + 1:]
                nll = F.cross_entropy(logits.transpose(1, 2), target, reduction='none')
                losses[key].append(nll.mean(dim=-1).cpu().numpy())
                correct[key].append((logits.argmax(dim=-1) == target).float().mean(dim=-1).cpu().numpy())
                if maps:
                    weights = torch.stack(model.attention_maps(tokens), dim=1)
                    mass[key].append(induction_score(weights, length).cpu().numpy())
                    positions = torch.arange(1, 2 * length, device=tokens.device)
                    previous[key].append(weights[..., positions, positions - 1].mean(-1).cpu().numpy())
    results = {}
    for key in losses:
        row = {'losses': np.stack(losses[key]), 'correct': np.stack(correct[key])}
        if maps:
            row.update(mass=np.concatenate(mass[key]), previous=np.concatenate(previous[key]))
        results[key] = row
    return results


def _metrics(records, lengths):
    summary = {}
    for key, values in records.items():
        weights = np.asarray(lengths) - 1
        row = {'sequences': int(values['losses'].size),
               'targets': int(values['losses'].shape[1] * weights.sum()),
               'cross_entropy_nats': float(np.average(values['losses'].mean(axis=1), weights=weights)),
               'top1_accuracy': float(np.average(values['correct'].mean(axis=1), weights=weights)),
               'by_span_length': [{'span_length': length,
                                   'cross_entropy_nats': float(nll.mean()), 'top1_accuracy': float(acc.mean())}
                                  for length, nll, acc in zip(lengths, values['losses'], values['correct'])]}
        if 'mass' in values:
            row['induction_attention_mass_by_layer_head'] = values['mass'].mean(axis=0).tolist()
            row['previous_position_mass_by_layer_head'] = values['previous'].mean(axis=0).tolist()
        summary[key] = row
    return summary


def _paired_delta(baseline, changed, lengths, *, draws, rng):
    """Resample paired sequences within each length, keeping the length mix fixed."""
    weights = np.asarray(lengths) - 1
    batch = baseline['losses'].shape[1]
    indices = rng.integers(batch, size=(draws, len(lengths), batch))
    rows = np.arange(len(lengths))[None, :, None]
    report = {}
    for key, name in [('losses', 'cross_entropy_delta_nats'), ('correct', 'top1_accuracy_delta')]:
        delta = changed[key] - baseline[key]
        samples = np.average(delta[rows, indices].mean(axis=-1), axis=-1, weights=weights)
        report[name] = float(np.average(delta.mean(axis=-1), weights=weights))
        report[f'{name}_paired_bootstrap_95'] = np.quantile(samples, [0.025, 0.975]).tolist()
    return report


@torch.inference_mode()
def _example_map(model, panel, *, layer, head):
    length, repeated, fresh = panel[0]
    maps = {}
    for key, tensor in [('repeated', repeated), ('fresh', fresh)]:
        row = tensor[:1]
        maps[key] = {'tokens': row[0].cpu().tolist(),
                     'weights': model.attention_maps(row)[layer][0, head].cpu().tolist()}
    return {'selection': 'first sequence of the first held-out span length',
            'span_length': length, 'matrix_axes': ['query_position', 'key_position'],
            'indices': 'zero-based', 'layer': layer + 1, 'head': head + 1,
            'aligned_query_key_pairs': [[length + i, i + 1] for i in range(length - 1)], **maps}


def run_probe(config: ProbeConfig, *, device: str = 'cpu') -> dict:
    """Train once and evaluate the predeclared diagnostic, regardless of outcome."""
    if min(config.steps, config.batch_size, config.eval_every, config.calibration_per_length,
           config.test_per_length, config.bootstrap_draws, config.width) < 1:
        raise ValueError('positive run lengths, widths, and batch sizes are required')
    if config.vocab_size < 64 or config.heads < 2 or config.width % config.heads:
        raise ValueError('require at least 64 vocabulary IDs and at least two equal-width heads')
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError('learning rate must be finite and positive')

    # Replayability does not depend on the training batch generator consuming
    # the same number of draws as any evaluation panel.
    training_rng, monitoring_rng, calibration_rng, test_rng, bootstrap_rng = [
        np.random.default_rng(seed) for seed in np.random.SeedSequence(config.seed).spawn(5)]
    torch.manual_seed(config.seed)
    model = AttentionOnlyLM(GPTConfig(config.vocab_size, context_length=64, d_model=config.width,
                                      n_layers=2, n_heads=config.heads, use_sdpa=True)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.0)

    def panel(rng, lengths, count):
        return [(length, *draw_pairs(rng, batch=count, length=length,
                                     vocab_size=config.vocab_size, device=device)) for length in lengths]

    monitoring = panel(monitoring_rng, CALIBRATION_LENGTHS, min(config.calibration_per_length, 8))
    calibration = panel(calibration_rng, CALIBRATION_LENGTHS, config.calibration_per_length)
    test = panel(test_rng, TEST_LENGTHS, config.test_per_length)
    curve = []

    def snapshot(step, train_loss):
        model.eval()
        curve.append({'step': step, 'last_train_batch_cross_entropy_nats': train_loss,
                      'monitoring': _metrics(_measure(model, monitoring, maps=True), CALIBRATION_LENGTHS)})
        model.train()

    started = time.perf_counter()
    snapshot(0, None)
    for step in range(1, config.steps + 1):
        length = int(training_rng.choice(TRAIN_LENGTHS))
        repeated, _ = draw_pairs(training_rng, batch=config.batch_size, length=length,
                                 vocab_size=config.vocab_size, device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(repeated[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), repeated[:, 1:])
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f'nonfinite loss on step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % config.eval_every == 0 or step == config.steps:
            snapshot(step, loss_value)
    training_with_monitoring_seconds = time.perf_counter() - started

    model.eval()
    calibration_report = _metrics(_measure(model, calibration, maps=True), CALIBRATION_LENGTHS)
    layer = 1  # Inspect second-layer candidates a priori.
    difference = (np.asarray(calibration_report['repeated']['induction_attention_mass_by_layer_head']) -
                  np.asarray(calibration_report['fresh']['induction_attention_mass_by_layer_head']))
    # Deterministic tie breaks pick different heads even if all gaps match.
    ordered = sorted(range(config.heads), key=lambda head: (difference[layer, head], head))
    control, candidate = ordered[0], ordered[-1]
    baseline_data = _measure(model, test, maps=True)
    baseline = _metrics(baseline_data, TEST_LENGTHS)
    ablations = {}
    for tag, head in [('candidate', candidate), ('control', control)]:
        changed = _measure(model, test, intervention=(layer, head))
        ablations[tag] = {'layer': layer + 1, 'head': head + 1,
                          'intervention': 'zero the selected head immediately before its output projection',
                          'metrics': _metrics(changed, TEST_LENGTHS),
                          'deltas': {condition: _paired_delta(baseline_data[condition], changed[condition], TEST_LENGTHS,
                                                              draws=config.bootstrap_draws, rng=bootstrap_rng)
                                     for condition in baseline}}
    return {'status': 'complete', 'experiment': 'part09-synthetic-induction',
            'device_type': torch.device(device).type, 'precision': 'float32', 'torch_version': torch.__version__,
            'probe_config': asdict(config), 'model_config': model.config.to_dict(),
            'parameters_total': sum(p.numel() for p in model.parameters()),
            'optimizer': {'name': 'AdamW', 'weight_decay': 0.0, 'max_gradient_norm': 1.0},
            'split': {'training_span_lengths': list(TRAIN_LENGTHS), 'calibration_span_lengths': list(CALIBRATION_LENGTHS),
                      'test_span_lengths': list(TEST_LENGTHS), 'stream_order': ['train', 'monitor', 'calibration', 'test', 'bootstrap'],
                      'generator': 'independent NumPy SeedSequence children', 'train_span_selection': 'uniform over allowed lengths',
                      'repeated': 'distinct uniformly drawn tokens in the first span, then exact repetition',
                      'fresh': 'same first span, then a distinct disjoint span sampled without replacement'},
            'scoring': {'copy_targets': 'the targets after second-half queries with an in-sequence successor',
                        'averaging': 'loss and accuracy weighted by number of scored targets; attention mass by sequence',
                        'bootstrap': 'paired sequence resampling stratified by test span length, conditional on this trained model',
                        'fresh_attention_control': 'score the same query and key positions as in repeats; content differs',
                        'selection': 'rank second-layer repeat-minus-fresh attention on calibration sequences; ablate highest and lowest',
                        'uniform_causal_mass_by_test_span': {str(length): float(np.mean(1 / (np.arange(length, 2 * length - 1) + 1)))
                                                           for length in TEST_LENGTHS}},
            'training_curve': curve, 'calibration': calibration_report, 'baseline': baseline,
            'candidate': {'layer': layer + 1, 'head': candidate + 1, 'repeat_minus_fresh_mass': float(difference[layer, candidate])},
            'control': {'layer': layer + 1, 'head': control + 1, 'repeat_minus_fresh_mass': float(difference[layer, control])},
            'ablation': ablations, 'attention_map': _example_map(model, test, layer=layer, head=candidate),
            'timing_seconds': {'training_and_monitoring': training_with_monitoring_seconds,
                               'whole_probe': time.perf_counter() - started}}
