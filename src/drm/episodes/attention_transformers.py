"""Measured Parts 5–7 experiments, with honest boundaries around production work.

The default smoke run is a tiny offline integration check. Configuration can
increase the architecture, corpus, and complete training horizon; no run from
this module alone approves an episode for publication or verifies reference
BERT/GPT-2 weights. Those reference checks remain separate fidelity evidence.
"""
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from .early import _figure, _prompt_panel, _row, _training
from ..eval.bpb import evaluate_bpb
from ..experiment import load_corpus, save_episode_result, seed_all
from ..models.attention import AttentionLM, CausalSelfAttention, causal_mask, explicit_attention
from ..models.base import Sampler
from ..models.gpt import GPT, GPTConfig
from ..provenance import RunRecord, write_json
from ..tokenizers import BPETokenizer, BPETrainer, CharTokenizer
from ..train.loop import train_model
from ..train.throughput import synchronize
from ..viz.theme import COLORS, apply_drm_theme


def _base_config(config, tokenizer, context):
    options = dict(d_model=16 if config['tier'] == 'smoke' else 256,
                   n_layers=2 if config['tier'] == 'smoke' else 6,
                   n_heads=2 if config['tier'] == 'smoke' else 8, dropout=0.0)
    supplied = dict(config.get('model', {}))
    allowed = {f.name for f in fields(GPTConfig)} - {'vocab_size', 'context_length'}
    if set(supplied) - allowed:
        raise ValueError(f'unsupported model overrides: {sorted(set(supplied) - allowed)}')
    options.update(supplied)
    return GPTConfig(vocab_size=tokenizer.vocab_size, context_length=context, **options)


def _fit(record, name, model, tokenizer, train, validation, config, constructor):
    folder = record.directory / 'models' / name
    folder.mkdir(parents=True)
    tokenizer.save(folder / 'tokenizer.json')
    write_json(folder / 'constructor.json', constructor)
    training = _training(config, context_length=model.context_length, eot_id=tokenizer.eot_id)
    # Evaluate before training using exactly the same document/byte contract.
    model.to(training.device)
    initial = evaluate_bpb(model, tokenizer, validation, context_length=model.context_length)
    trained = train_model(model, [tokenizer.encode(text) for text in train], training, folder)
    row = _row(name, model, tokenizer, validation, folder, constructor,
               tokens_seen=trained['tokens_seen'],
               training_seconds=sum(h['time_s'] for h in trained['history']),
               checkpoint=trained['checkpoint'], evaluation_window=model.context_length)
    row.update(initial_evaluation=initial, training_steps=trained['step'],
               training_completed=trained['completed'],
               metrics_file=str(folder / 'metrics.jsonl'),
               run_id=record.run_id, tier=record.config['tier'])
    return row, trained['history']


def _samples(record, model, name, tokenizer, config):
    prompts, panel_path = _prompt_panel(record.root)
    count = int(config.get('sample_tokens', 4 if record.config['tier'] == 'smoke' else 100))
    if count < 1:
        raise ValueError('sample_tokens must be positive')
    mapping = tokenizer.vocab if isinstance(tokenizer, BPETokenizer) else tokenizer.id_to_bytes
    result = {'model': name, 'run_id': record.run_id, 'tier': record.config['tier'],
              'panel_sha256': hashlib.sha256(panel_path.read_bytes()).hexdigest(),
              'max_new_tokens': count, 'seed': 42, 'samples': []}
    for entry in prompts:
        prompt = entry if isinstance(entry, str) else entry['text']
        ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
        row = {'prompt': prompt}
        for label, temperature in [('greedy', 0.), ('sampled', .8)]:
            continuation = model.generate(ids, count, Sampler(temperature=temperature, top_p=.95, seed=42))[len(ids):]
            raw = b''.join(mapping[i] for i in continuation if i != tokenizer.eot_id)
            try:
                decoded, invalid = raw.decode('utf-8'), False
            except UnicodeDecodeError:
                decoded, invalid = raw.decode('utf-8', errors='replace'), True
            row[label] = {'continuation': decoded, 'token_ids': continuation,
                          'invalid_utf8_replaced_for_display': invalid}
        result['samples'].append(row)
    path = record.directory / 'samples' / f'{name}.json'
    write_json(path, result)
    return str(path)


def _learning_figures(record, rows, histories, metadata):
    from matplotlib import pyplot as plt
    figures = []
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, history in histories.items():
        ax.plot([h['tokens_seen'] for h in history], [h['loss'] for h in history], label=name.removeprefix('drm-'))
    ax.set(xlabel='actual training target tokens seen', ylabel='training negative log-likelihood (nats)',
           title='Recorded optimization trajectories; independently trained variants')
    ax.legend(fontsize=7)
    figures.append(_figure(record, 'D01', fig, metadata))
    figures.append(_bpb_figure(record, rows, metadata, 'D02', 'Measured held-out causal bits per byte'))
    return figures


def _bpb_figure(record, rows, metadata, number, title):
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(max(8, .9 * len(rows)), 5))
    values = [row['bpb'] for row in rows]
    ax.bar(range(len(rows)), values, color=COLORS['teal'])
    for i, value in enumerate(values):
        ax.annotate(f'{value:.3f}', (i, value), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(range(len(rows)), [_display_name(r['model']) for r in rows], fontsize=8)
    ax.set(ylabel='bits per raw UTF-8 byte', title=title)
    return _figure(record, number, fig, metadata)


def _display_name(name):
    label = name.removeprefix('drm-').removeprefix('gpt-char-').removeprefix('gpt-')
    match = re.match(r'(.+)-(\d+)p$', label)
    return f'{match[1]}\nN={int(match[2]):,}' if match else label


def _scoreboard(record, rows, metadata):
    """Only combine matching raw validation documents and run tiers."""
    previous = []
    excluded = []
    for part in range(1, record.config['part']):
        path = record.root / 'results' / f'part{part:02d}' / f"latest-{record.config['tier']}.json"
        if not path.is_file():
            continue
        other = json.loads(path.read_text())
        if other.get('corpus', {}).get('validation_sha256') != metadata['validation_sha256']:
            excluded.append({'part': part, 'reason': 'different validation document hash'})
        else:
            previous.extend(other.get('models', []))
    names = {r['model'] for r in rows}
    # Unsmooth count models can have infinite BPB, serialized as a named state.
    # Do not coerce that state into a fabricated finite score or a plotting error.
    compared = [r for r in previous if r.get('model') not in names
                and isinstance(r.get('bpb'), (int, float)) and np.isfinite(r['bpb'])] + rows
    path = _bpb_figure(record, compared, metadata, 'SB', 'Same raw validation documents; tokenizer/context differences remain')
    return path, excluded


@torch.no_grad()
def _attention_checks(config):
    seed_all(config.get('seed', 42))
    q, k, v = [torch.randn(1, 2, 6, 4, dtype=torch.float64) for _ in range(3)]
    mask = causal_mask(6, 6)
    explicit, weights = explicit_attention(q, k, v, mask=mask)
    sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
    unmasked = CausalSelfAttention(8, 2, causal=False).double().eval()
    causal = CausalSelfAttention(8, 2).double().eval()
    x = torch.randn(1, 6, 8, dtype=torch.float64)
    permutation = torch.tensor([4, 0, 3, 1, 5, 2])
    changed = x.clone(); changed[:, 4:] += torch.randn_like(changed[:, 4:])
    variance = []
    trials = int(config.get('variance_trials', 4096))
    if trials < 2:
        raise ValueError('variance_trials must be >= 2')
    for dimension in config.get('variance_dimensions', [4, 16, 64]):
        if int(dimension) < 1:
            raise ValueError('variance dimensions must be positive')
        a, b = torch.randn(2, trials, int(dimension), dtype=torch.float64)
        scores = (a * b).sum(-1)
        variance.append({'head_dimension': int(dimension), 'trials': trials,
                         'unscaled_score_variance': float(scores.var(unbiased=True)),
                         'scaled_score_variance': float((scores / dimension ** .5).var(unbiased=True))})
    # Exact, archived three-token/four-feature example, rather than decorative numbers.
    example_x = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.]], dtype=torch.float64)
    wq = torch.eye(4, dtype=torch.float64)
    wk = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.], [0., 0., 1., 0.]], dtype=torch.float64)
    wv = torch.diag(torch.tensor([1., 2., 1., 2.], dtype=torch.float64))
    eq, ek, ev = example_x @ wq, example_x @ wk, example_x @ wv
    out, example_weights = explicit_attention(eq, ek, ev, mask=causal_mask(3, 3))
    return {'explicit_sdpa_max_abs_error': float((explicit - sdpa).abs().max()),
            'unmasked_permutation_max_abs_error': float((unmasked(x[:, permutation]) - unmasked(x)[:, permutation]).abs().max()),
            'future_perturbation_max_abs_error': float((causal(x)[:, :4] - causal(changed)[:, :4]).abs().max()),
            'forbidden_attention_max': float(weights.masked_select(~mask).abs().max()),
            'sdpa_device': 'cpu', 'sdpa_dtype': 'float64', 'fused_backend_claimed': False,
            'variance': variance,
            'worked_qkv': {'x': example_x.tolist(), 'wq': wq.tolist(), 'wk': wk.tolist(), 'wv': wv.tolist(),
                           'q': eq.tolist(), 'k': ek.tolist(), 'v': ev.tolist(),
                           'weights': example_weights.tolist(), 'output': out.tolist()}}


def _part5(config, record, train, validation, tokenizer, metadata):
    from matplotlib import pyplot as plt
    context = _training(config).context_length
    width = int(config.get('d_model', config.get('model', {}).get('d_model', 16 if config['tier'] == 'smoke' else 64)))
    rows, histories, samples, heatmaps = [], {}, [], {}
    stages = config.get('attention_stages', ['average', 'dot', 'qkv'])
    if not stages or len(stages) != len(set(stages)) or set(stages) - {'average', 'dot', 'qkv'}:
        raise ValueError('attention_stages must select unique average/dot/qkv stages')
    for stage in stages:
        seed_all(config.get('seed', 42))
        constructor = dict(vocab_size=tokenizer.vocab_size, d_model=width, context_length=context, stage=stage)
        model = AttentionLM(**constructor)
        name = f'drm-attn-{stage}-{model.num_params()}p'
        row, history = _fit(record, name, model, tokenizer, train, validation, config, constructor)
        rows.append(row); histories[name] = history
        samples.append(_samples(record, model, name, tokenizer, config))
        probe = [tokenizer.eot_id] + tokenizer.encode(validation[0])[:min(context, 12)-1]
        ids = torch.tensor([probe], device=next(model.parameters()).device)
        model.eval()
        with torch.no_grad():
            embedded = model.embedding(ids)
            if stage == 'average':
                matrix = torch.ones(len(probe), len(probe), device=ids.device).tril()
                matrix /= matrix.sum(-1, keepdim=True)
            else:
                _, matrix = model.attention(embedded, return_weights=True)
                matrix = matrix.reshape(-1, len(probe), len(probe))[0]
        heatmaps[stage] = {'token_ids': probe, 'weights': matrix.cpu().tolist()}
    checks = _attention_checks(config)
    write_json(record.directory / 'attention_checks.json', checks)
    figures = _learning_figures(record, rows, histories, metadata)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r['head_dimension'] for r in checks['variance']], [r['unscaled_score_variance'] for r in checks['variance']], marker='o', label='unscaled')
    ax.plot([r['head_dimension'] for r in checks['variance']], [r['scaled_score_variance'] for r in checks['variance']], marker='o', label='divided by square root of dimension')
    ax.set(xlabel='head dimension', ylabel='sample variance', title='Independent standard-normal query and key vectors'); ax.legend(fontsize=8)
    figures.append(_figure(record, 'D03', fig, metadata))
    fig, axes = plt.subplots(1, len(heatmaps), figsize=(4*len(heatmaps), 4), squeeze=False)
    for ax, (stage, evidence) in zip(axes[0], heatmaps.items()):
        ax.imshow(evidence['weights'], vmin=0, vmax=1, cmap='Blues', interpolation='nearest')
        ax.set(title=stage, xlabel='visible source position', ylabel='query position'); ax.grid(False)
    figures.append(_figure(record, 'D04', fig, metadata))
    return {'models': rows, 'training_history': histories, 'samples': samples, 'figures': figures,
            'attention_checks': checks, 'attention_heatmaps': heatmaps,
            'completed_experiments': ['independently trained causal average/dot/QKV selected stages',
                                      'fixed numeric QKV example', 'variance, causal, unmasked permutation and explicit/SDPA checks'],
            'production_ablations_remaining': ['trained attention-versus-recurrence retrieval task at matched budgets',
                                               'matched retrieval quality/runtime measurements with warmup and hardware metadata',
                                               'repeated-seed lesson corpus results and complete publication figure mapping']}


def _part6(config, record, train, validation, tokenizer, metadata):
    from matplotlib import pyplot as plt
    base = _base_config(config, tokenizer, _training(config).context_length)
    changes = {'baseline': {}, 'no_residual': {'residual': False}, 'no_norm': {'norm': 'none'},
               'postnorm': {'prenorm': False}, 'no_position': {'position': 'none'},
               'no_mlp': {'use_mlp': False}, 'single_head': {'n_heads': 1, 'n_kv_heads': 1},
               'sinusoidal': {'position': 'sinusoidal'}}
    variants = config.get('transformer_variants', list(changes))
    if not variants or len(variants) != len(set(variants)) or set(variants) - set(changes):
        raise ValueError(f'transformer_variants must select unique names from {list(changes)}')
    rows, histories, samples = [], {}, []
    for variant in variants:
        seed_all(config.get('seed', 42))
        selected = replace(base, **changes[variant])
        model = GPT(selected)
        name = f'drm-gpt-char-{variant}-{model.num_params()}p'
        row, history = _fit(record, name, model, tokenizer, train, validation, config, selected.to_dict())
        row['intervention'] = changes[variant]
        rows.append(row); histories[name] = history
        samples.append(_samples(record, model, name, tokenizer, config))
    figures = _learning_figures(record, rows, histories, metadata)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, history in histories.items():
        ax.plot([h['step'] for h in history], [h['grad_norm_before_clip'] for h in history], label=name.removeprefix('drm-gpt-char-'))
    ax.set(xlabel='optimizer step', ylabel='global gradient norm before clipping', title='Measured gradient norms; finite training is not a universal guarantee'); ax.legend(fontsize=7)
    figures.append(_figure(record, 'D03', fig, metadata))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(rows)), [r['params_total'] for r in rows], color=COLORS['teal'])
    ax.set_xticks(range(len(rows)), variants, fontsize=8)
    ax.set(ylabel='unique trainable parameters', title='Actual component-ablation parameter counts')
    figures.append(_figure(record, 'D04', fig, metadata))
    return {'models': rows, 'training_history': histories, 'samples': samples, 'figures': figures,
            'comparison_protocol': {'seed': config.get('seed', 42), 'variants': variants,
                                    'controlled': ['raw documents', 'optimizer schedule and step count', 'batch size', 'context length'],
                                    'not_controlled': ['parameter count after component removal', 'operation count and wall-clock time'],
                                    'interpretation': 'one-component interventions around supplied baseline; not equal-parameter causal attribution'},
            'completed_experiments': ['selected Transformer component variants independently trained for the full configured schedule'],
            'production_ablations_remaining': ['repeated-seed lesson corpus stability and quality runs',
                                               'published BERT-Mini fidelity/tokenizer/probe report in a separate fidelity run',
                                               *[f'unselected Transformer variant: {v}' for v in changes if v not in variants],
                                               'final publication figures and source-to-manuscript review']}


def _tokenization_stats(tokenizer, documents, contexts):
    mapping = tokenizer.vocab if isinstance(tokenizer, BPETokenizer) else tokenizer.id_to_bytes
    lengths, horizon = [], {str(context): [] for context in contexts}
    for text in documents:
        ids = tokenizer.encode(text)
        lengths.append(len(ids))
        prefix_bytes = np.concatenate(([0], np.cumsum([len(mapping[i]) for i in ids], dtype=np.int64)))
        for context in contexts:
            # Full token windows only, no cross-document concatenation or EOT bytes.
            if len(ids) >= context:
                horizon[str(context)].extend((prefix_bytes[context:]-prefix_bytes[:-context]).tolist())
    byte_count = sum(len(t.encode('utf-8')) for t in documents)
    return {'documents': len(documents), 'raw_bytes': byte_count, 'content_tokens': sum(lengths),
            'tokens_per_document': lengths, 'bytes_per_content_token': byte_count / sum(lengths),
            'full_window_byte_horizons': horizon,
            'window_policy': 'all full within-document token windows; no EOT; empty list means no full window'}


@torch.no_grad()
def _cache_probe(model, tokenizer, document, config):
    device = next(model.parameters()).device
    ids = ([tokenizer.eot_id] + tokenizer.encode(document))[:min(model.context_length, int(config.get('cache_probe_tokens', 24)))]
    if len(ids) < 2:
        raise ValueError('cache probe requires >= 2 tokens and a context length >= 2')
    tokens = torch.tensor([ids], device=device)
    was_training = model.training; model.eval()
    repetitions = int(config.get('cache_timing_repetitions', 2 if config['tier'] == 'smoke' else 10))
    if repetitions < 1:
        raise ValueError('cache_timing_repetitions must be positive')
    try:
        full = model(tokens)
        cache = model.new_cache()
        cached = torch.cat([model(tokens[:, i:i+1], cache) for i in range(len(ids))], 1)
        error = float((full-cached).abs().max())
        timings = {}
        for mode in ('uncached_prefix', 'cached_incremental'):
            durations = []
            for trial in range(repetitions+1):
                cache = model.new_cache()
                synchronize(device); start = time.perf_counter()
                for i in range(len(ids)):
                    model(tokens[:, :i+1]) if mode == 'uncached_prefix' else model(tokens[:, i:i+1], cache)
                synchronize(device)
                elapsed = time.perf_counter()-start
                if trial:
                    durations.append(elapsed)
            timings[mode] = {'trial_seconds': durations, 'median_seconds': float(np.median(durations)),
                             'processed_next_token_predictions': len(ids)}
        return {'token_ids': ids, 'max_abs_logit_error': error,
                'absolute_tolerance': float(config.get('cache_tolerance', 1e-5)),
                'passed': error <= float(config.get('cache_tolerance', 1e-5)),
                'timings': timings, 'warmup_trials': 1,
                'scope': 'fixed observed token sequence; includes first one-token prefill, excludes sampling/tokenization; no sliding context',
                'device': str(device)}
    finally:
        model.train(was_training)


def _part7(config, record, train, validation, supplied_tokenizer, metadata):
    from matplotlib import pyplot as plt
    character = supplied_tokenizer if isinstance(supplied_tokenizer, CharTokenizer) else CharTokenizer.from_texts(train, byte_fallback=True)
    bpe_config = dict(config.get('bpe', {}))
    if set(bpe_config) - {'vocab_size', 'min_frequency'}:
        raise ValueError('bpe accepts vocab_size and min_frequency only')
    custom = BPETrainer(vocab_size=int(bpe_config.get('vocab_size', 288 if config['tier'] == 'smoke' else 8192)),
                        min_frequency=int(bpe_config.get('min_frequency', 2))).train(train)
    short = _training(config).context_length
    long = int(config.get('character_long_context', short*4))
    if short < 2 or long <= short:
        raise ValueError('Part 7 needs a short context >= 2 and a strictly longer character context')
    definitions = [('char-short', character, short), ('char-long', character, long), ('custom-bpe', custom, short)]
    rows, histories, samples, cache_results, token_stats = [], {}, [], {}, {}
    for label, tokenizer, context in definitions:
        seed_all(config.get('seed', 42))
        model_config = _base_config(config, tokenizer, context)
        model = GPT(model_config)
        name = f'drm-gpt-{label}-{model.num_params()}p'
        row, history = _fit(record, name, model, tokenizer, train, validation, config, model_config.to_dict())
        row['tokenization'] = label; rows.append(row); histories[name] = history
        samples.append(_samples(record, model, name, tokenizer, config))
        token_stats[label] = _tokenization_stats(tokenizer, validation, [context])
        cache_results[name] = _cache_probe(model, tokenizer, validation[0], config)
    roundtrip_texts = ['Hello, café!', '你好，世界', 'مرحبا بالعالم', 'नमस्ते', '🧪\n tabs\tand  spaces', *validation]
    roundtrips = [{'text': text, 'passed': custom.decode(custom.encode(text)) == text} for text in roundtrip_texts]
    write_json(record.directory / 'tokenization.json', {'stats': token_stats, 'roundtrips': roundtrips,
               'custom_bpe_merges': custom.merges, 'fit_scope': 'training documents only'})
    write_json(record.directory / 'cache_probes.json', cache_results)
    figures = _learning_figures(record, rows, histories, metadata)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(len(token_stats)), [s['bytes_per_content_token'] for s in token_stats.values()], color=COLORS['teal'])
    ax.set_xticks(range(len(token_stats)), list(token_stats)); ax.set(ylabel='raw UTF-8 bytes / content token', title='Measured held-out token compression; no fixed characters/token assumption')
    figures.append(_figure(record, 'D03', fig, metadata))
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cache_results))
    for offset, (mode, color) in enumerate([('uncached_prefix', COLORS['history']), ('cached_incremental', COLORS['teal'])]):
        ax.bar(x+(offset-.5)*.35, [r['timings'][mode]['median_seconds'] for r in cache_results.values()], .35, label=mode, color=color)
    ax.set_xticks(x, [_display_name(n) for n in cache_results], fontsize=8)
    ax.set(ylabel='median elapsed seconds', title='Measured fixed-sequence decoder calls; different tokenizations remain'); ax.legend(fontsize=8)
    figures.append(_figure(record, 'D04', fig, metadata))
    return {'models': rows, 'training_history': histories, 'samples': samples, 'figures': figures,
            'tokenization': token_stats, 'bpe_roundtrips': roundtrips, 'cache_probes': cache_results,
            'comparison_protocol': {'custom_bpe_train_documents_only': True,
                                    'gpt2_merge_parity_claimed': False, 'reference_weight_fidelity_claimed': False,
                                    'parameter_matched': False, 'raw_byte_exposure_matched': False,
                                    'context_lengths': {'char-short': short, 'char-long': long, 'custom-bpe': short},
                                    'interpretation': 'same architecture width/depth and schedule steps, different vocabulary/context/count/exposure; descriptive controls'},
            'completed_experiments': ['character short/long and custom-BPE decoders trained from scratch',
                                      'mixed-script custom BPE round trips', 'own-model KV logit parity and measured fixed-sequence timing'],
            'production_ablations_remaining': ['parameter-matched character 256/1024 and custom-BPE 256 lesson runs',
                                               'raw-byte exposure and compute-matched controls with repeated seeds',
                                               'published GPT-2 token/logit/cache fidelity in its separate fidelity run',
                                               'FineWeb held-out evaluation and spelling/sampling diagnostics at publication scale',
                                               'final publication figures and source-to-manuscript review']}


def run_mid(part: int, config: dict, root: Path) -> dict:
    """Run selected actual experiments and archive evidence for Parts 5, 6, or 7."""
    if part not in {5, 6, 7}:
        raise ValueError('run_mid handles Parts 5 through 7')
    root = Path(root)
    config = dict(config, part=part, tier=config.get('tier', 'smoke'))
    if config['tier'] not in {'smoke', 'lesson', 'spark'}:
        raise ValueError('training experiments require smoke, lesson, or spark tier; fidelity is separate')
    training = _training(config)
    training.validate()
    seed_all(config.get('seed', 42)); apply_drm_theme()
    train, validation, tokenizer, metadata = load_corpus(config, root)
    if part in {5, 6} and not isinstance(tokenizer, CharTokenizer):
        raise ValueError('Parts 5 and 6 require a character tokenizer')
    record = RunRecord(root, part, config['tier'], config)
    write_json(record.directory / 'corpus.json', metadata)
    try:
        result = {5: _part5, 6: _part6, 7: _part7}[part](config, record, train, validation, tokenizer, metadata)
        scoreboard, excluded = _scoreboard(record, result['models'], metadata)
        result['figures'].append(scoreboard)
        result.update(corpus=metadata, experiment_version=1, publication_ready=False,
                      full_episode_evidence_complete=False, scoreboard_excluded=excluded,
                      figure_scope='D01–D04 are measured diagnostic figures, not automatic fulfillment of the publication manifest; SB uses matching raw held-out documents',
                      training_scope='complete configured horizons; smoke tier is never publication training evidence')
        return save_episode_result(record, result, f'Part {part}: measured attention/Transformer experiment')
    except Exception as exc:
        write_json(record.directory / 'status.json', {'status': 'failed', 'run_id': record.run_id,
                   'error_type': type(exc).__name__, 'error': str(exc)})
        raise
