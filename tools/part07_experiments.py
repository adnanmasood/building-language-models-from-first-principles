"""Part 7: matched parameter budgets, full training, evaluation, and cache timing."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from drm.models.gpt import GPT, GPTConfig
from drm.models.base import Sampler
from drm.tokenizers import CharTokenizer, BPETokenizer
from drm.data.token_documents import TokenDocumentStore, file_hash
from drm.train.checkpoint import load_checkpoint
from drm.train.target_budget import TargetBudgetConfig, train_target_budget, atomic_json, sync

VARIANTS = {'char_short': ('character', 256, 16), 'char_long': ('character', 1024, 4), 'bpe': ('bpe', 256, 16)}
PROMPTS = ['Once upon a time', 'The little girl', 'One day, a dog', 'There was a small',
           'Tom and Lily went', 'The sun was shining', 'She opened the door and',
           'He could not find', 'The cat sat on', 'They wanted to help',
           'In the garden,', 'It started to rain', 'The boy was afraid because',
           'Her friend said,', 'After a long day,', 'The bird flew',
           'Mom gave him a', 'They learned that', 'The red ball', 'Everyone was happy when']


def configuration(vocabulary, context, *, smoke=False):
    if smoke:
        return GPTConfig(vocab_size=vocabulary, context_length=min(context, 32), d_model=32,
                         n_layers=2, n_heads=4, d_ff=64)
    # Eight biased Pre-LN blocks, tied token/output embeddings, learned positions.
    base = 8_425_472 + 512 * vocabulary + 512 * context + 1024
    candidates = range(16, 8193, 16)
    width = min(candidates, key=lambda f: (abs(base + 8200 * f - 30_000_000), f))
    return GPTConfig(vocab_size=vocabulary, context_length=context, d_model=512,
                     n_layers=8, n_heads=8, d_ff=width, dropout=0.)


def source_lineage():
    paths = sorted((ROOT / 'src/drm').rglob('*.py')) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def tokenizer_for(root, name):
    loader = CharTokenizer if name == 'character' else BPETokenizer
    return loader.load(root / 'tokenizers' / f'{name}.json')


def latest_checkpoint(folder):
    files = list((folder / 'checkpoints').glob('*-step*.pt'))
    return max(files, key=lambda p: int(p.stem.rsplit('step', 1)[1])) if files else None


def documents(path):
    with Path(path).open() as stream:
        return [json.loads(line)['text'] for line in stream]


def validate_full_data(args):
    if args.smoke:
        return
    corpus = json.loads((args.data / 'tinystories/manifest.json').read_text())
    fineweb = json.loads((args.data / 'fineweb/selection.json').read_text())
    if corpus['revision'] != 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64' or corpus['documents'] <= 2000:
        raise ValueError('the full pinned training corpus is required')
    if file_hash(args.data / 'tinystories/train.jsonl') != corpus['file_sha256']:
        raise ValueError('full training text differs from frozen manifest')
    if file_hash(args.teaching_root / 'heldout/documents.jsonl') != 'd12c50ee49d60f30751e3093b29663c580eee0663abc3d62a5ba991b360ae2c5':
        raise ValueError('frozen TinyStories heldout changed')
    if fineweb['actual_tokens_including_eot'] < 1_000_000 or fineweb['use'] != 'heldout only':
        raise ValueError('FineWeb heldout must be frozen before training')
    if file_hash(args.data / 'fineweb/heldout/documents.jsonl') != fineweb['documents_file_sha256']:
        raise ValueError('FineWeb heldout changed')
    if tokenizer_for(args.data, 'character').vocab_size != 337:
        raise ValueError('frozen character vocabulary changed')
    for token_name in ['character', 'bpe']:
        store_manifest = json.loads((args.data / 'encoded' / token_name / 'manifest.json').read_text())
        if store_manifest['source']['file_sha256'] != corpus['file_sha256'] or store_manifest['ordered_documents_sha256'] != corpus['ordered_documents_sha256']:
            raise ValueError('encoded documents differ from full pinned corpus')
        if file_hash(args.data / 'tokenizers' / f'{token_name}.json') != store_manifest['files']['tokenizer.json']:
            raise ValueError('tokenizer differs from immutable document encoding')


def evaluation_windows(tokenizer, texts, context):
    stride = context // 2
    windows = []
    for text in texts:
        sequence = [tokenizer.eot_id] + tokenizer.encode(text) + [tokenizer.eot_id]
        n, scored = len(sequence) - 1, 0
        while scored < n:
            end = min(n, context if scored == 0 else scored + stride)
            begin = max(0, end - context)
            windows.append((sequence[begin:end], sequence[begin+1:end+1], scored - begin))
            scored = end
    return windows


@torch.no_grad()
def evaluate(model, tokenizer, texts, device):
    model.eval().float()
    windows = evaluation_windows(tokenizer, texts, model.context_length)
    nll = 0.
    targets = 0
    batch = max(1, 4096 // model.context_length)
    for start in range(0, len(windows), batch):
        chunk = windows[start:start+batch]
        length = max(len(w[0]) for w in chunk)
        x = torch.full((len(chunk), length), tokenizer.eot_id, device=device, dtype=torch.long)
        y = torch.full_like(x, -100)
        for row, (inputs, labels, first) in enumerate(chunk):
            x[row, :len(inputs)] = torch.tensor(inputs, device=device)
            y[row, first:len(labels)] = torch.tensor(labels[first:], device=device)
        logits = model(x).double()
        nll += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum').item()
        targets += (y != -100).sum().item()
    byte_count = sum(len(t.encode('utf-8')) for t in texts)
    expected = sum(len(tokenizer.encode(t)) + 1 for t in texts)
    if targets != expected or not math.isfinite(nll):
        raise ValueError('evaluation target coverage or finiteness failed')
    return {'bpb': nll / math.log(2) / byte_count, 'nll_nats': nll,
            'raw_bytes': byte_count, 'targets': targets, 'documents': len(texts),
            'context': model.context_length, 'stride': model.context_length // 2,
            'forward_dtype': 'float32', 'loss_dtype': 'float64',
            'framing': 'leading EOT context only; closing EOT scored; source bytes only'}


@torch.no_grad()
def sample_panel(model, tokenizer, device):
    model.eval().float()
    vocab = getattr(tokenizer, 'id_to_bytes', None) or tokenizer.vocab
    panel = []
    for prompt in PROMPTS:
        ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
        entry = {'prompt': prompt, 'prompt_ids': ids}
        for label, temperature in [('greedy', 0.), ('sampled', .8)]:
            generated = model.generate_cached(ids, 100, Sampler(temperature=temperature, top_p=.95, seed=42))[len(ids):]
            raw = b''.join(vocab[i] for i in generated if i != tokenizer.eot_id)
            try:
                text, invalid = raw.decode('utf-8'), False
            except UnicodeDecodeError:
                text, invalid = raw.decode('utf-8', errors='replace'), True
            entry[label] = {'token_ids': generated, 'utf8_bytes_hex': raw.hex(), 'text': text,
                            'invalid_utf8': invalid, 'eot_positions': [i for i, v in enumerate(generated) if v == tokenizer.eot_id]}
        panel.append(entry)
    return panel


def run_training(args):
    lineage = source_lineage()
    reports = []
    for variant, (token_name, context, microbatch) in VARIANTS.items():
        store = TokenDocumentStore(args.data / 'encoded' / token_name)
        cfg = configuration(store.manifest['vocab_size'], context, smoke=args.smoke)
        for seed in ([42] if args.mode == 'pilot' or args.smoke else [42, 43, 44]):
            torch.manual_seed(seed)
            model = GPT(cfg)
            budget = TargetBudgetConfig(seed=seed, device=args.device,
                        precision='fp32' if args.smoke else 'bf16',
                        targets=101 if args.smoke else 600_000_000,
                        targets_per_update=32 if args.smoke else 32768,
                        warmup_steps=1 if args.smoke else 500,
                        microbatch_size=2 if args.smoke else microbatch,
                        checkpoint_every=2 if args.smoke else 100,
                        milestone_targets=64 if args.smoke else 100_000_000)
            folder = args.output / f'{variant}-seed{seed}'
            experiment = {'protocol': 'part07-full-target-budget-v1', 'variant': variant,
                          'smoke': args.smoke, 'data_manifest_sha256': store.fingerprint,
                          'source_sha256': lineage}
            last = latest_checkpoint(folder)
            report = train_target_budget(model, store, budget, folder, experiment=experiment,
                        resume=last, stop_after=4 if args.mode == 'pilot' else args.stop_after)
            report.update(variant=variant, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                          d_ff=cfg.d_ff, model=cfg.to_dict())
            if args.mode == 'pilot':
                rows = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
                measured = rows[1:]
                rate = sum(r['valid_targets'] for r in measured) / sum(r['update_seconds'] for r in measured)
                report.update(pilot_valid_targets_per_second=rate,
                              estimated_seconds_for_600m=600_000_000 / rate,
                              excluded_warmup_updates=1, measured_updates=len(measured))
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError('pilot produced nonfinite parameters')
            reports.append(report)
            atomic_json(args.output / 'campaign.json', {'status': 'running', 'mode': args.mode, 'cases': reports})
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    complete = all(r['status'] == 'complete' for r in reports) if args.mode == 'train' else True
    atomic_json(args.output / 'campaign.json', {'status': 'complete' if complete else 'paused',
                'mode': args.mode, 'smoke': args.smoke, 'source_sha256': lineage, 'cases': reports})


def run_resume_check(args):
    """Compare full-shape uninterrupted versus resumed BF16 optimizer trajectories."""
    output = {'status': 'running', 'cases': [], 'source_sha256': source_lineage()}
    for variant, (token_name, context, microbatch) in VARIANTS.items():
        store = TokenDocumentStore(args.data / 'encoded' / token_name)
        cfg = configuration(store.manifest['vocab_size'], context, smoke=args.smoke)
        count = 32 if args.smoke else 32768
        budget = TargetBudgetConfig(device=args.device, precision='fp32' if args.smoke else 'bf16',
                    targets=2*count+17, targets_per_update=count, microbatch_size=2 if args.smoke else microbatch,
                    warmup_steps=1, checkpoint_every=1, milestone_targets=count*2)
        experiment = {'resume_check': variant, 'source_sha256': source_lineage()}
        def model():
            torch.manual_seed(42)
            return GPT(cfg)
        full = model()
        complete = train_target_budget(full, store, budget, args.output / variant / 'uninterrupted', experiment=experiment)
        del full
        first = model()
        part = train_target_budget(first, store, budget, args.output / variant / 'resumed', experiment=experiment, stop_after=1)
        del first
        resumed = model()
        second = train_target_budget(resumed, store, budget, args.output / variant / 'resumed', experiment=experiment, resume=part['checkpoint'])
        del resumed
        left, right = load_checkpoint(complete['checkpoint']), load_checkpoint(second['checkpoint'])
        equal_weights = all(torch.equal(v, right['model'][k]) for k, v in left['model'].items())
        equal_optimizer = all(torch.equal(value, right['optimizer']['state'][key][name])
                              for key, values in left['optimizer']['state'].items() for name, value in values.items())
        equal_sampler = left['data_state'] == right['data_state']
        equal_bytes = left['content_target_bytes'] == right['content_target_bytes']
        passed = equal_weights and equal_optimizer and equal_sampler and equal_bytes
        row = {'variant': variant, 'passed': passed, 'identical_weights': equal_weights,
               'identical_optimizer': equal_optimizer, 'identical_sampler': equal_sampler,
               'identical_byte_count': equal_bytes, 'targets': left['targets_seen'],
               'last_update_targets': 17, 'precision': budget.precision}
        output['cases'].append(row)
        atomic_json(args.output / 'resume-check.json', output)
        if not passed:
            raise ValueError('resumed training differs from uninterrupted training')
        print(f'RESUME CHECK {variant}: identical weights, optimizer, sampler and bytes', flush=True)
        del left, right
    output['status'] = 'complete'
    atomic_json(args.output / 'resume-check.json', output)


def run_evaluation(args):
    tiny = documents(args.teaching_root / 'heldout/documents.jsonl')
    fineweb = documents(args.data / 'fineweb/heldout/documents.jsonl')
    if args.smoke:
        tiny, fineweb = tiny[:2], fineweb[:2]
    result = {'protocol': 'part07-evaluation-v1', 'source_sha256': source_lineage(),
              'status': 'running', 'cases': []}
    for variant, (token_name, context, _) in VARIANTS.items():
        tokenizer = tokenizer_for(args.data, token_name)
        for seed in ([42] if args.smoke else [42, 43, 44]):
            folder = args.training / f'{variant}-seed{seed}'
            checkpoint = latest_checkpoint(folder)
            if checkpoint is None:
                raise ValueError('missing final training checkpoint')
            state = load_checkpoint(checkpoint)
            if state['targets_seen'] != state['config']['targets']:
                raise ValueError('training is incomplete; refusing final evaluation')
            model = GPT(GPTConfig(**state['model_config'])).to(args.device)
            model.load_state_dict(state['model'])
            row = {'variant': variant, 'seed': seed, 'checkpoint_sha256': file_hash(checkpoint),
                   'parameters': sum(p.numel() for p in model.parameters()), 'model': state['model_config'],
                   'training_targets': state['targets_seen'], 'training_content_bytes': state['content_target_bytes'],
                   'tiny_stories': evaluate(model, tokenizer, tiny, args.device),
                   'fineweb_edu': evaluate(model, tokenizer, fineweb, args.device),
                   'samples': sample_panel(model, tokenizer, args.device) if not args.smoke else []}
            milestone_rows = []
            for milestone in sorted((folder / 'checkpoints').glob('milestone-*.pt')):
                saved = load_checkpoint(milestone)
                model.load_state_dict(saved['model'])
                score = evaluate(model, tokenizer, tiny, args.device)
                milestone_rows.append({'targets': saved['targets_seen'], 'content_bytes': saved['content_target_bytes'],
                                       'checkpoint_sha256': file_hash(milestone), 'tiny_stories': score})
            row['milestones'] = milestone_rows
            result['cases'].append(row)
            atomic_json(args.output / 'evaluation.json', result)
            print(f'EVALUATION {variant} seed={seed} TinyStories_BPB={row["tiny_stories"]["bpb"]:.9f} '
                  f'FineWeb_BPB={row["fineweb_edu"]["bpb"]:.9f}', flush=True)
            del state, model
    result['status'] = 'complete'
    atomic_json(args.output / 'evaluation.json', result)


@torch.no_grad()
def timed_decode(model, ids, prefix, cached, device):
    model.eval()
    cache = model.new_cache() if cached else None
    sync(device)
    start = time.perf_counter()
    model(ids[:, :prefix], cache)
    sync(device)
    prefill = time.perf_counter() - start
    start = time.perf_counter()
    outputs = []
    for i in range(64):
        segment = ids[:, prefix+i:prefix+i+1] if cached else ids[:, :prefix+i+1]
        outputs.append(model(segment, cache)[:, -1].detach())
    sync(device)
    elapsed = time.perf_counter() - start
    return {'prefill_seconds': prefill, 'decode_64_seconds': elapsed,
            'decode_tokens_per_second': 64 / elapsed}, torch.stack(outputs)


def run_runtime(args):
    text = '\n'.join(documents(args.teaching_root / 'heldout/documents.jsonl')[:20])
    output = {'protocol': 'part07-cache-runtime-v1', 'status': 'running',
              'source_sha256': source_lineage(), 'warmup': 3, 'measured_repeats': 5,
              'decode_tokens': 64, 'batch_size': 1, 'dtype': 'float32',
              'cpu_threads': 2, 'cpu_interop_threads': 1, 'cases': []}
    for variant, (token_name, context, _) in VARIANTS.items():
        tokenizer = tokenizer_for(args.data, token_name)
        state = load_checkpoint(latest_checkpoint(args.training / f'{variant}-seed42'))
        cfg = GPTConfig(**state['model_config'])
        values = [tokenizer.eot_id] + tokenizer.encode(text)
        for device in ['cpu', 'cuda']:
            model = GPT(cfg).to(device).eval().float()
            model.load_state_dict(state['model'])
            for prefix in ([32, 128, 192, 256, 512, 960] if variant == 'char_long' else [32, 128, 192]):
                ids = torch.tensor([values[:prefix+64]], device=device)
                if ids.shape[1] != prefix + 64:
                    raise ValueError('fixed observed stream is too short')
                traces = {}
                rows = []
                for cached in [False, True]:
                    for _ in range(3):
                        _, trace = timed_decode(model, ids, prefix, cached, device)
                    trials = []
                    for repeat in range(5):
                        trial, trace = timed_decode(model, ids, prefix, cached, device)
                        trials.append(dict(trial, repeat=repeat))
                    traces[cached] = trace
                    rows.append({'variant': variant, 'device': device, 'prefix_tokens': prefix,
                                 'cached': cached, 'input_sha256': hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                                 'trials': trials, 'median_decode_tokens_per_second': statistics.median(t['decode_tokens_per_second'] for t in trials)})
                delta = (traces[False] - traces[True]).abs()
                scale = traces[False].abs()
                close = torch.all(delta <= 1e-3 + 1e-4 * scale).item()
                if not close:
                    raise ValueError('FP32 cached/uncached logit parity exceeded declared tolerance')
                for row in rows:
                    row.update(cached_full_max_abs=delta.max().item(), parity_atol=1e-3, parity_rtol=1e-4,
                               parity_passed=close, checkpoint_sha256=file_hash(latest_checkpoint(args.training / f'{variant}-seed42')))
                output['cases'].extend(rows)
                atomic_json(args.output / 'runtime.json', output)
                print(f'RUNTIME {variant} {device} prefix={prefix} max_abs={delta.max().item():.7g}', flush=True)
            del model
    output['status'] = 'complete'
    atomic_json(args.output / 'runtime.json', output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pilot', 'train', 'evaluate', 'runtime', 'resume-check'])
    parser.add_argument('--data', type=Path, default=ROOT / 'data/part07-full')
    parser.add_argument('--teaching-root', type=Path, default=ROOT / 'data/tinystories')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if args.mode in ['evaluate', 'runtime'] and args.training is None:
        parser.error('--training required for evaluation/runtime')
    validate_full_data(args)
    {'pilot': run_training, 'train': run_training, 'evaluate': run_evaluation,
     'runtime': run_runtime, 'resume-check': run_resume_check}[args.mode](args)


if __name__ == '__main__':
    main()
