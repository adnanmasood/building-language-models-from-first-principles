"""Explicit command-line entry points for the series experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import yaml
from .provenance import environment, json_safe, write_json


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluation_limit(value):
    number = float(value)
    if not 0 < number < float('inf') or (number > 1 and not number.is_integer()):
        raise argparse.ArgumentTypeError('limit must be a positive document count or fraction between zero and one')
    return int(number) if number.is_integer() else number


def _export_checkpoint(args):
    import torch
    from .models.gpt import GPT, GPTConfig
    from .tokenizers import CharTokenizer, BPETokenizer
    from .train.checkpoint import load_checkpoint
    from .infer.release import save_release
    if not args.trust_local_checkpoint:
        raise ValueError('--trust-local-checkpoint is required: training checkpoints contain Python pickle; use only your trusted locally generated artifacts')
    state = load_checkpoint(args.checkpoint)
    supported = {'drm.models.gpt.GPT', 'drm.models.modern.ModernGPT',
                 'drm.models.attention_only.AttentionOnlyLM'}
    if state.get('model_class') not in supported or not isinstance(state.get('model_config'), dict):
        raise ValueError('export supports only trusted GPT-config checkpoints with a declared supported model_class')
    tokenizer_type = json.loads(args.tokenizer.read_text()).get('type')
    classes = {'character': CharTokenizer, 'byte-bpe': BPETokenizer}
    if tokenizer_type not in classes:
        raise ValueError('unsupported tokenizer type')
    tokenizer = classes[tokenizer_type].load(args.tokenizer)
    tokenizer_sha = _sha256_file(args.tokenizer)
    expected_tokenizer_sha = state.get('tokenizer_sha256')
    sidecar_path = args.checkpoint.parent / 'provenance.json'
    if sidecar_path.is_file():
        sidecar = json.loads(sidecar_path.read_text())
        sidecar_sha = sidecar.get('tokenizer_sha256')
        if expected_tokenizer_sha and sidecar_sha and sidecar_sha != expected_tokenizer_sha:
            raise ValueError('checkpoint and provenance tokenizer fingerprints disagree')
        expected_tokenizer_sha = expected_tokenizer_sha or sidecar_sha
    if expected_tokenizer_sha and expected_tokenizer_sha != tokenizer_sha:
        raise ValueError('provided tokenizer differs from checkpoint provenance')
    config = GPTConfig(**state['model_config'])
    model = GPT(config)
    tensors = state['model']
    if not isinstance(tensors, dict) or not all(isinstance(t, torch.Tensor) for t in tensors.values()):
        raise ValueError('checkpoint model state must contain tensors only')
    dtypes = {t.dtype for t in tensors.values() if t.is_floating_point()}
    if len(dtypes) != 1:
        raise ValueError('release requires a single declared floating-point storage dtype')
    model.to(dtype=dtypes.pop())
    model.load_state_dict(tensors, strict=True)
    manifest = save_release(model.eval(), tokenizer, args.output, model_name=args.name,
        metadata={'source_checkpoint_sha256': _sha256_file(args.checkpoint),
                  'source_tokenizer_sha256': tokenizer_sha,
                  'source_model_class': state['model_class'],
                  'verified_tokenizer_identity': bool(expected_tokenizer_sha),
                  'tokenizer_identity_basis': 'checkpoint/provenance SHA256' if expected_tokenizer_sha else 'user-supplied trusted local tokenizer; identity not independently verified',
                  'training_step': state['step'], 'tokens_seen': state.get('tokens_seen'),
                  'trusted_local_pickle_acknowledged': True})
    return {'release': str(args.output.resolve()), 'manifest': manifest}


def _sample_release(args):
    import torch
    from .infer import decode_generated
    from .infer.release import load_release
    from .models.base import Sampler
    if args.max_new_tokens < 0 or args.temperature < 0 or not 0 < args.top_p <= 1 or (args.top_k is not None and args.top_k < 1):
        raise ValueError('invalid sampling budget, temperature, top-k, or top-p')
    model, tokenizer, manifest = load_release(args.release, device=args.device)
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text()
    prompt_ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
    sampler = Sampler(args.temperature, args.top_k, args.top_p, args.seed)
    if args.kv_cache and len(prompt_ids) + max(0, args.max_new_tokens - 1) > model.context_length:
        raise ValueError('cached generation exceeds fixed context; shorten the prompt or generation budget')
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    cache = model.new_cache() if args.kv_cache else None
    completion_ids, stopped_at_eot = [], False
    with torch.inference_mode():
        for step in range(args.max_new_tokens):
            if args.kv_cache:
                logits = model(tokens if step == 0 else tokens[:, -1:], cache)
            else:
                logits = model(tokens[:, -model.context_length:])
            next_token = sampler.sample(logits[:, -1], generator)
            token_id = int(next_token.item())
            if token_id == tokenizer.eot_id:
                stopped_at_eot = True
                break
            completion_ids.append(token_id)
            tokens = torch.cat((tokens, next_token), dim=1)
    replaced = False
    try:
        completion = tokenizer.decode(completion_ids)
    except UnicodeDecodeError as error:
        if not args.replace_invalid_utf8:
            raise ValueError('generated bytes are not valid UTF-8; use --replace-invalid-utf8 to display replacement characters explicitly') from error
        completion = decode_generated(tokenizer, completion_ids)
        replaced = True
    return {'model_name': manifest['model_name'], 'release_manifest_sha256': _sha256_file(args.release / 'manifest.json'),
            'prompt': prompt, 'completion': completion, 'completion_ids': completion_ids,
            'prompt_tokens': len(prompt_ids), 'max_new_tokens': args.max_new_tokens,
            'completion_tokens': len(completion_ids), 'stopped_at_eot': stopped_at_eot,
            'generated_tokens_including_eot': len(completion_ids) + int(stopped_at_eot),
            'invalid_utf8_replaced': replaced, 'replacement_requested': args.replace_invalid_utf8,
            'sampling': vars(sampler), 'device': args.device,
            'context_policy': 'fixed window with KV cache' if args.kv_cache else 'left-crop when context is full',
            'completion_policy': 'stop generation at first EOT; display preceding completion tokens'}


def _evaluate_release(args):
    from .infer.release import load_release
    model, tokenizer, manifest = load_release(args.release, device=args.device)
    release_sha = _sha256_file(args.release / 'manifest.json')
    if args.metric == 'harness':
        if args.input is not None or args.stride is not None:
            raise ValueError('--input and --stride apply only to BPB evaluation')
        from .eval.harness import evaluate, CORE_TASKS
        result = evaluate(model, tokenizer, tasks=args.tasks or CORE_TASKS,
            num_fewshot=args.num_fewshot, limit=args.limit, seed=args.seed,
            max_length=args.context_length, expected_harness_version=args.harness_version,
            bootstrap_iters=args.bootstrap_iters)
        result['drm_release'] = {'model_name': manifest['model_name'], 'manifest_sha256': release_sha}
        return result
    if args.input is None:
        raise ValueError('--input local JSONL is required for BPB evaluation')
    if args.tasks is not None or args.num_fewshot != 0:
        raise ValueError('--tasks and --num-fewshot apply only to harness evaluation')
    if isinstance(args.limit, float):
        raise ValueError('BPB --limit must be an integer document count')
    context_length = model.context_length if args.context_length is None else args.context_length
    if not 1 <= context_length <= model.context_length:
        raise ValueError('evaluation context must be positive and within model context')
    from .eval.bpb import evaluate_bpb
    samples_sha = hashlib.sha256()
    def documents():
        count = 0
        with args.input.open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict) or not isinstance(item.get('text'), str):
                    raise ValueError(f'JSONL line {number} must contain a string text field')
                raw = item['text'].encode('utf-8')
                samples_sha.update(len(raw).to_bytes(8, 'big')); samples_sha.update(raw)
                yield item['text']
                count += 1
                if args.limit is not None and count >= args.limit:
                    break
    result = evaluate_bpb(model, tokenizer, documents(), context_length=context_length, stride=args.stride)
    result.update(metric='bpb', model_name=manifest['model_name'], release_manifest_sha256=release_sha,
                  input_sha256=_sha256_file(args.input), evaluated_documents_sha256=samples_sha.hexdigest(),
                  limit=args.limit, scope='full_supplied_file' if args.limit is None else 'subset_check',
                  protocol='raw UTF-8 denominator; content and terminal EOT targets exactly once; reset at each document')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog='drm')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest='command', required=True)
    probe = commands.add_parser('probe', help='Report the actual local runtime')
    probe.add_argument('--output', type=Path)
    run = commands.add_parser('run', help='Run an episode configuration')
    run.add_argument('--config', type=Path, required=True)
    run.add_argument('--device')
    run.add_argument('--threads', type=int, default=2)
    run.add_argument('--full-json', action='store_true', help='Print the complete metrics document instead of a terminal summary')
    data = commands.add_parser('prepare-data')
    data.add_argument('dataset', choices=['tinystories', 'fineweb', 'names'])
    data.add_argument('--output', type=Path, required=True)
    data.add_argument('--train-documents', type=int, default=2000, help='0 means all; TinyStories only')
    data.add_argument('--heldout-bytes', type=int, default=1_000_000)
    data.add_argument('--token-budget', type=int, default=10_000_000)
    data.add_argument('--revision')
    tok = commands.add_parser('tokenizer')
    tok.add_argument('--kind', choices=['gpt2', 'char', 'bpe'], required=True)
    tok.add_argument('--input', type=Path)
    tok.add_argument('--output', type=Path, required=True)
    tok.add_argument('--vocab-size', type=int, default=8192)
    commands.add_parser('ladder', help='Print exact model sizes and 20N token budgets')
    commands.add_parser('scoreboard', help='Rebuild scoreboard from actual completed runs')
    export = commands.add_parser('export', help='Package a trusted local GPT checkpoint and tokenizer')
    export.add_argument('--checkpoint', type=Path, required=True)
    export.add_argument('--tokenizer', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--name', required=True)
    export.add_argument('--trust-local-checkpoint', action='store_true', help='Acknowledge Python pickle loading of your locally generated training checkpoint')
    sample = commands.add_parser('sample', help='Generate from a checksummed native model package')
    sample.add_argument('--release', type=Path, required=True)
    prompt = sample.add_mutually_exclusive_group(required=True)
    prompt.add_argument('--prompt')
    prompt.add_argument('--prompt-file', type=Path)
    sample.add_argument('--max-new-tokens', type=int, default=128)
    sample.add_argument('--temperature', type=float, default=0.8)
    sample.add_argument('--top-k', type=int)
    sample.add_argument('--top-p', type=float, default=1.0)
    sample.add_argument('--seed', type=int, default=42)
    sample.add_argument('--kv-cache', action='store_true')
    sample.add_argument('--replace-invalid-utf8', action='store_true')
    evaluation = commands.add_parser('evaluate', help='Compute BPB or execute pinned lm-eval tasks')
    evaluation.add_argument('--release', type=Path, required=True)
    evaluation.add_argument('--metric', choices=['bpb', 'harness'], default='bpb')
    evaluation.add_argument('--input', type=Path, help='Local JSONL with a text string per document; BPB only')
    evaluation.add_argument('--context-length', type=int)
    evaluation.add_argument('--stride', type=int, help='BPB scoring stride')
    evaluation.add_argument('--tasks', nargs='+', help='Harness task names; defaults to the five core tasks')
    evaluation.add_argument('--num-fewshot', type=int, default=0)
    evaluation.add_argument('--limit', type=_evaluation_limit, help='Subset limit; integer documents, or harness-only fraction')
    evaluation.add_argument('--seed', type=int, default=42)
    evaluation.add_argument('--harness-version', default='0.4.13')
    evaluation.add_argument('--bootstrap-iters', type=int, default=1000)
    for command in (sample, evaluation):
        command.add_argument('--device', default='cpu')
        command.add_argument('--threads', type=int, default=2)
        command.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == 'probe':
        result = environment(root)
        if args.output: write_json(args.output, result)
    elif args.command == 'prepare-data':
        from .data.prepare import prepare_tinystories, prepare_fineweb, prepare_names
        if args.dataset == 'names':
            result = prepare_names(args.output, args.revision)
        elif args.dataset == 'tinystories':
            result = prepare_tinystories(args.output, args.train_documents, args.heldout_bytes, args.revision)
        else:
            from .tokenizers import BPETokenizer
            tokenizer = BPETokenizer.from_gpt2()
            result = prepare_fineweb(args.output, tokenizer, args.token_budget, revision=args.revision)
        # Document hashes stay in the file; do not flood the terminal.
        result = {k: v for k, v in result.items() if k != 'train_document_hashes'}
        if 'heldout' in result:
            result['heldout'] = {k: v for k, v in result['heldout'].items() if k != 'documents'}
    elif args.command == 'tokenizer':
        from .tokenizers import CharTokenizer, BPETokenizer
        from .tokenizers.bpe import BPETrainer
        from .experiment import read_documents
        if args.kind == 'gpt2':
            tokenizer = BPETokenizer.from_gpt2()
        else:
            if not args.input: parser.error('--input JSONL is required for a fitted tokenizer')
            documents = read_documents(args.input)
            tokenizer = (CharTokenizer.from_texts(documents, byte_fallback=True) if args.kind == 'char'
                         else BPETrainer(vocab_size=args.vocab_size).train(documents))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(args.output)
        result = {'tokenizer': str(args.output), 'vocab_size': tokenizer.vocab_size, 'eot_id': tokenizer.eot_id}
    elif args.command == 'ladder':
        from .models.gpt3_configs import ladder_manifest
        result = ladder_manifest()
    elif args.command == 'scoreboard':
        from .scoreboard import rebuild
        result = rebuild(root)
    elif args.command in {'export', 'sample', 'evaluate'}:
        import torch
        try:
            if args.command != 'export':
                if args.threads < 1:
                    raise ValueError('--threads must be positive')
                torch.set_num_threads(args.threads)
            result = {'export': _export_checkpoint, 'sample': _sample_release,
                      'evaluate': _evaluate_release}[args.command](args)
            if args.command != 'export' and args.output:
                write_json(args.output, result)
        except (ValueError, TypeError, RuntimeError, OSError) as error:
            parser.error(str(error))
    else:
        import torch
        torch.set_num_threads(args.threads)
        config = yaml.safe_load(args.config.read_text())
        if not isinstance(config, dict) or 'part' not in config:
            parser.error('configuration must be a mapping with an explicit part')
        if args.device:
            config.setdefault('training', {})['device'] = args.device
            config['device'] = args.device
        part = int(config['part'])
        if part == 0:
            from .pilot import run_pilot
            result = run_pilot(config, root)
        elif 1 <= part <= 4:
            from .episodes.early import run_early
            result = run_early(part, config, root)
        elif 5 <= part <= 7:
            from .episodes.attention_transformers import run_mid
            result = run_mid(part, config, root)
        elif 8 <= part <= 10:
            from .episodes.pretraining import run_pretraining
            result = run_pretraining(part, config, root)
        else:
            parser.error('part must be 0 through 10')
        from .scoreboard import rebuild
        rebuild(root)
    printable = result
    if args.command == 'run' and not args.full_json and isinstance(result, dict) and 'models' in result:
        printable = {key: result[key] for key in ('run_id', 'part', 'tier', 'publication_ready') if key in result}
        printable['models'] = [{key: row.get(key) for key in ('model', 'params_total', 'tokens_seen', 'bpb', 'checkpoint')}
                               for row in result['models']]
        printable['metrics_path'] = str(root / 'results' / 'runs' / result['run_id'] / 'metrics.json')
        printable['terminal_summary'] = True
        printable['complete_metrics_preserved'] = True
    print(json.dumps(json_safe(printable), indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
