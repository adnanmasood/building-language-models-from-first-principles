"""Independent matched WSD-versus-cosine experiment; no architecture stacking.

Run explicitly: python -m drm.episodes.schedules --config configs/part10/wsd-smoke.yaml
The Spark configuration is a substantial campaign and is never launched implicitly.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import torch
import yaml
from .early import _figure
from .pretraining import _inputs, _resolve_model, _training_plan
from ..eval.bpb import evaluate_bpb
from ..experiment import seed_all
from ..models.gpt import GPT
from ..models.gpt3_configs import parameter_counts
from ..provenance import RunRecord, json_safe, write_json
from ..train.checkpoint import load_checkpoint
from ..train.loop import train_model, train_shards
from ..viz.theme import apply_drm_theme


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        digest.update(len(header).to_bytes(8, 'big')); digest.update(header)
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _fingerprint_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _phase_configs(common, options):
    if common.schedule != 'cosine' or common.wsd_decay_steps is not None or common.wsd_decay_fraction is not None:
        raise ValueError('declare the common training recipe with cosine; put WSD decay controls in the separate wsd mapping')
    options = dict(options)
    if set(options) - {'decay_steps', 'decay_fraction'}:
        raise ValueError('wsd accepts decay_steps or decay_fraction only; architecture and optimizer remain matched')
    if not options:
        raise ValueError('explicit wsd.decay_steps or wsd.decay_fraction required')
    wsd = replace(common, schedule='wsd', wsd_decay_steps=options.get('decay_steps'),
                  wsd_decay_fraction=options.get('decay_fraction'))
    common.validate(); wsd.validate()
    return [('cosine', common), ('wsd', wsd)]


def _plot(record, rows, histories, metadata):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for row in rows:
        history = histories[row['schedule']]
        axes[0].plot([x['tokens_seen'] for x in history], [x['loss'] for x in history], label=row['schedule'])
        axes[1].plot([x['step'] for x in history], [x['lr'] for x in history], label=row['schedule'])
    axes[0].set(xlabel='actual training targets seen', ylabel='training loss (nats/token)')
    axes[1].set(xlabel='optimizer update (one based)', ylabel='learning rate')
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(); axes[1].legend()
    axes[2].bar([row['schedule'] for row in rows], [row['bpb'] for row in rows])
    complete = all(row['completed'] for row in rows)
    axes[2].set_ylabel(('final' if complete else 'partial') + ' held-out bits per UTF-8 byte')
    fig.suptitle('Matched schedule comparison' + ('' if complete else ' — INTERRUPTED') +
                 '; identical architecture and initial weights', y=.92, fontsize=12)
    fig.subplots_adjust(wspace=.45)
    return _figure(record, '05-schedules', fig, metadata)


def run_schedule_ablation(config: dict, root: Path):
    root = Path(root)
    config = dict(config, part=10, tier=config.get('tier', 'smoke'), experiment='schedule_ablation')
    if config['tier'] not in {'smoke', 'lesson', 'spark'}:
        raise ValueError('schedule experiment tier must be smoke, lesson, or spark')
    if config.get('resume') or config.get('staircase_resumes'):
        raise ValueError('use resume_run for both matched schedule checkpoints')
    apply_drm_theme()
    record = RunRecord(root, 10, config['tier'], config)
    try:
        inputs = _inputs(config, root, record)
        name, model_config = _resolve_model(config.get('model'), inputs['tokenizer'], config)
        common, requested_tokens = _training_plan(model_config, config, inputs,
                                                 target_tokens=config.get('target_tokens'))
        schedules = _phase_configs(common, config.get('wsd', {}))
        previous, resume_checkpoints = None, {}
        if config.get('resume_run'):
            directory = root / config['resume_run']
            previous = json.loads((directory / 'metrics.json').read_text())
            if previous.get('experiment') != 'schedule_ablation' or previous.get('model_config') != model_config.to_dict():
                raise ValueError('resume run is not the same schedule experiment architecture')
            if previous.get('tier') != config['tier']:
                raise ValueError('resume cannot change the experiment tier')
            resume_checkpoints = {row['schedule']: root / row['checkpoint'] for row in previous['models']}
            if set(resume_checkpoints) != {'cosine', 'wsd'}:
                raise ValueError('resume_run must include both schedule checkpoints')
        campaign_id = previous['campaign_id'] if previous else record.run_id
        seed_all(config.get('seed', 42))
        initial_model = GPT(model_config)
        initial_state = {key: value.detach().cpu() for key, value in initial_model.state_dict().items()}
        initial_sha = state_fingerprint(initial_state)
        del initial_model
        protocol = {'experiment': 'independent_schedule_ablation_v1', 'campaign_id': campaign_id,
            'initial_weights_sha256': initial_sha, 'model_config_sha256': _fingerprint_json(model_config.to_dict()),
            'tokenizer_sha256': inputs['metadata']['tokenizer_sha256'],
            'training_fingerprint': inputs['metadata']['training_fingerprint'],
            'validation_documents_sha256': inputs['metadata']['validation_documents_sha256'],
            'implementation_sha256': inputs['metadata']['implementation_sha256']}
        if previous and previous['protocol'] != protocol:
            raise ValueError('resume changes schedule campaign initialization, implementation, tokenizer, or corpus identity')
        counts = parameter_counts(model_config)
        rows, histories, final_data = [], {}, {}
        for schedule_name, training_config in schedules:
            folder = record.directory / 'models' / schedule_name
            folder.mkdir(parents=True, exist_ok=False)
            model = GPT(model_config)
            model.load_state_dict(initial_state, strict=True)
            observed_initial_sha = state_fingerprint(model.state_dict())
            if observed_initial_sha != initial_sha:
                raise RuntimeError('schedule variants did not start with identical weights')
            experiment = dict(protocol, variant=schedule_name)
            checkpoint = resume_checkpoints.get(schedule_name)
            if checkpoint:
                saved = load_checkpoint(checkpoint)
                if saved.get('model_config') != model_config.to_dict() or saved.get('experiment') != experiment:
                    raise ValueError('resume checkpoint architecture or matched-experiment lineage differs')
                del saved
            inputs['tokenizer'].save(folder / 'tokenizer.json')
            write_json(folder / 'provenance.json', dict(protocol, model_config=model_config.to_dict(),
                validation_sha256=inputs['metadata']['validation_sha256'], variant=schedule_name))
            model.to(training_config.device)
            initial_evaluation = evaluate_bpb(model, inputs['tokenizer'], inputs['validation'])
            arguments = dict(resume=checkpoint, stop_after=config.get('stop_after'), checkpoint_metadata=experiment)
            trained = (train_shards(model, inputs['manifest_path'], training_config, folder, **arguments)
                       if inputs['manifest'] is not None else
                       train_model(model, [inputs['tokenizer'].encode(text) for text in inputs['train']],
                                   training_config, folder, **arguments))
            evaluation = evaluate_bpb(model, inputs['tokenizer'], inputs['validation'])
            final_data[schedule_name] = trained['data_state']
            histories[schedule_name] = trained['history']
            row = dict(counts, model=f'{name}-{schedule_name}', schedule=schedule_name,
                initial_weights_sha256=observed_initial_sha, initial_evaluation=initial_evaluation,
                final_weights_sha256=state_fingerprint(model.state_dict()),
                model_config=model_config.to_dict(), training_config=asdict(training_config),
                resolved_schedule=trained['scheduler'], bpb=evaluation['bpb'], evaluation=evaluation,
                tokens_seen=trained['tokens_seen'], actual_steps=trained['step'], completed=trained['completed'],
                requested_target_tokens=requested_tokens,
                planned_dense_tokens=training_config.steps * training_config.batch_size * training_config.context_length * training_config.gradient_accumulation,
                context_tokens=model.context_length, vocab_size=inputs['tokenizer'].vocab_size,
                checkpoint=trained['checkpoint'], tokenizer=str(folder / 'tokenizer.json'),
                training_seconds=sum(row['time_s'] for row in trained['history']),
                data_state_sha256=_fingerprint_json(trained['data_state']))
            rows.append(row)
            write_json(folder / 'result.json', row)
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        same_tokens = [row['tokens'] for row in histories['cosine']] == [row['tokens'] for row in histories['wsd']]
        same_cursor = final_data['cosine'] == final_data['wsd']
        if not same_tokens or not same_cursor:
            raise RuntimeError('schedule variants consumed different token counts or data trajectories')
        complete = all(row['completed'] for row in rows)
        result = {'experiment': 'schedule_ablation', 'campaign_id': campaign_id, 'protocol': protocol,
            'model_config': model_config.to_dict(), 'models': rows, 'training_history': histories,
            'corpus': inputs['metadata'], 'data': inputs['metadata'],
            'matched_initial_weights': True, 'matched_actual_token_counts': same_tokens,
            'matched_final_data_cursor': same_cursor, 'experiment_complete': complete,
            'comparison': {'wsd_minus_cosine_bpb': rows[1]['bpb'] - rows[0]['bpb'],
                           'status': 'measured_final' if complete else 'interrupted_partial',
                           'interpretation': 'single matched-seed measurement; no multi-seed confidence or guaranteed WSD improvement'},
            'figures': [_plot(record, rows, histories, inputs['metadata'])],
            'publication_ready': False, 'invocation': config.get('invocation'),
            'pending_production_result': config['tier'] != 'spark' or not complete,
            'limitations': ['independent learning-rate schedule intervention on one fixed architecture',
                           'document sampler counts actual non-padding targets; dense shards use rounded whole-step budgets',
                           'runtime is observed sequentially; this is not an isolated hardware speed comparison',
                           'bitwise resume is tested on deterministic CPU; nondeterministic GPU kernels require separate device validation',
                           'publication requires the full intended corpus/budget, review, and uncertainty analysis']}
        if not complete:
            result.update(run_id=record.run_id, tier=config['tier'], part=10)
            write_json(record.directory / 'metrics.json', result)
            write_json(record.directory / 'status.json', {'status': 'interrupted', 'run_id': record.run_id,
                'reason': 'stop_after reached; resume_run restores both schedules with the original horizon'})
            return result
        result = record.finish(result)
        write_json(root / 'results' / 'part10' / 'schedules' / f"latest-{config['tier']}.json", result)
        return result
    except Exception as error:
        write_json(record.directory / 'status.json', {'status': 'failed', 'run_id': record.run_id,
            'error_type': type(error).__name__, 'error': str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--device')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--resume-run', type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1: parser.error('--threads must be positive')
    config = yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict): parser.error('configuration must be a mapping')
    if args.device: config.setdefault('training', {})['device'] = args.device
    if args.stop_after is not None: config['stop_after'] = args.stop_after
    if args.resume_run is not None: config['resume_run'] = str(args.resume_run)
    config['invocation'] = [sys.executable, '-m', 'drm.episodes.schedules', *(sys.argv[1:] if argv is None else argv)]
    config['source_config_sha256'] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    torch.set_num_threads(args.threads)
    result = run_schedule_ablation(config, args.root.resolve())
    summary = {key: result[key] for key in ('run_id', 'campaign_id', 'experiment_complete', 'comparison', 'pending_production_result')}
    summary['models'] = [{key: row[key] for key in ('schedule', 'bpb', 'tokens_seen', 'actual_steps', 'checkpoint')} for row in result['models']]
    print(json.dumps(json_safe(summary), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
