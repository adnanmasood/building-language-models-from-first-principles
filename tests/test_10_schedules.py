import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import pytest
import torch
from drm.episodes.schedules import run_schedule_ablation
from drm.episodes.pretraining import run_pretraining
from drm.models.gpt import GPT, GPTConfig
from drm.train.checkpoint import load_checkpoint, save_checkpoint
from drm.train.loop import TrainConfig, train_model
from drm.train.schedule import schedule_spec, scheduled_lr


@pytest.mark.unit
def test_wsd_known_phase_values_and_fraction_rounding():
    spec = schedule_spec(schedule='wsd', learning_rate=1., total_steps=9,
                         warmup_steps=2, wsd_decay_steps=3, min_lr_ratio=.1)
    assert [scheduled_lr(step, spec) for step in range(9)] == pytest.approx([.5, 1, 1, 1, 1, 1, .7, .4, .1])
    assert spec['stable_steps'] == 4 and spec['decay_shape'] == 'linear'
    fractional = schedule_spec(schedule='wsd', learning_rate=1., total_steps=10,
                               warmup_steps=2, wsd_decay_fraction=.25)
    assert fractional['decay_steps'] == 3 and fractional['stable_steps'] == 5
    assert fractional['declared_decay_fraction'] == .25
    for invalid in ({}, {'wsd_decay_steps': 3, 'wsd_decay_fraction': .2},
                    {'wsd_decay_steps': 8}, {'wsd_decay_fraction': float('nan')}):
        with pytest.raises(ValueError):
            schedule_spec(schedule='wsd', learning_rate=1., total_steps=10, warmup_steps=2, **invalid)
    with pytest.raises(ValueError, match='absent'):
        TrainConfig(wsd_decay_steps=2).validate()


@pytest.mark.slow
def test_wsd_resume_restores_exact_loss_lr_rng_data_and_weights(tmp_path):
    torch.manual_seed(31)
    initial = GPT(GPTConfig(vocab_size=8, context_length=8, d_model=12,
                            n_heads=3, n_layers=1, dropout=.2))
    docs = [[1, 2, 3, 4, 5, 6, 7] * 3, [7, 6, 5, 4, 3, 2, 1] * 2, [3, 2]]
    cfg = TrainConfig(steps=18, batch_size=2, context_length=8, seed=9,
        warmup_steps=3, schedule='wsd', wsd_decay_steps=5,
        gradient_accumulation=2, checkpoint_every=3, log_every=18)
    full_model, interrupted_model = copy.deepcopy(initial), copy.deepcopy(initial)
    full = train_model(full_model, docs, cfg, tmp_path / 'full')
    partial = train_model(interrupted_model, docs, cfg, tmp_path / 'partial', stop_after=7)
    checkpoint = load_checkpoint(partial['checkpoint'])
    assert checkpoint['scheduler']['type'] == 'warmup_stable_decay'
    assert checkpoint['scheduler']['stable_steps'] == 10
    assert checkpoint['scheduler']['next_step'] == 7
    resumed_model = copy.deepcopy(initial)
    resumed = train_model(resumed_model, docs, cfg, tmp_path / 'partial', resume=partial['checkpoint'])
    for key in ('loss', 'lr', 'tokens', 'tokens_seen'):
        assert [row[key] for row in full['history']] == [row[key] for row in resumed['history']]
    assert full['data_state'] == resumed['data_state']
    assert all(torch.equal(value, resumed_model.state_dict()[name]) for name, value in full_model.state_dict().items())
    with pytest.raises(ValueError, match='changes wsd_decay_steps'):
        train_model(copy.deepcopy(initial), docs, replace(cfg, wsd_decay_steps=4), tmp_path / 'bad', resume=partial['checkpoint'])


@pytest.mark.slow
def test_legacy_implicit_cosine_checkpoint_migrates_only_known_defaults(tmp_path):
    torch.manual_seed(3)
    original = GPT(GPTConfig(vocab_size=4, context_length=3, d_model=8, n_heads=2, n_layers=1))
    cfg = TrainConfig(steps=4, batch_size=1, context_length=3, log_every=4)
    docs = [[1, 2, 3, 1, 2, 3]]
    full = train_model(copy.deepcopy(original), docs, cfg, tmp_path / 'full')
    half = train_model(copy.deepcopy(original), docs, cfg, tmp_path / 'half', stop_after=2)
    legacy = load_checkpoint(half['checkpoint'])
    for key in ('schedule', 'wsd_decay_steps', 'wsd_decay_fraction'):
        legacy['config'].pop(key)
    legacy['scheduler'] = {'type': 'warmup_cosine', 'next_step': 2}
    legacy_path = save_checkpoint(tmp_path / 'legacy.pt', legacy)
    resumed = train_model(copy.deepcopy(original), docs, cfg, tmp_path / 'resumed', resume=legacy_path)
    assert [x['loss'] for x in resumed['history']] == [x['loss'] for x in full['history']]
    with pytest.raises(ValueError, match='changes schedule'):
        train_model(copy.deepcopy(original), docs, replace(cfg, schedule='wsd', wsd_decay_steps=1),
                    tmp_path / 'incorrect', resume=legacy_path)


def small_config():
    return {'part': 10, 'tier': 'smoke', 'seed': 19,
        'model': {'d_model': 8, 'n_layers': 1, 'n_heads': 2, 'context_length': 8, 'dropout': .1},
        'training': {'steps': 6, 'batch_size': 2, 'context_length': 8,
                     'learning_rate': .002, 'warmup_steps': 1, 'log_every': 10},
        'wsd': {'decay_steps': 2}}


@pytest.mark.slow
def test_independent_smoke_ablation_and_resume_are_actual_matched_runs(tmp_path):
    cfg = small_config()
    full = run_schedule_ablation(cfg, tmp_path)
    assert full['experiment_complete'] and full['matched_initial_weights']
    assert full['matched_actual_token_counts'] and full['matched_final_data_cursor']
    assert not full['publication_ready'] and full['pending_production_result']
    rows = full['models']
    assert rows[0]['initial_weights_sha256'] == rows[1]['initial_weights_sha256']
    assert rows[0]['final_weights_sha256'] != rows[1]['final_weights_sha256']
    assert rows[0]['tokens_seen'] == rows[1]['tokens_seen'] == 96
    assert all(math.isfinite(row['bpb']) and Path(row['checkpoint']).is_file() for row in rows)
    assert full['comparison']['wsd_minus_cosine_bpb'] == rows[1]['bpb'] - rows[0]['bpb']
    assert all(Path(path).is_file() for path in full['figures'])
    partial = run_schedule_ablation(dict(cfg, stop_after=3), tmp_path)
    partial_directory = tmp_path / 'results' / 'runs' / partial['run_id']
    assert not partial['experiment_complete']
    assert json.loads((partial_directory / 'status.json').read_text())['status'] == 'interrupted'
    resumed = run_schedule_ablation(dict(cfg, resume_run=str(partial_directory)), tmp_path)
    assert resumed['campaign_id'] == partial['campaign_id'] and resumed['experiment_complete']
    for name in ('cosine', 'wsd'):
        for key in ('loss', 'lr', 'tokens_seen'):
            assert [x[key] for x in full['training_history'][name]] == [x[key] for x in resumed['training_history'][name]]
    assert [x['final_weights_sha256'] for x in full['models']] == [x['final_weights_sha256'] for x in resumed['models']]


@pytest.mark.unit
def test_staircase_does_not_silently_accept_wsd(tmp_path):
    cfg = small_config()
    with pytest.raises(ValueError, match='schedule_ablation configurations'):
        run_pretraining(10, dict(cfg, experiment='schedule_ablation'), tmp_path)
    cfg['training'].update(schedule='wsd', wsd_decay_steps=2)
    with pytest.raises(ValueError, match='independent WSD'):
        run_pretraining(10, cfg, tmp_path)
    assert not (tmp_path / 'results').exists()
