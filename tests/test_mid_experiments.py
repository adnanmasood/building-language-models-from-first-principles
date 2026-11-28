"""Offline integration: real trained weights, measured diagnostics, honest scope."""
import json
from pathlib import Path

import pytest
import torch

from drm.episodes.attention_transformers import run_mid


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.slow
@pytest.mark.parametrize('part', [5, 6, 7])
def test_mid_smoke_records_actual_training_and_scoped_evidence(tmp_path, part, one_thread):
    config = {'tier': 'smoke', 'seed': 42, 'model': {'d_model': 8, 'n_heads': 2, 'n_layers': 1},
              'training': {'steps': 2, 'batch_size': 2, 'context_length': 8, 'log_every': 10},
              'sample_tokens': 1, 'character_long_context': 16,
              'variance_trials': 128, 'cache_probe_tokens': 6, 'cache_timing_repetitions': 1,
              'bpe': {'vocab_size': 264}}
    result = run_mid(part, config, tmp_path)
    assert result['tier'] == 'smoke' and result['part'] == part
    assert not result['publication_ready'] and not result['full_episode_evidence_complete']
    assert not result['corpus']['publication_eligible']
    assert result['production_ablations_remaining']
    run = tmp_path / 'results' / 'runs' / result['run_id']
    assert json.loads((run / 'status.json').read_text())['status'] == 'complete'
    assert json.loads((run / 'metrics.json').read_text())['run_id'] == result['run_id']
    for row in result['models']:
        assert row['training_steps'] == 2 and row['training_completed']
        assert row['tokens_seen'] > 0 and row['training_seconds'] > 0
        assert row['evaluation']['bytes_scored'] == result['corpus']['validation_bytes']
        assert row['evaluation']['documents_scored'] == 2
        assert row['evaluation']['includes_terminal_eot']
        assert row['params_total'] >= row['params_nonembed'] > 0
        checkpoint = torch.load(row['checkpoint'], weights_only=False)
        assert checkpoint['step'] == 2 and checkpoint['tokens_seen'] == row['tokens_seen']
        assert Path(row['tokenizer']).is_file()
        assert len(Path(row['metrics_file']).read_text().splitlines()) == 2
    for filename in result['figures']:
        assert Path(filename).stat().st_size > 1000
        assert Path(filename).with_suffix('.svg').is_file()
    assert len(result['figures']) == 5
    for filename in result['samples']:
        assert len(json.loads(Path(filename).read_text())['samples']) == 20
    if part == 5:
        checks = result['attention_checks']
        assert checks['explicit_sdpa_max_abs_error'] < 1e-12
        assert checks['unmasked_permutation_max_abs_error'] < 1e-12
        assert checks['future_perturbation_max_abs_error'] == 0
        assert checks['forbidden_attention_max'] == 0
        assert len(result['models']) == 3
        assert len(checks['worked_qkv']['output']) == 3
    elif part == 6:
        assert len(result['models']) == 8
        assert len({r['params_total'] for r in result['models']}) > 1
        assert result['comparison_protocol']['variants'][0] == 'baseline'
    else:
        assert all(r['passed'] for r in result['bpe_roundtrips'])
        assert all(r['passed'] for r in result['cache_probes'].values())
        assert not result['comparison_protocol']['gpt2_merge_parity_claimed']
        assert not result['comparison_protocol']['parameter_matched']
        stats = result['tokenization']
        assert stats['char-short']['content_tokens'] == stats['char-long']['content_tokens']
        assert stats['custom-bpe']['content_tokens'] < stats['char-short']['content_tokens']


@pytest.mark.unit
def test_mid_rejects_unprepared_production_data(tmp_path):
    with pytest.raises(ValueError, match='explicit prepared'):
        run_mid(6, {'tier': 'lesson'}, tmp_path)


@pytest.mark.unit
def test_mid_rejects_reference_fidelity_tier(tmp_path):
    with pytest.raises(ValueError, match='fidelity is separate'):
        run_mid(7, {'tier': 'fidelity'}, tmp_path)
