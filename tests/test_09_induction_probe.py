import numpy as np
import pytest
import torch

from drm.models.attention_only import AttentionOnlyLM
from drm.models.gpt import GPTConfig
from drm.part09_induction import ProbeConfig, ablate_head, draw_pairs, run_probe


pytestmark = pytest.mark.unit


def test_fresh_control_shares_only_the_prefix():
    repeated, fresh = draw_pairs(np.random.default_rng(0), batch=4, length=8,
                                 vocab_size=16, device='cpu')
    assert torch.equal(repeated[:, :8], fresh[:, :8])
    assert torch.equal(repeated[:, :8], repeated[:, 8:])
    assert all(len(set(row.tolist())) == 16 for row in fresh)


def test_ablation_removes_only_requested_contribution_and_restores_on_failure():
    model = AttentionOnlyLM(GPTConfig(8, d_model=8, n_heads=2, n_layers=2))
    projection = model.blocks[1].attn.out_proj
    inputs = torch.arange(8, dtype=torch.float32).view(1, 1, 8)
    baseline = projection(inputs)
    masked = inputs.clone()
    masked[..., 4:] = 0
    expected = projection(masked)
    with pytest.raises(RuntimeError, match='deliberate'):
        with ablate_head(model, layer=1, head=1):
            torch.testing.assert_close(projection(inputs), expected)
            assert not torch.equal(projection(inputs), baseline)
            raise RuntimeError('deliberate evaluation failure')
    torch.testing.assert_close(projection(inputs), baseline)


def test_probe_holds_out_repeat_lags_and_records_paired_metrics():
    result = run_probe(ProbeConfig(steps=2, eval_every=1, width=16, heads=2,
                                   batch_size=2, calibration_per_length=2, test_per_length=3,
                                   bootstrap_draws=20))
    split = result['split']
    assert set(split['test_span_lengths']).isdisjoint(split['training_span_lengths'])
    assert result['candidate']['head'] != result['control']['head']
    assert [row['step'] for row in result['training_curve']] == [0, 1, 2]
    for condition in ['repeated', 'fresh']:
        assert result['baseline'][condition]['targets'] == 3 * sum(n - 1 for n in split['test_span_lengths'])
        actual = result['ablation']['candidate']['deltas'][condition]['cross_entropy_delta_nats']
        expected = (result['ablation']['candidate']['metrics'][condition]['cross_entropy_nats']
                    - result['baseline'][condition]['cross_entropy_nats'])
        assert actual == pytest.approx(expected, abs=1e-7)

    panel = result['attention_map']
    length = panel['span_length']
    assert panel['aligned_query_key_pairs'] == [[length + i, i + 1] for i in range(length - 1)]
    weights = np.array(panel['repeated']['weights'])
    np.testing.assert_array_equal(np.triu(weights, k=1), 0.)
    np.testing.assert_allclose(weights.sum(axis=-1), 1., atol=1e-6)
