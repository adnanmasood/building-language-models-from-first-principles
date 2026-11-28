import pytest
import torch
from torch.nn import functional as F
from drm.models.attention import AttentionLM, CausalAvg, CausalSelfAttention, causal_mask, explicit_attention
from drm.models.attention_banded import banded_causal_mask

pytestmark = pytest.mark.unit


def test_running_average_matches_prefix_mean():
    x = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    expected = torch.stack([x[:, :i + 1].mean(1) for i in range(3)], dim=1)
    torch.testing.assert_close(CausalAvg()(x), expected)


def test_explicit_matches_sdpa_and_gradient():
    torch.manual_seed(31)
    q, k, v = [torch.randn(2, 3, 7, 4, requires_grad=True) for _ in range(3)]
    mask = causal_mask(7, 7)
    explicit, weights = explicit_attention(q, k, v, mask=mask)
    fused = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(explicit, fused, atol=1e-6, rtol=1e-5)
    a = torch.autograd.grad(explicit.square().sum(), (q, k, v), retain_graph=True)
    b = torch.autograd.grad(fused.square().sum(), (q, k, v))
    for actual, expected in zip(a, b):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    assert torch.count_nonzero(weights.masked_select(~mask)) == 0


def test_future_perturbation_does_not_change_past():
    torch.manual_seed(7)
    layer = CausalSelfAttention(16, 4).eval()
    x = torch.randn(2, 8, 16)
    changed = x.clone()
    changed[:, 5:] += 10 * torch.randn_like(changed[:, 5:])
    torch.testing.assert_close(layer(x)[:, :5], layer(changed)[:, :5], atol=0, rtol=0)


def test_unmasked_no_position_attention_permutation_equivariance():
    torch.manual_seed(17)
    layer = CausalSelfAttention(16, 4, causal=False).double().eval()
    x = torch.randn(2, 8, 16, dtype=torch.float64)
    p = torch.tensor([6, 1, 4, 0, 2, 7, 5, 3])
    torch.testing.assert_close(layer(x[:, p]), layer(x)[:, p], atol=1e-12, rtol=1e-12)


def test_banded_attention_zero_outside_window():
    q = torch.randn(2, 8, 4)
    mask = banded_causal_mask(8, 3)
    _, weights = explicit_attention(q, q, q, mask=mask)
    assert torch.count_nonzero(weights.masked_select(~mask)) == 0
    assert mask[7].tolist() == [False, False, False, False, False, True, True, True]


def test_all_masked_attention_is_finite_zero():
    q = torch.randn(1, 1, 2, 4)
    out, weights = explicit_attention(q, q, q, mask=torch.zeros(2, 2, dtype=torch.bool))
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.equal(weights, torch.zeros_like(weights))


@pytest.mark.parametrize("stage", ["average", "dot", "qkv"])
def test_attention_lm_stages_are_causal_and_trainable(stage):
    torch.manual_seed(3)
    model = AttentionLM(17, d_model=16, context_length=12, stage=stage)
    tokens = torch.randint(17, (2, 8))
    changed = tokens.clone(); changed[:, 5:] = (changed[:, 5:] + 1) % 17
    torch.testing.assert_close(model(tokens)[:, :5], model(changed)[:, :5], atol=0, rtol=0)
    loss = model.loss(tokens, torch.randint(17, (2, 8)))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
