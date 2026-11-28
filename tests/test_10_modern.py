import pytest
import torch
from drm.models.attention import CausalSelfAttention
from drm.models.positional import apply_rope
from drm.models.gpt import GPT, GPTConfig
from drm.models.modern import modern_config, staircase_configs
from drm.models.attention_only import AttentionOnlyLM, induction_score

pytestmark = pytest.mark.unit


def test_rope_norm_and_relative_position_invariance():
    torch.manual_seed(3)
    q, k = torch.randn(2, 3, 4, 8, dtype=torch.float64), torch.randn(2, 3, 4, 8, dtype=torch.float64)
    torch.testing.assert_close(apply_rope(q, offset=3).norm(dim=-1), q.norm(dim=-1), atol=1e-12, rtol=1e-12)
    a = apply_rope(q, offset=3) @ apply_rope(k, offset=7).transpose(-2, -1)
    b = apply_rope(q, offset=13) @ apply_rope(k, offset=17).transpose(-2, -1)
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_gqa_equal_head_count_reduces_to_mha_exactly():
    torch.manual_seed(9)
    mha = CausalSelfAttention(32, 4).eval()
    gqa = CausalSelfAttention(32, 4, n_kv_heads=4).eval()
    gqa.load_state_dict(mha.state_dict())
    x = torch.randn(2, 7, 32)
    assert torch.equal(mha(x), gqa(x))


def test_modern_backward_and_cumulative_staircase():
    config = modern_config(19, d_model=24, n_heads=3, n_kv_heads=1, n_layers=2,
                           context_length=16, qk_norm=True)
    model = GPT(config)
    loss = model.loss(torch.randint(19, (2, 9)), torch.randint(19, (2, 9)))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    steps = staircase_configs(GPTConfig(vocab_size=19, d_model=24, n_heads=3), n_kv_heads=1)
    assert [name for name, _ in steps] == ["base", "rmsnorm", "rope", "swiglu", "gqa", "qknorm"]
    assert steps[0][1].norm == "layernorm" and steps[-1][1].qk_norm


def test_attention_only_maps_and_induction_measurement():
    model = AttentionOnlyLM(GPTConfig(vocab_size=19, d_model=16, n_heads=2,
                            n_layers=2, context_length=16)).eval()
    seq = torch.tensor([[1, 3, 7, 2, 1, 3, 7, 2]])
    maps = model.attention_maps(seq)
    assert len(maps) == 2 and maps[0].shape == (1, 2, 8, 8)
    score = induction_score(maps[1], 4)
    assert score.shape == (1, 2) and ((score >= 0) & (score <= 1)).all()
    known = torch.zeros(1, 2, 8, 8)
    known[..., 4, 1] = known[..., 5, 2] = known[..., 6, 3] = 1
    assert torch.equal(induction_score(known, 4), torch.ones(1, 2))
