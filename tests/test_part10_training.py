"""Offline checks for the Part 10 matched budget and training attention path."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from drm.models.gpt import GPT
from drm.models.modern import staircase_configs
from drm.part08 import Part08GPT, attention_layout


@pytest.fixture(scope="module")
def runner():
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location("train_part10", tools / "train_part10.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(tools))


def test_matched_plan(runner):
    variants = list(runner.plan())
    assert [rung.name for rung, _ in variants] == ["base", "rmsnorm", "rope", "swiglu", "gqa", "qknorm"]
    assert {rung.target_count for rung, _ in variants} == {50_069_504}
    assert len({tuple(rung.schedule().items()) for rung, _ in variants}) == 1
    assert all(config.context_length == 2048 for _, config in variants)


@pytest.mark.parametrize("stage_index", range(6))
def test_training_route_matches_explicit_attention_and_isolates_documents(runner, stage_index):
    base = next(runner.plan())[1]
    tiny = replace(base, vocab_size=19, context_length=8, n_layers=1, d_model=24)
    stage, cfg = staircase_configs(tiny, n_kv_heads=2)[stage_index]
    torch.manual_seed(42)
    study = Part08GPT(cfg, backend="sdpa").double()
    explicit = GPT(replace(cfg, use_sdpa=False)).double()
    explicit.load_state_dict(study.state_dict(), strict=True)
    tokens = torch.tensor([[18, 5, 7, 18, 3, 2]])
    layout = attention_layout(tokens, 18, "cpu", "sdpa")
    got = study(tokens, attn_mask=layout)
    want = explicit(tokens, attn_mask=layout.dense)
    torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-10)
    got.square().mean().backward()
    want.square().mean().backward()
    for (name, left), (other, right) in zip(study.named_parameters(), explicit.named_parameters(), strict=True):
        assert name == other
        torch.testing.assert_close(left.grad, right.grad, atol=1e-10, rtol=1e-10)
    alternate = tokens.clone()
    alternate[0, 1:3] = torch.tensor([6, 8])
    with torch.no_grad():
        isolated = study(alternate, attn_mask=layout)
    torch.testing.assert_close(got[:, 3:], isolated[:, 3:], atol=1e-10, rtol=1e-10)
    assert stage


def test_deterministic_execution_policy(runner, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    before = (torch.are_deterministic_algorithms_enabled(),
              torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
              torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled())
    try:
        policy = runner.configure_execution()
        assert policy == {"revision": "deterministic-efficient-v2", "deterministic_algorithms": True,
                          "sdpa_kernel": "EFFICIENT_ATTENTION", "cublas_workspace_config": ":4096:8"}
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not any((torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(),
                        torch.backends.cuda.cudnn_sdp_enabled()))
        assert not torch.backends.cudnn.benchmark
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    finally:
        torch.use_deterministic_algorithms(before[0])
        for setter, enabled in zip((torch.backends.cuda.enable_flash_sdp, torch.backends.cuda.enable_mem_efficient_sdp,
                                    torch.backends.cuda.enable_math_sdp, torch.backends.cuda.enable_cudnn_sdp), before[1:]):
            setter(enabled)


def test_execution_rejects_missing_workspace_configuration(runner, monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        runner.configure_execution()
