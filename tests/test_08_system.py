import copy
from dataclasses import replace
import json
import random
import numpy as np
import pytest
import torch
from drm.models.gpt import GPT, GPTConfig
from drm.train.loop import TrainConfig, train_model, train_shards
from drm.train.checkpoint import capture_rng_state, restore_rng_state, load_checkpoint
from drm.train.precision import precision_report, autocast_context
from drm.train.schedule import cosine_lr
from drm.data.shard import write_shards


@pytest.mark.slow
def test_100_step_resume_matches_uninterrupted_with_dropout_and_accumulation(tmp_path):
    torch.manual_seed(6)
    original = GPT(GPTConfig(vocab_size=8, context_length=8, d_model=12, n_layers=1,
                            n_heads=3, dropout=.15))
    uninterrupted, interrupted = copy.deepcopy(original), copy.deepcopy(original)
    docs = [[1, 2, 3, 4, 5, 6, 7] * 3, [7, 6, 5, 4, 3, 2, 1] * 2, [2, 3]]
    cfg = TrainConfig(steps=100, batch_size=2, context_length=8, seed=45,
                      learning_rate=.005, warmup_steps=5, gradient_accumulation=2,
                      checkpoint_every=25, log_every=100)
    full = train_model(uninterrupted, docs, cfg, tmp_path / "full")
    half = train_model(interrupted, docs, cfg, tmp_path / "interrupted", stop_after=50)
    assert half["step"] == 50 and not half["completed"]
    # A fresh model and optimizer must restore all state, not merely weights.
    resumed_model = copy.deepcopy(original)
    resumed = train_model(resumed_model, docs, cfg, tmp_path / "interrupted", resume=half["checkpoint"])
    assert len(resumed["history"]) == 100
    assert [r["loss"] for r in full["history"]] == [r["loss"] for r in resumed["history"]]
    assert [r["lr"] for r in full["history"]] == [r["lr"] for r in resumed["history"]]
    for key, value in uninterrupted.state_dict().items():
        torch.testing.assert_close(value, resumed_model.state_dict()[key], rtol=0, atol=0)
    assert full["data_state"] == resumed["data_state"]
    lines = [json.loads(line) for line in (tmp_path / "interrupted" / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines] == list(range(1, 101))
    assert not list((tmp_path / "interrupted").glob("*.tmp"))


@pytest.mark.slow
def test_shard_cursor_resume_and_split_guard(tmp_path):
    path = write_shards([[1, 2, 3], [3, 2, 1], [2, 3, 1, 2]], tmp_path / "data", vocab_size=4, shard_tokens=4)
    torch.manual_seed(10)
    initial = GPT(GPTConfig(vocab_size=4, context_length=5, d_model=8, n_layers=1, n_heads=2, dropout=.1))
    cfg = TrainConfig(steps=12, batch_size=2, context_length=5, checkpoint_every=4, log_every=12)
    full_model, half_model = copy.deepcopy(initial), copy.deepcopy(initial)
    full = train_shards(full_model, path, cfg, tmp_path / "full")
    half = train_shards(half_model, path, cfg, tmp_path / "half", stop_after=5)
    resumed = train_shards(half_model, path, cfg, tmp_path / "half", resume=half["checkpoint"])
    assert [r["loss"] for r in full["history"]] == [r["loss"] for r in resumed["history"]]
    assert full["data_state"] == resumed["data_state"]
    validation = write_shards([[1, 3]], tmp_path / "val", vocab_size=4, split="validation")
    with pytest.raises(ValueError, match="validation/test"):
        train_shards(initial, validation, cfg, tmp_path / "invalid")


@pytest.mark.unit
def test_rng_roundtrip_covers_python_numpy_and_torch():
    random.seed(4); np.random.seed(5); torch.manual_seed(6)
    state = capture_rng_state()
    expected = (random.random(), np.random.random(3), torch.rand(3))
    restore_rng_state(state)
    assert random.random() == expected[0]
    np.testing.assert_array_equal(np.random.random(3), expected[1])
    assert torch.equal(torch.rand(3), expected[2])


@pytest.mark.unit
def test_precision_is_explicit_and_schedule_has_known_endpoints():
    assert precision_report("cpu")["fp8"] is False
    with pytest.raises(ValueError, match="unsupported"):
        autocast_context("cpu", "fp8")
    kwargs = dict(learning_rate=1.0, total_steps=10, warmup_steps=2, min_lr_ratio=.1)
    assert cosine_lr(0, **kwargs) == .5
    assert cosine_lr(1, **kwargs) == 1
    assert cosine_lr(9, **kwargs) == pytest.approx(.1)


@pytest.mark.slow
def test_resume_rejects_changed_schedule_or_corpus(tmp_path):
    model = GPT(GPTConfig(vocab_size=4, context_length=3, d_model=8, n_layers=1, n_heads=2))
    cfg = TrainConfig(steps=4, batch_size=1, context_length=3, log_every=4)
    partial = train_model(model, [[1, 2, 3]], cfg, tmp_path / "run", stop_after=2)
    checkpoint = load_checkpoint(partial["checkpoint"])
    assert checkpoint["scheduler"]["next_step"] == 2
    with pytest.raises(ValueError, match="changes steps"):
        train_model(model, [[1, 2, 3]], replace(cfg, steps=5), tmp_path / "changed", resume=partial["checkpoint"])
    with pytest.raises(ValueError, match="different training"):
        train_model(model, [[3, 2, 1]], cfg, tmp_path / "changed", resume=partial["checkpoint"])


@pytest.mark.slow
def test_start_hook_follows_first_gradients_and_checkpoint_binds_campaign(tmp_path):
    model = GPT(GPTConfig(vocab_size=4, context_length=3, d_model=8, n_layers=1, n_heads=2))
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    cfg = TrainConfig(steps=2, batch_size=1, context_length=3, log_every=2)
    metadata = {"campaign_id": "campaign-a", "prediction_sha256": "forecast-digest", "prediction_commit": None}
    calls = []
    def start():
        assert any(parameter.grad is not None for parameter in model.parameters())
        assert all(torch.equal(value, initial[key]) for key, value in model.state_dict().items())
        metadata["prediction_commit"] = "verified-commit"
        calls.append(True)
    partial = train_model(model, [[1, 2, 3]], cfg, tmp_path / "run", stop_after=1,
                          on_train_start=start, checkpoint_metadata=metadata)
    assert calls == [True]
    assert load_checkpoint(partial["checkpoint"])["experiment"] == metadata
    with pytest.raises(ValueError, match="experiment lineage"):
        train_model(model, [[1, 2, 3]], cfg, tmp_path / "wrong-campaign", resume=partial["checkpoint"],
                    checkpoint_metadata=dict(metadata, campaign_id="older-campaign"))
    resumed = train_model(model, [[1, 2, 3]], cfg, tmp_path / "resumed", resume=partial["checkpoint"],
                          checkpoint_metadata=metadata, on_train_start=lambda: pytest.fail("resealed a resumed campaign"))
    assert resumed["completed"]
