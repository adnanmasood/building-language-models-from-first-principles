import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from drm.episodes.pretraining import run_pretraining, _launch_flagship, _protocol, _forecast_check
from drm.eval.scaling import write_prediction
from drm.models.gpt3_configs import get_config, FLAGSHIP_NAME
from drm.data.split import ordered_documents_hash
from drm.tokenizers.chars import CharTokenizer
from drm.data.shard import write_shards

pytestmark = pytest.mark.slow


def _config(part):
    return {"part": part, "tier": "smoke", "seed": 42,
            "model": {"d_model": 8, "n_layers": 1, "n_heads": 2, "context_length": 8},
            "training": {"steps": 2, "batch_size": 2, "context_length": 8, "log_every": 10},
            "decode_tokens": 2, "decode_repeats": 1, "bootstrap_samples": 20}


def test_pretraining_actual_smoke_and_interruption_status(tmp_path):
    cfg = _config(8)
    cfg["stop_after"] = 1
    partial = run_pretraining(8, cfg, tmp_path)
    assert not partial["experiment_complete"]
    directory = tmp_path / "results" / "runs" / partial["run_id"]
    assert json.loads((directory / "status.json").read_text())["status"] == "interrupted"
    assert not (tmp_path / "results" / "part08" / "latest-smoke.json").exists()
    cfg.pop("stop_after")
    cfg["resume"] = partial["models"][0]["checkpoint"]
    result = run_pretraining(8, cfg, tmp_path)
    assert result["experiment_complete"] and result["models"][0]["actual_steps"] == 2
    assert result["models"][0]["tokens_seen"] > 0
    assert not result["publication_ready"]


def test_staircase_runs_all_interventions_and_reports_real_quantization(tmp_path):
    result = run_pretraining(10, _config(10), tmp_path)
    assert len(result["models"]) == 6
    assert all(r["actual_steps"] == 2 for r in result["models"])
    assert result["forecast_comparison"]["status"] == "pending"
    assert result["quantization"]["nvfp4"]["available"] is False
    assert result["quantization"]["int8"]["conversion"]["accelerated_int8_kernel"] is False
    assert len(result["decode"]) == 6
    for path in result["figures"]: assert Path(path).exists()


def test_smoke_cannot_launch_flagship(tmp_path):
    cfg = _config(9); cfg["launch_flagship"] = True
    with pytest.raises(ValueError, match="explicit spark tier"):
        run_pretraining(9, cfg, tmp_path)


def test_ladder_protocol_mismatch_is_rejected(tmp_path):
    cfg = _config(9)
    cfg["ladder"] = [{"d_model": 8, "n_heads": 2, "context_length": 8},
                     {"d_model": 16, "n_heads": 2, "context_length": 16},
                     {"d_model": 24, "n_heads": 2}, {"d_model": 32, "n_heads": 2}]
    with pytest.raises(ValueError, match="protocols differ"):
        run_pretraining(9, cfg, tmp_path)


def test_shard_budget_requires_explicit_repetition(tmp_path):
    tok = CharTokenizer("abc", byte_fallback=True)
    tok.save(tmp_path / "tokenizer.json")
    path = write_shards([tok.encode("abcabc")], tmp_path / "shards", vocab_size=tok.vocab_size)
    (tmp_path / "validation.jsonl").write_text(json.dumps({"text": "bac"}) + "\n")
    cfg = _config(8)
    cfg["data"] = {"shards_manifest": str(path), "validation_jsonl": "validation.jsonl", "tokenizer": "tokenizer.json"}
    with pytest.raises(ValueError, match="allow_repeat_dataset"):
        run_pretraining(8, cfg, tmp_path)


def test_measured_smoke_ladder_seals_forecast_without_launch(tmp_path):
    cfg = _config(9)
    result = run_pretraining(9, cfg, tmp_path)
    assert len(result["models"]) == 6
    assert all(row["actual_steps"] == 2 for row in result["models"])
    assert not result["flagship_launched"]
    assert not result["forecast"]["publication_eligible"]
    path = Path(result["prediction_path"])
    assert path.is_file()
    assert not (tmp_path / "results/part09/prediction.json").exists()
    assert result["forecast"]["forecast_protocol"] == "DRM pre-start immutable forecast v1"
    assert len(result["forecast"]["observations"]) == 6
    assert len(result["protocol"]["implementation_sha256"]) == 64


def test_flagship_requires_committed_forecast_before_allocating_model(tmp_path, monkeypatch):
    config = {"tier": "spark", "training": {"context_length": 2048}}
    model_config = get_config(FLAGSHIP_NAME)
    inputs = {"tokenizer": SimpleNamespace(vocab_size=50257, eot_id=50256, name="gpt2"),
              "manifest": {"tokens": 20_000_000_000},
              "metadata": {key: "a" * 64 for key in
                ("tokenizer_sha256", "training_fingerprint", "validation_sha256", "validation_documents_sha256", "implementation_sha256")}}
    prediction_path = tmp_path / "results/part09/prediction.json"
    start_path = tmp_path / "results/part09/flagship-start.json"
    write_prediction(prediction_path,
                     {"publication_eligible": True, "tier": "spark", "target_model_config": model_config.to_dict(),
                      "protocol": _protocol(inputs, model_config, config)}, start_path)
    def forbidden_allocation(*args, **kwargs):
        pytest.fail("the flagship was allocated before its forecast commit was verified")
    monkeypatch.setattr("drm.episodes.pretraining.GPT", forbidden_allocation)
    with pytest.raises(RuntimeError, match="commit the exact forecast"):
        _launch_flagship(config, tmp_path, SimpleNamespace(run_id="guard-test"), inputs)
    assert not start_path.exists()


@pytest.mark.parametrize("tier", ["smoke", "lesson"])
def test_shards_reject_different_tokenizer_mapping_with_same_vocab_and_eot(tmp_path, monkeypatch, tier):
    original = CharTokenizer("abc", byte_fallback=True)
    different = CharTokenizer("xyz", byte_fallback=True)
    assert original.vocab_size == different.vocab_size and original.eot_id == different.eot_id
    original.save(tmp_path / "original.json")
    different.save(tmp_path / "different.json")
    manifest_path = write_shards([original.encode("abcabc")], tmp_path / "shards", vocab_size=original.vocab_size)
    manifest = json.loads(manifest_path.read_text())
    manifest["tokenizer_sha256"] = hashlib.sha256((tmp_path / "original.json").read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    (tmp_path / "validation.jsonl").write_text(json.dumps({"text": "yxz"}) + "\n")
    config = _config(8)
    config.update(tier=tier, data={"shards_manifest": str(manifest_path), "tokenizer": "different.json",
                                    "validation_jsonl": "validation.jsonl"})
    monkeypatch.setattr("drm.episodes.pretraining.GPT", lambda *a, **k: pytest.fail("allocated model before tokenizer check"))
    with pytest.raises(ValueError, match="tokenizer_sha256 differs"):
        run_pretraining(8, config, tmp_path)


def test_non_smoke_shards_require_tokenizer_identity(tmp_path):
    tokenizer = CharTokenizer("abc", byte_fallback=True)
    tokenizer.save(tmp_path / "tokenizer.json")
    manifest_path = write_shards([tokenizer.encode("abcabc")], tmp_path / "shards", vocab_size=tokenizer.vocab_size)
    (tmp_path / "validation.jsonl").write_text(json.dumps({"text": "bac"}) + "\n")
    config = _config(8)
    config.update(tier="lesson", data={"shards_manifest": str(manifest_path), "tokenizer": "tokenizer.json",
                                       "validation_jsonl": "validation.jsonl"})
    with pytest.raises(ValueError, match="require a tokenizer_sha256"):
        run_pretraining(8, config, tmp_path)


def _flagship_test_case(tmp_path):
    config = {"tier": "spark", "training": {"context_length": 2048}}
    model_config = get_config(FLAGSHIP_NAME)
    inputs = {"tokenizer": SimpleNamespace(vocab_size=50257, eot_id=50256, name="gpt2"),
              "manifest": {"tokens": 20_000_000_000},
              "metadata": {key: "a" * 64 for key in
                ("tokenizer_sha256", "training_fingerprint", "validation_sha256", "validation_documents_sha256", "implementation_sha256")}}
    prediction_path = tmp_path / "results/part09/prediction.json"
    start_path = tmp_path / "results/part09/flagship-start.json"
    write_prediction(prediction_path,
                     {"publication_eligible": True, "tier": "spark", "target_model_config": model_config.to_dict(),
                      "protocol": _protocol(inputs, model_config, config)}, start_path)
    return config, inputs, prediction_path, start_path


def test_allocation_failure_leaves_no_flagship_start_and_can_retry(tmp_path, monkeypatch):
    config, inputs, _, start_path = _flagship_test_case(tmp_path)
    monkeypatch.setattr("drm.episodes.pretraining._committed_prediction", lambda path: "verified-test-commit")
    def out_of_memory(*args, **kwargs):
        raise RuntimeError("test allocation failure")
    monkeypatch.setattr("drm.episodes.pretraining.GPT", out_of_memory)
    record = SimpleNamespace(run_id="allocation-test")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="test allocation failure"):
            _launch_flagship(config, tmp_path, record, inputs)
        assert not start_path.exists()


def test_forecast_protocol_distinguishes_attention_and_ffn_family_and_document_boundaries(tmp_path):
    config, inputs, _, _ = _flagship_test_case(tmp_path)
    base = get_config(FLAGSHIP_NAME)
    reference = _protocol(inputs, base, config)
    for changed in [replace(base, n_kv_heads=1), replace(base, d_ff=1024)]:
        assert _protocol(inputs, changed, config)["sha256"] != reference["sha256"]
    assert _protocol(inputs, replace(base, n_kv_heads=base.n_heads), config) == reference
    inputs["metadata"]["validation_sha256"] = hashlib.sha256(b"abc").hexdigest()
    inputs["metadata"]["validation_documents_sha256"] = ordered_documents_hash(["ab", "c"])
    first = _protocol(inputs, base, config)
    inputs["metadata"]["validation_documents_sha256"] = ordered_documents_hash(["a", "bc"])
    assert _protocol(inputs, base, config)["sha256"] != first["sha256"]


def test_forecast_comparison_rejects_checkpoint_without_campaign_lineage(tmp_path):
    from drm.models.gpt import GPT, GPTConfig
    from drm.train.loop import train_model, TrainConfig
    config, inputs, prediction_path, start_path = _flagship_test_case(tmp_path)
    started = {"run_id": "new-campaign", "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
               "commit_verified": True, "prediction_commit": "verified-test-commit"}
    start_path.write_text(json.dumps(started))
    model_dir = tmp_path / "older-model"
    model_dir.mkdir()
    (model_dir / "provenance.json").write_text(json.dumps(inputs["metadata"]))
    checkpoint = model_dir / "checkpoint.pt"
    train_model(GPT(GPTConfig(vocab_size=4, context_length=3, d_model=8, n_layers=1, n_heads=2)),
                [[1, 2, 3]], TrainConfig(steps=1, batch_size=1, context_length=3, log_every=10), model_dir)
    config["flagship_checkpoint"] = str(checkpoint)
    with pytest.raises(ValueError, match="experiment lineage"):
        _forecast_check(config, tmp_path, inputs)
