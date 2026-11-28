import argparse
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from drm.models.gpt import GPT, GPTConfig
from drm.tokenizers import CharTokenizer
from drm.train.checkpoint import save_checkpoint
import release_series_weights as release


def fixture(tmp_path, part):
    tokenizer = CharTokenizer.from_texts(["once upon a time"], byte_fallback=True)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    config = GPTConfig(vocab_size=tokenizer.vocab_size, d_model=16, n_heads=2,
                       n_layers=1, context_length=12)
    model = GPT(config).to(dtype=torch.float64)
    checkpoint = tmp_path / "milestone.pt"
    state = {"schema_version": 1, "model": model.state_dict(), "optimizer": {}, "rng": {},
             "data_state": {}, "step": 19, "config": {}, "scheduler": {},
             "model_config": config.to_dict()}
    if part == 7:
        state.update(targets_seen=1001, experiment={"data_manifest_sha256": "c" * 64})
    else:
        state["targets"] = 1001
    save_checkpoint(checkpoint, state)
    row = {"id": f"fixture-part{part}", "part": part, "file": checkpoint.name,
           "sha256": release.file_sha256(checkpoint), "bytes": checkpoint.stat().st_size,
           "step": 19, "targets": 1001, "parameters": model.num_params(),
           "tokenizer": "character", "data_manifest_sha256": "c" * 64}
    specification = {"file": tokenizer_path.name, "part": part,
                     "sha256": release.file_sha256(tokenizer_path)}
    return row, specification


@pytest.mark.unit
@pytest.mark.parametrize("part", [7, 8])
def test_export_preserves_float_dtype_tied_weights_and_expected_logits(tmp_path, part):
    row, tokenizer = fixture(tmp_path, part)
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"schema_version": 1, "models": [row],
                                    "tokenizers": {"character": tokenizer}}))
    assets = tmp_path / "assets"
    args = argparse.Namespace(inventory=inventory, output=assets, trust_local_checkpoint=True,
                             models=None, part07_root=tmp_path, part08_root=tmp_path,
                             part09_root=None, part10_root=None, part10_summary=None)
    assert release.export_inventory(args) == 0
    verification = argparse.Namespace(assets=assets, inventory=inventory, part10_summary=None, allow_partial=False)
    assert release.verify_registry(verification) == 0
    registry = release.read_json(assets / "registry.json")
    asset = assets / registry["models"][0]["archive"]
    with release.ZipFile(asset) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["parameter_dtype"] == "torch.float64"
        assert manifest["metadata"]["training_targets"] == 1001
        assert manifest["metadata"]["training_step"] == 19
    asset.write_bytes(asset.read_bytes() + b"tampering")
    with pytest.raises(ValueError, match="size or SHA-256"):
        release.verify_registry(verification)


@pytest.mark.unit
def test_checkpoint_hash_is_checked_before_any_pickle_read(tmp_path, monkeypatch):
    row, tokenizer = fixture(tmp_path, 7)
    row["sha256"] = "0" * 64
    monkeypatch.setattr(release, "load_checkpoint", lambda *_: pytest.fail("raw checkpoint must stay unopened"))
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        release.export_asset(row, {7: tmp_path}, {"character": tokenizer}, tmp_path)


@pytest.mark.unit
def test_incomplete_or_different_staircase_cannot_be_exported(tmp_path):
    row = {"id": "staircase", "part": 10, "stage": "base", "parameters": 100, "step": 4, "targets": 128}
    stage = {"stage": "base", "params_total": 100, "stop_updates": 4, "target_count": 128,
             "checkpoint_path": "stage/base.pt", "checkpoint_bytes": 837, "checkpoint_sha256": "c" * 64}
    inventory = {"schema_version": 1, "models": [row]}
    folder = tmp_path / "results/part10"
    folder.mkdir(parents=True)
    summary = folder / "training-manifest.json"
    summary.write_text(json.dumps({"schema_version": 1, "status": "running", "models": [stage]}))
    with pytest.raises(ValueError, match="completed staircase"):
        release.inventory_rows(inventory, summary, tmp_path)
    summary.write_text(json.dumps({"schema_version": 1, "status": "completed", "models": [stage]}))
    resolved = release.inventory_rows(inventory, summary, tmp_path)
    assert resolved[0]["file"] == "results/part10/stage/base.pt"
    assert resolved[0]["sha256"] == stage["checkpoint_sha256"]
    stage["target_count"] -= 1
    summary.write_text(json.dumps({"schema_version": 1, "status": "completed", "models": [stage]}))
    with pytest.raises(ValueError, match="differs from the planned arm"):
        release.inventory_rows(inventory, summary, tmp_path)
