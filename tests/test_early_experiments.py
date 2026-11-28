from pathlib import Path
import json
import pytest
from drm.episodes.early import run_early

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("part", [1, 2, 3, 4])
def test_early_smoke_produces_real_evidence_and_figures(tmp_path, part):
    config = {"tier": "smoke", "seed": 42,
              "training": {"steps": 2, "batch_size": 2, "context_length": 8, "log_every": 10},
              "contexts": [1, 3], "sample_tokens": 2, "name_samples": 12,
              "shannon_positions": 30, "tensor_steps": 5, "memory_steps": 2,
              "memory_gaps": [2, 4], "memory_batch_size": 4,
              "throughput_lengths": [4, 8], "throughput_repetitions": 1}
    result = run_early(part, config, tmp_path)
    assert result["part"] == part and result["tier"] == "smoke"
    assert not result["corpus"]["publication_eligible"]
    assert result["models"]
    for row in result["models"]:
        assert row["tokens_seen"] > 0 and row["training_seconds"] >= 0
        assert row["evaluation"]["bytes_scored"] == result["corpus"]["validation_bytes"]
        assert Path(row["checkpoint"]).is_file() and Path(row["tokenizer"]).is_file()
    for path in result["figures"]:
        assert Path(path).stat().st_size > 1000
        assert Path(path).with_suffix(".svg").is_file()
    assert (tmp_path / "results" / f"part{part:02d}" / "latest-smoke.json").is_file()
    if part == 1:
        assert result["normalization_max_error"] < 1e-9
        assert all(row["human_trials"] == 0 for row in result["shannon"])
        audit = json.loads(Path(result["name_memorization"]["sample_archive"]).read_text())
        assert len(audit["samples"]) == config["name_samples"]
        assert [row["text"] for row in audit["samples"]] == result["name_memorization"]["examples"]
        counts = json.loads(Path(result["names_count_artifact"]).read_text())
        example = counts["normalization_example"]
        for count, probability in zip(example["counts"], example["probabilities"]):
            assert probability == pytest.approx((count + example["k"]) / example["denominator"])
        assert all(row["checkpoint_storage_bytes"] == Path(row["checkpoint"]).stat().st_size for row in result["models"])
    elif part == 2:
        assert result["gradient_proof"]["torch_max_abs_error"] < 1e-7
        assert result["gradient_proof"]["finite_difference_max_abs_error"] < 1e-6
        assert len(result["training_history"]) == 2
    elif part == 3:
        assert len(json.loads((tmp_path / "heldout" / "prompt_panel.json").read_text())["prompts"]) == 20
    elif part == 4:
        assert result["memory_gap"]["matched_parameter_relative_difference"] < .02
        assert all(row["training_steps"] == 2 for row in result["memory_gap"]["results"])


def test_lesson_refuses_to_substitute_smoke_corpus(tmp_path):
    with pytest.raises(ValueError, match="explicit prepared"):
        run_early(1, {"tier": "lesson"}, tmp_path)
