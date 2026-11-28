import math

import pytest
import torch

from drm.part09_evaluation import (
    contiguous_positions, exploratory_forecast, hellaswag_windows,
    score_hellaswag, select_hellaswag,
)


pytestmark = pytest.mark.unit


class NextInCycle(torch.nn.Module):
    context_length = 512

    def forward(self, tokens):
        expectations = (tokens % 6 + 1).unsqueeze(-1)
        return torch.zeros((*tokens.shape, 7), device=tokens.device).scatter_(-1, expectations, 3)


def test_position_scores_real_shifted_targets_on_one_document_cohort():
    complete = list(range(1, 7)) * 100
    changed = complete.copy()
    changed[499] = 1
    result = contiguous_positions(NextInCycle(), [complete, changed, [1] * 599], eot_id=0, device="cpu")
    correct_loss = math.log(1 + 6 * math.exp(-3))
    assert result["documents_scored"] == 2
    assert result["documents_skipped"] == 1
    assert result["position_50_mean_nats"] == pytest.approx(correct_loss)
    assert result["position_500_mean_nats"] == pytest.approx(correct_loss + 1.5)
    assert result["mean_late_minus_early_nats"] == pytest.approx(1.5)
    assert result["curve_mean_nats"][499] == result["position_500_mean_nats"]
    with pytest.raises(ValueError, match="embedded boundary"):
        contiguous_positions(NextInCycle(), [[0] * 600], eot_id=0, device="cpu")


class AsciiTokenizer:
    eot_token = 0

    @staticmethod
    def encode_ordinary(text):
        return list(text.encode("ascii"))


class Uniform(torch.nn.Module):
    def forward(self, tokens):
        return torch.zeros((*tokens.shape, 128), device=tokens.device)


def test_hellaswag_uses_nested_disjoint_demonstrations_and_scores_only_endings():
    rows = [
        {"ctx_a": f"person {index}", "ctx_b": "acts", "activity_label": "scene",
         "endings": ["runs", "rests", "walks", "works"], "label": index % 4, "source_id": f"row-{index}"}
        for index in range(12)
    ]
    panel = select_hellaswag(rows, queries=3)
    assert panel == select_hellaswag(rows, queries=3)
    assert set(panel["query_indices"]).isdisjoint(panel["demonstration_indices"])
    assert len(panel["demonstration_indices"]) == 5
    windows = list(hellaswag_windows(rows, panel, AsciiTokenizer()))
    assert len(windows) == 9
    for _, _, _, endings, inputs in windows:
        assert [bytes(labels[first:]).decode() for _, labels, first in inputs] == endings
    prompts = [bytes(inputs[0][0][:inputs[0][2] + 1]).decode() for *_, inputs in windows[:3]]
    assert prompts[0].count("\n\n") == 0
    assert prompts[1].count("\n\n") == 1
    assert prompts[2].count("\n\n") == 5
    assert prompts[2].startswith(prompts[1].split("\n\n")[0] + "\n\n")
    for text, index in zip(prompts[2].split("\n\n")[:-1], panel["demonstration_indices"], strict=True):
        assert text.endswith(rows[index]["endings"][rows[index]["label"]])
    score = score_hellaswag(Uniform(), windows, device="cpu")
    assert score["chance_accuracy"] == .25
    assert [row["shots"] for row in score["conditions"]] == [0, 1, 5]
    assert all(row["raw_delta_from_zero_shot"] == 0 for row in score["conditions"])
    assert all(row["character_normalized_paired_95_interval"] == [0, 0] for row in score["conditions"])
    with pytest.raises(ValueError, match="intact prompt budget"):
        list(hellaswag_windows(rows, panel, AsciiTokenizer(), context_limit=50))


def test_short_study_forecast_checks_shared_denominator_and_disables_flagship_authority():
    rows = []
    for number in [10, 18, 30, 46, 77, 125]:
        n = number * 1_000_000
        rows.append({"name": str(number), "params_total": n, "target_count": round(n * .8),
                     "run_id": "test", "checkpoint_sha256": "test",
                     "heldout": {"fineweb": {"source_sha256": "fixture", "targets": 100,
                                             "source_bytes": 400, "context": 1024, "stride": 512,
                                             "nll_nats": 100 * (1.7 + 50 / n**.2)}}})
    report = exploratory_forecast(rows, bootstrap_draws=20)
    assert report["status"] == "exploratory_fit"
    assert report["predicted_loss"] == pytest.approx(1.7 + 50 / report["target_params_total"]**.2)
    assert report["publication_eligible_for_flagship"] is False
    assert report["target_is_unobserved"] is True
    assert report["bootstrap"]["bootstrap_successes"] == 20
    assert len(report["leave_one_out"]) == 6
    rows[0]["heldout"]["fineweb"]["source_bytes"] += 1
    with pytest.raises(ValueError, match="identical held-out"):
        exploratory_forecast(rows)
