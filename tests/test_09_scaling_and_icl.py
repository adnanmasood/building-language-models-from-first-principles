import json
import math
import re
import numpy as np
import pytest
import torch
from torch import nn
from drm.models.gpt import GPT, GPTConfig
from drm.models.modern import modern_config
from drm.models.gpt3_configs import parameter_counts, ladder_manifest, FLAGSHIP_NAME
from drm.eval.scaling import fit_scaling, bootstrap_scaling, leave_one_out, write_prediction, record_flagship_start
from drm.eval.icl_score import icl_score
from drm.eval.fewshot import Example, arithmetic_examples, format_prompt, evaluate_fewshot

pytestmark = pytest.mark.unit


def test_exact_parameter_formula_includes_embeddings_and_biases():
    configs = [GPTConfig(vocab_size=31, d_model=24, n_heads=3, n_layers=2),
               GPTConfig(vocab_size=31, d_model=24, n_heads=3, n_layers=2, use_mlp=False),
               modern_config(31, d_model=24, n_heads=3, n_layers=2, n_kv_heads=1, qk_norm=True),
               GPTConfig(vocab_size=31, d_model=24, n_heads=3, n_layers=2, tie_embeddings=False,
                         prenorm=False, norm="none", position="none", bias=False)]
    for config in configs:
        model = GPT(config)
        assert parameter_counts(config) == {"params_total": model.num_params(),
                                            "params_nonembed": model.num_params(False)}


def test_ladder_protocol_and_budgets_are_consistent():
    records = ladder_manifest()
    assert len(records) == 7 and records[-1]["model"] == FLAGSHIP_NAME
    counts = [x["params_total"] for x in records]
    assert counts == sorted(counts)
    for record in records:
        assert record["config"]["context_length"] == 2048
        assert record["config"]["vocab_size"] == 50257
        assert record["target_tokens"] == 20 * record["params_total"]
        assert record["attention_pattern"] == "dense_causal"


def test_scaling_recovers_known_parameters_and_leave_one_out():
    counts = np.array([10, 18, 30, 46, 77, 125]) * 1e6
    losses = 1.7 + 50 / counts ** 0.2
    fit = fit_scaling(counts, losses)
    assert fit.E == pytest.approx(1.7, rel=0.01)
    assert fit.A == pytest.approx(50, rel=0.01)
    assert fit.alpha == pytest.approx(0.2, rel=0.01)
    assert max(abs(x["error"]) for x in leave_one_out(counts, losses)) < 1e-6


def test_bootstrap_is_reproducible_and_identifies_its_assumptions():
    counts = np.array([10, 18, 30, 46, 77, 125]) * 1e6
    losses = 1.7 + 50 / counts ** 0.2 + np.array([0.01, -0.01, 0.003, -0.006, 0.01, -0.01])
    a = bootstrap_scaling(counts, losses, 350_000_000, n_boot=20, seed=9)
    b = bootstrap_scaling(counts, losses, 350_000_000, n_boot=20, seed=9)
    assert a == b
    assert a["interval"][0] <= a["interval"][1]
    assert "conditional" in a["interpretation"]


@pytest.mark.parametrize("counts,losses", [([1, 2, 3], [4, 3, 2]),
    ([10, 10, 10, 10], [4, 3, 2, 1]), ([10, 11, 12, 13], [4, 3, 2, 1]),
    ([1, 2, 3, 4], [2, 2, 2, 2]), ([1, 2, 3, 4], [2, 1, float("nan"), 0.5])])
def test_scaling_rejects_unidentified_or_invalid_data(counts, losses):
    with pytest.raises(ValueError):
        fit_scaling(counts, losses)


def test_forecast_is_immutable_and_must_precede_start(tmp_path):
    forecast, started = tmp_path / "prediction.json", tmp_path / "started.json"
    write_prediction(forecast, {"predicted_loss": 2.5}, started)
    original = forecast.read_bytes()
    with pytest.raises(FileExistsError):
        write_prediction(forecast, {"predicted_loss": 1.0}, started)
    assert forecast.read_bytes() == original
    with pytest.raises(RuntimeError, match="commit"):
        record_flagship_start(started, forecast, "test-only")
    assert not started.exists()
    record = record_flagship_start(started, forecast, "test-only", require_git_commit=False)
    assert record["prediction_sha256"] and json.loads(started.read_text())["run_id"] == "test-only"
    with pytest.raises(RuntimeError, match="already started"):
        write_prediction(tmp_path / "late.json", {"predicted_loss": 1.0}, started)


def test_icl_scores_only_real_contiguous_documents():
    class Uniform(nn.Module):
        context_length = 128
        def __init__(self):
            super().__init__(); self.weight = nn.Parameter(torch.zeros(())); self.lengths = []
        def forward(self, tokens):
            self.lengths.append(tokens.shape[1])
            return torch.zeros(*tokens.shape, 7) + self.weight
    model = Uniform()
    report = icl_score(model, [[1] * 700, [2] * 30])
    assert report["documents_scored"] == 1 and report["documents_skipped"] == 1
    assert model.lengths == [50, 128]
    assert report["records"][0]["early_loss"] == pytest.approx(math.log(7))
    assert report["mean_late_minus_early_nats"] == 0 and model.training
    with pytest.raises(ValueError, match="no eligible"):
        icl_score(model, [[1] * 50])
    with pytest.raises(ValueError, match="boundary"):
        icl_score(model, [[0] + [1] * 700])


def test_fewshot_format_disjointness_and_known_generation_protocol():
    examples = arithmetic_examples(8, seed=17)
    assert examples == arithmetic_examples(8, seed=17)
    support, queries = examples[:5], examples[5:]
    class Tokenizer:
        eot_id = 0
        def encode(self, text): return [ord(x) for x in text]
        def decode(self, ids): return "".join(chr(x) for x in ids if x)
    class Calculator:
        context_length = 2048
        def generate(self, ids, max_new_tokens, sampler):
            text = Tokenizer().decode(ids)
            a, b = map(int, re.findall(r"Question: (\d+) \+ (\d+)", text)[-1])
            return ids + Tokenizer().encode(str(a + b) + "\n")
    report = evaluate_fewshot(Calculator(), Tokenizer(), queries, support)
    assert [x["accuracy"] for x in report["results"]] == [1, 1, 1]
    assert [x["shots"] for x in report["results"]] == [0, 1, 5]
    with pytest.raises(ValueError, match="overlaps"):
        format_prompt(support[0], support)
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_fewshot(Calculator(), Tokenizer(), queries + support[:1], support)
