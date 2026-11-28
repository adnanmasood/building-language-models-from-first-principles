"""An actual local lm-eval task verifies integration without downloading data."""
import json
import pytest
import torch
from torch import nn
from drm.eval.harness import evaluate
from drm.tokenizers.chars import CharTokenizer


@pytest.mark.fidelity
def test_local_multiple_choice_through_actual_harness(tmp_path):
    pytest.importorskip("lm_eval")
    datasets = pytest.importorskip("datasets")
    from lm_eval.api.task import ConfigurableTask
    class LocalTask(ConfigurableTask):
        def download(self, dataset_kwargs=None, **kwargs):
            self.dataset = datasets.DatasetDict({"test": datasets.Dataset.from_dict({
                "question": ["a", "c"], "choices": [["b", "d"], ["b", "d"]], "answer": [0, 1]})})
    task = LocalTask(config={"task": "drm_local_adapter_check", "dataset_path": "local-fixture",
        "test_split": "test", "output_type": "multiple_choice", "doc_to_text": "question",
        "doc_to_target": "answer", "doc_to_choice": "choices", "num_fewshot": 0,
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
        "metadata": {"version": 1}})
    tokenizer = CharTokenizer("abcd ")
    class FixtureModel(nn.Module):
        context_length = 16
        def __init__(self):
            super().__init__(); self.anchor = nn.Parameter(torch.zeros(()))
        def forward(self, tokens):
            logits = torch.full((*tokens.shape, tokenizer.vocab_size), -10.) + self.anchor
            for batch in range(tokens.shape[0]):
                for time in range(tokens.shape[1]):
                    answer = tokenizer.char_to_id[" "]
                    if int(tokens[batch, time]) == tokenizer.char_to_id[" "] and time:
                        answer = tokenizer.char_to_id["b" if int(tokens[batch, time - 1]) == tokenizer.char_to_id["a"] else "d"]
                    logits[batch, time, answer] = 10.
            return logits
    output = tmp_path / "integration.json"
    result = evaluate(FixtureModel(), tokenizer, tasks=[task], bootstrap_iters=0, output_path=output)
    assert result["results"]["drm_local_adapter_check"]["acc,none"] == 1
    saved = json.loads(output.read_text())
    assert saved["drm_protocol"]["tasks"] == ["drm_local_adapter_check"]
    assert not saved["drm_protocol"]["is_full_core_benchmark"]
    assert len(saved["samples"]["drm_local_adapter_check"]) == 2
    assert saved["drm_protocol"]["tokenizer_sha256"]
