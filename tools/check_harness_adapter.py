"""Exercise the actual installed lm-eval framework using a local synthetic task.

This verifies adapter plumbing and output provenance, not language-model quality.
No benchmark dataset is downloaded. Run from the repository root.
"""
from pathlib import Path
import json
import torch
from torch import nn
from datasets import Dataset, DatasetDict
from lm_eval.api.task import ConfigurableTask
from drm.eval.harness import evaluate
from drm.provenance import RunRecord, write_json
from drm.tokenizers.chars import CharTokenizer


class LocalTask(ConfigurableTask):
    def download(self, dataset_kwargs=None, **kwargs):
        self.dataset = DatasetDict({"test": Dataset.from_dict({
            "question": ["a", "c"], "choices": [["b", "d"], ["b", "d"]], "answer": [0, 1]})})


class FixtureModel(nn.Module):
    context_length = 16

    def __init__(self, tokenizer):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.tokenizer = tokenizer

    def forward(self, tokens):
        # This deliberately hand-coded fixture predicts a space, then b after a
        # or d after c. Its known answer checks multiple-choice scoring end to end.
        logits = torch.full((*tokens.shape, self.tokenizer.vocab_size), -10.) + self.anchor
        for batch in range(tokens.shape[0]):
            for time in range(tokens.shape[1]):
                answer = self.tokenizer.char_to_id[" "]
                if int(tokens[batch, time]) == answer and time:
                    previous = int(tokens[batch, time - 1])
                    answer = self.tokenizer.char_to_id["b" if previous == self.tokenizer.char_to_id["a"] else "d"]
                logits[batch, time, answer] = 10.
        return logits


def main():
    torch.set_num_threads(1)
    task = LocalTask(config={"task": "drm_local_adapter_check", "dataset_path": "local-fixture",
        "test_split": "test", "output_type": "multiple_choice", "doc_to_text": "question",
        "doc_to_target": "answer", "doc_to_choice": "choices", "num_fewshot": 0,
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
        "metadata": {"version": 1}})
    tokenizer = CharTokenizer("abcd ")
    run = RunRecord(Path.cwd(), 10, "fidelity", {"protocol": "local synthetic lm-eval adapter integration",
        "seed": 42, "expected_harness_version": "0.4.13", "trained_model": False,
        "quality_benchmark": False})
    result = evaluate(FixtureModel(tokenizer), tokenizer, tasks=[task], bootstrap_iters=0,
        expected_harness_version="0.4.13", output_path=run.directory / "harness.json")
    accuracy = result["results"]["drm_local_adapter_check"]["acc,none"]
    passed = (accuracy == 1.0 and len(result["samples"]["drm_local_adapter_check"]) == 2
              and not result["drm_protocol"]["is_full_core_benchmark"])
    metrics = run.finish({"passed": passed, "fixture_accuracy": accuracy,
        "fixture_samples": 2, "scope": "integration only; hand-coded synthetic model and task",
        "quality_benchmark": False, "drm_protocol": result["drm_protocol"],
        "raw_results": str((run.directory / "harness.json").relative_to(Path.cwd()))})
    write_json("results/fidelity/harness-integration.json", metrics)
    print(json.dumps({"run_id": run.run_id, "passed": passed, "quality_benchmark": False}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
