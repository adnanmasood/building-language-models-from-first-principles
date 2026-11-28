from pathlib import Path

import pytest

from drm.part10_evaluation import estimate_benchmark_seconds, fixed_roster, same_benchmark_inputs


def test_benchmark_roster_and_pilot_extrapolation():
    counts = {"alpha": 1000, "beta": 600}
    roster = fixed_roster(counts, 256)
    assert tuple(map(len, roster.values())) == (256, 256)
    assert roster == fixed_roster(counts, 256)
    assert roster != fixed_roster(counts, 256, seed=43)
    assert len(set(roster["alpha"])) == 256
    assert roster["alpha"] == sorted(roster["alpha"])
    samples = {
        name: {"alpha": {"seconds": 1.6, "documents": 16},
               "beta": {"seconds": 3.2, "documents": 16}}
        for name in ("main", "reference")
    }
    assert estimate_benchmark_seconds(samples, counts) == pytest.approx(440)
    with pytest.raises(ValueError, match="two checkpoints"):
        estimate_benchmark_seconds({"main": samples["main"]}, counts)


def test_comparison_rejects_different_documents():
    main = {"tasks": {"alpha": {"documents": 256, "evaluated_inputs_sha256": "x"}}}
    ref = {"tasks": {"alpha": {"documents": 256, "evaluated_inputs_sha256": "y"}}}
    with pytest.raises(ValueError, match="queries differ"):
        same_benchmark_inputs(main, ref, ("alpha",))


def test_pinned_harness_scores_the_nonconsecutive_roster(monkeypatch):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("lm_eval")
    import torch
    from drm.part10_evaluation import HARNESS_VERSION, harness_case, load_pinned_tasks
    from drm.tokenizers.chars import CharTokenizer

    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    from check_harness_adapter import FixtureModel

    name = "drm_synthetic_eval"
    revision = "a" * 40

    def load_dataset(*, path, name, revision):
        assert (path, name, revision) == ("synthetic/local-check", None, "a" * 40)
        return datasets.DatasetDict({"test": datasets.Dataset.from_dict({
            "question": ["a", "c", "c", "a"],
            "choices": [["b", "d"], ["b", "d"], ["b", "d"], ["b", "d"]],
            "answer": [0, 1, 1, 0],
        })})

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    config = {"task": name, "dataset_path": "synthetic/local-check", "test_split": "test",
              "output_type": "multiple_choice", "doc_to_text": "question", "doc_to_target": "answer",
              "doc_to_choice": "choices",
              "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}]}
    pins = {"harness_version": HARNESS_VERSION, "task_sources_sha256": "fixture",
            "tasks": {name: {"dataset": config["dataset_path"], "config": None, "split": "test",
                             "revision": revision}}}
    loaded = load_pinned_tasks([config], "fixture", pins)
    tokenizer = CharTokenizer("abcd ")
    model = FixtureModel(tokenizer)
    model.context_length = 1024
    count = {name: 4}
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        first = harness_case(model, tokenizer, loaded, count, {name: [0, 2]}, bootstrap_iters=0)
        second = harness_case(model, tokenizer, loaded, count, {name: [1, 3]}, bootstrap_iters=0)
    finally:
        torch.set_num_threads(original_threads)
    assert first["tasks"][name]["documents"] == 2
    assert first["tasks"][name]["metrics"]["acc,none"] == 1.
    assert first["tasks"][name]["evaluated_inputs_sha256"] != second["tasks"][name]["evaluated_inputs_sha256"]
