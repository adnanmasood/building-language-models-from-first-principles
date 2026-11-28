"""Part 10 scoring with exact checkpoint and task identities."""

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time

import torch

from drm.data.shard import file_sha256
from drm.eval.contamination import audit_contamination, document_hash
from drm.eval.harness import CORE_TASKS, _task_sources_fingerprint, make_lm_eval_adapter
from drm.eval.memorization import evaluate_memorization
from drm.infer.decode_bench import benchmark_decode
from drm.infer.quantize import nvfp4_capability, quantize_int8
from drm.models.base import Sampler
from drm.models.gpt import GPT
from drm.models.gpt3_configs import get_config, parameter_counts
from drm.models.load_gpt2 import load_gpt2_state_dict
from drm.models.modern import staircase_configs
from drm.part08 import FixedStream, canonical_config, hellaswag_fields
from drm.part08_evaluation import evaluate_bpb
from drm.part09_training import FINEWEB_HELDOUT_SHA256, TRAIN_MANIFEST_SHA256
from drm.train.checkpoint import load_checkpoint

CONTEXT = 1024
SEED = 42
HARNESS_VERSION = "0.4.13"
PILOT_ROWS = 16
SUBSET_ROWS = 256
MAIN_NAME = "part08-500m"
REFERENCE_NAME = "published-gpt2"
MAIN_TARGETS = 500_039_680
MAIN_SHA256 = "4165f39f7075eea482a3c6cfdc26c2f18b6fbfc763be503d0170f33893ac37fa"
REFERENCE_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
HELLASWAG_SHA256 = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
HOLDOUT_PINS = {
    "fineweb": (FINEWEB_HELDOUT_SHA256, 970, 4_648_929, 1_000_085),
    "tinystories": ("d12c50ee49d60f30751e3093b29663c580eee0663abc3d62a5ba991b360ae2c5", 1278, 999_513, 244_254),
}


def canonical_digest(value):
    """Stable digest excluding any environment-specific JSON formatting."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verified_heldouts(part08_root):
    corpora = {}
    for name, (digest, count, raw_bytes, targets) in HOLDOUT_PINS.items():
        path = part08_root / "data/heldout" / name / "documents.jsonl"
        if file_sha256(path) != digest:
            raise ValueError(f"{name} differs from the frozen Part 8 held-out corpus")
        texts = [json.loads(line)["text"] for line in path.read_bytes().splitlines()]
        if len(texts) != count or sum(len(text.encode("utf-8")) for text in texts) != raw_bytes:
            raise ValueError(f"{name} held-out accounting differs")
        corpora[name] = {"texts": texts, "source_sha256": digest, "documents": count,
                         "source_bytes": raw_bytes, "targets": targets}
    return corpora


class ExactGPT2Tokenizer:
    """Adapt the training encoder's ordinary-text convention to DRM and lm-eval."""

    def __init__(self):
        import tiktoken

        self.encoding = tiktoken.get_encoding("gpt2")
        self.vocab_size, self.eot_id = self.encoding.n_vocab, self.encoding.eot_token
        if (self.vocab_size, self.eot_id) != (50_257, 50_256):
            raise ValueError("unexpected canonical GPT-2 token IDs")
        self.vocab = {index: self.encoding.decode_single_token_bytes(index) for index in range(self.vocab_size)}

    def encode(self, text):
        return self.encoding.encode_ordinary(text)

    def decode(self, ids):
        return self.encoding.decode_bytes(ids).decode("utf-8")


def verified_original(path, config, *, digest, step, targets, horizon, size=None):
    """Load a trusted training checkpoint only after matching its episode receipt."""
    if (size is not None and path.stat().st_size != size) or file_sha256(path) != digest:
        raise ValueError("trusted training checkpoint differs from receipt")
    state = load_checkpoint(path)
    expected_data = {"manifest_sha256": TRAIN_MANIFEST_SHA256, "cursor": targets, "epochs": 0}
    if (state["model_config"], state["step"], state["targets"], state["scheduler"]["horizon"],
            state["data_state"]) != (config.to_dict(), step, targets, horizon, expected_data):
        raise ValueError("checkpoint config, target count, or corpus identity differs from receipt")
    weights = state["model"]
    if any(value.dtype != torch.float32 for value in weights.values()):
        raise ValueError("expected the trained FP32 tensors and buffers")
    if config.tie_embeddings and not torch.equal(weights["token_embedding.weight"], weights["lm_head.weight"]):
        raise ValueError("trained tied weights disagree")
    model = GPT(config)
    model.load_state_dict(weights, strict=True)
    return model.eval()


def verify_main_model(part08_root):
    path = part08_root / "results/part08/training/checkpoints/milestone-step03815.pt"
    return verified_original(path, canonical_config(), digest=MAIN_SHA256, step=3815, targets=MAIN_TARGETS,
                             horizon=19_109, size=1_502_976_667)


def verify_reference_model(part08_root):
    from safetensors.torch import load_file

    path = part08_root / "data/references/gpt2/model.safetensors"
    if file_sha256(path) != REFERENCE_SHA256:
        raise ValueError("published GPT-2 differs from the pinned Part 8 file")
    state = load_file(path)
    if "wte.weight" in state:
        if any(not key.startswith(("wte.", "wpe.", "h.", "ln_f.")) for key in state):
            raise ValueError("published checkpoint has mixed key layouts")
        state = {"transformer." + key: value for key, value in state.items()}
    return load_gpt2_state_dict(state, canonical_config(1024))


def verify_staircase(path):
    manifest = json.loads(path.read_bytes())
    if (manifest.get("status"), manifest.get("study_id")) != (
            "completed", "part10-matched-staircase-v1"):
        raise ValueError("the complete matched Part 10 training manifest is required")
    base = get_config("drm-gpt-30m-fw")
    expected = staircase_configs(base, n_kv_heads=2)
    for row, (stage, config) in zip(manifest["models"], expected, strict=True):
        name = stage
        if (row["stage"], row["name"], row["model_config"], row["stop_updates"], row["target_count"]) != (
                stage, name, config.to_dict(), 382, 50_069_504):
            raise ValueError(f"staircase architecture or target budget differs for {name}")
        if any(row[key] != value for key, value in parameter_counts(config).items()):
            raise ValueError(f"staircase parameter count differs for {name}")
        if not (path.parent / row["checkpoint_path"]).resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("staircase checkpoint path leaves the recorded run directory")
        yield row, config


def heldout_measurements(model, corpora, tokenizer, device):
    results = {}
    for name, corpus in corpora.items():
        if len(corpus["texts"]) != corpus["documents"]:
            raise ValueError(f"{name} document count changed")
        result = evaluate_bpb(model, corpus["texts"], tokenizer.encoding, context=CONTEXT, device=device)
        if any(result[key] != corpus[key] for key in ("source_bytes", "documents", "targets")):
            raise ValueError(f"incomplete target coverage for {name}")
        result["source_sha256"] = corpus["source_sha256"]
        results[name] = result
    return results


def fixed_roster(counts, budget, *, seed=SEED):
    if budget <= 0 or any(count < 1 for count in counts.values()):
        raise ValueError("positive roster budget and nonempty tasks are required")
    return {task: sorted(random.Random(f"{seed}:{task}").sample(range(count), min(budget, count)))
            for task, count in counts.items()}


def estimate_benchmark_seconds(pilots, counts):
    if len(pilots) != 2 or not counts:
        raise ValueError("require a matched benchmark pilot for two checkpoints")
    total = 0.
    for model_pilots in pilots.values():
        if set(model_pilots) != set(counts):
            raise ValueError("benchmark pilot must cover every task for both checkpoints")
        for task, result in model_pilots.items():
            if not 0 < result["documents"] <= counts[task] or not 0 < result["seconds"] < math.inf:
                raise ValueError("invalid measured pilot")
            total += result["seconds"] / result["documents"] * counts[task]
    return total


def load_task_configs():
    import lm_eval
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    installed = importlib.metadata.version("lm-eval")
    if installed != HARNESS_VERSION:
        raise RuntimeError(f"expected lm-eval {HARNESS_VERSION}, installed {installed}")
    manager = TaskManager()
    configs = []
    for name in CORE_TASKS:
        entry = manager.task_index[name]
        config = load_yaml(entry.yaml_path, resolve_func=True)
        if config.get("task") != name or not config.get("dataset_path"):
            raise ValueError(f"task identity changed for {name}")
        configs.append(config)
    source_digest = _task_sources_fingerprint(Path(lm_eval.__file__).parent)
    return configs, source_digest


def task_pins(configs, source_digest):
    from huggingface_hub import HfApi

    api = HfApi()
    tasks = {}
    for config in configs:
        dataset = config["dataset_path"]
        revision = api.dataset_info(dataset).sha
        if not revision or len(revision) != 40:
            raise ValueError(f"{dataset} did not resolve to a dataset commit")
        tasks[config["task"]] = {"dataset": dataset, "revision": revision,
                                  "config": config.get("dataset_name"),
                                  "split": config.get("test_split") or config.get("validation_split")}
    return {"harness_version": HARNESS_VERSION, "task_sources_sha256": source_digest, "tasks": tasks}


def load_pinned_tasks(configs, source_digest, pins):
    from lm_eval.tasks import TaskManager

    if not (pins["harness_version"] == HARNESS_VERSION and pins["task_sources_sha256"] == source_digest):
        raise ValueError("installed harness no longer matches frozen benchmark plans")
    selected = []
    for config in configs:
        entry = pins["tasks"][config["task"]]
        if (entry["dataset"], entry["config"], entry["split"]) != (
                config["dataset_path"], config.get("dataset_name"),
                config.get("test_split") or config.get("validation_split")):
            raise ValueError("dataset, config or split differs from the frozen benchmark plan")
        selected.append({**config, "num_fewshot": 0,
                         "dataset_kwargs": {**(config.get("dataset_kwargs") or {}), "revision": entry["revision"]}})
    return TaskManager().load(selected)


def harness_case(model, tokenizer, task_dict, counts, roster=None, *, bootstrap_iters=1000):
    """Use the pinned harness for the task formats, metrics, and selected documents."""
    from lm_eval.evaluator import evaluate

    adapter = make_lm_eval_adapter(model, tokenizer, max_length=CONTEXT)
    started = time.perf_counter()
    result = evaluate(lm=adapter, task_dict=task_dict, samples=roster, log_samples=True,
                      bootstrap_iters=bootstrap_iters, confirm_run_unsafe_code=False)
    duration = time.perf_counter() - started
    summary = {}
    for name, samples in result["samples"].items():
        expected = counts[name] if roster is None else len(roster[name])
        if len(samples) != expected:
            raise ValueError(f"{name} harness scored {len(samples)}, expected {expected}")
        # Hash task inputs without carrying dataset text into the public artifacts.
        source_fields = ("doc", "doc_id", "target", "arguments", "doc_hash", "prompt_hash", "target_hash")
        sample_identity = [{key: row[key] for key in source_fields if key in row} for row in samples]
        metrics = {key: value for key, value in result["results"][name].items()
                   if isinstance(value, (int, float)) and math.isfinite(value)}
        if "acc,none" not in metrics:
            raise ValueError(f"expected accuracy from {name}")
        for key in ("acc", "acc_norm"):
            if key + ",none" in metrics and not math.isclose(
                    metrics[key + ",none"], sum(row[key] for row in samples) / expected, abs_tol=1e-12):
                raise ValueError(f"{name} aggregate does not match its per-item {key} scores")
        if roster is not None and [row["doc_id"] for row in samples] != roster[name]:
            raise ValueError(f"{name} returned a different document roster")
        summary[name] = {"documents": expected, "metrics": metrics,
                         "evaluated_inputs_sha256": canonical_digest(sample_identity)}
    if set(summary) != set(counts):
        raise ValueError("harness did not report all requested tasks")
    return {"tasks": summary, "seconds": duration}


def same_benchmark_inputs(main, reference, counts_default=CORE_TASKS):
    for name in counts_default:
        for key in ("documents", "evaluated_inputs_sha256"):
            if main["tasks"][name][key] != reference["tasks"][name][key]:
                raise ValueError(f"{name} queries differ across the compared models")


def decode_quantization(model, corpora, tokenizer, device):
    prompt = [tokenizer.eot_id] + tokenizer.encode("Once upon a time, the little fox noticed")
    options = {"new_tokens": 32, "warmup": 2, "repeats": 5}
    fp32_cache = benchmark_decode(model, prompt, **options, use_cache=True)
    fp32_recompute = benchmark_decode(model, prompt, **options, use_cache=False)
    if fp32_cache["runs"][0]["generated_ids"] != fp32_recompute["runs"][0]["generated_ids"]:
        raise ValueError("cached and full-context greedy decode disagree on the declared prompt")
    quantized, conversion = quantize_int8(model)
    int8_decode = benchmark_decode(quantized, prompt, **options, use_cache=True)
    texts = corpora["fineweb"]["texts"][:64]
    baseline = evaluate_bpb(model, texts, tokenizer.encoding, context=CONTEXT, device=device)
    compressed = evaluate_bpb(quantized, texts, tokenizer.encoding, context=CONTEXT, device=device)
    return {"fp32_cached": fp32_cache, "fp32_recompute": fp32_recompute, "int8_cached": int8_decode,
            "fp32_subset_fineweb": baseline, "int8_subset_fineweb": compressed,
            "subset_documents_sha256": canonical_digest([document_hash(text) for text in texts]),
            "int8_bpb_delta": compressed["bpb"] - baseline["bpb"], "int8": conversion,
            "nvfp4": nvfp4_capability(), "prompt_ids_sha256": canonical_digest(prompt)}


def training_prefix_documents(part08_root, tokenizer, *, count=512):
    manifest = part08_root / "data/train-full-horizon/manifest.json"
    if file_sha256(manifest) != TRAIN_MANIFEST_SHA256:
        raise ValueError("Part 8 training audit requires the exact original document index")
    stream = FixedStream(manifest, verify=True)
    texts = []
    for entry in stream.manifest["documents"]:
        index = manifest.parent / entry["file"]
        if file_sha256(index) != entry["sha256"]:
            raise ValueError("training document index differs from the manifest")
        for line in index.read_bytes().splitlines():
            row = json.loads(line)
            if row["start"] + row["tokens"] > MAIN_TARGETS:
                raise ValueError("requested audit document was not completely scored during training")
            tokens = stream.read(row["start"], row["tokens"] + 1).tolist()
            text = tokenizer.decode(tokens[:-1])
            if tokens[-1] != tokenizer.eot_id or row["sha256"] != document_hash(text):
                raise ValueError("training document recovery differs from raw UTF-8 identity")
            texts.append(text)
            if len(texts) == count:
                return texts
    raise ValueError("training document index does not contain the requested prefix")


def bounded_audit(model, part08_root, corpora, tokenizer):
    from pyarrow import parquet

    training = training_prefix_documents(part08_root, tokenizer)
    path = part08_root / "data/references/hellaswag/data/validation-00000-of-00001.parquet"
    if file_sha256(path) != HELLASWAG_SHA256:
        raise ValueError("HellaSwag audit requires the frozen Part 8 validation bytes")
    benchmark = parquet.read_table(path).to_pylist()
    evaluation = {}
    for name in corpora:
        evaluation.update({f"{name}-{i}": text for i, text in enumerate(corpora[name]["texts"][:64])})
    for i, row in enumerate(benchmark[:64]):
        context, choices, label = hellaswag_fields(row)
        evaluation[f"hellaswag-{i}"] = context + choices[label]
    overlap = audit_contamination(training, evaluation, n=13)
    probes = {}
    for name, texts in {"training_prefix": training, "fineweb_heldout": corpora["fineweb"]["texts"][:512]}.items():
        probe = evaluate_memorization(model, tokenizer, texts, count=24, prefix_chars=96,
                                     continuation_chars=64, max_new_tokens=32, seed=SEED)
        # Keep verifiable fingerprints and match lengths without disclosing raw probes.
        for record in probe["records"]:
            for field in ("prefix", "target", "generated"):
                record[f"{field}_sha256"] = document_hash(record.pop(field))
        probes[name] = probe
    return {"training_scope": "first 512 complete documents seen by the Part 8 checkpoint",
            "evaluation_scope": "first 64 frozen documents each from FineWeb-Edu, TinyStories, and formatted HellaSwag validation",
            "training_documents_sha256": canonical_digest([document_hash(text) for text in training]),
            "limitation": "screening of a fixed prefix and a small verbatim probe; no claim of corpus-wide or semantic disjointness",
            "contamination": overlap, "memorization": probes}


def prompt_panel(model, tokenizer, panel_path):
    prompts = json.loads(panel_path.read_bytes())["prompts"]
    outputs = []
    for row in prompts:
        input_ids = [tokenizer.eot_id] + tokenizer.encode(row["text"])
        result = dict(row)
        for mode, temperature in (("greedy", 0.), ("sampled", .8)):
            ids = model.generate_cached(input_ids, 64, Sampler(temperature=temperature, top_p=.95, seed=SEED))
            completion = ids[len(input_ids):]
            if tokenizer.eot_id in completion:
                completion = completion[:completion.index(tokenizer.eot_id)]
            result[mode] = {"token_ids": completion,
                            "text": tokenizer.encoding.decode_bytes(completion).decode("utf-8", errors="replace")}
        outputs.append(result)
    return {"prompt_panel_sha256": file_sha256(panel_path), "max_new_tokens": 64, "seed": SEED,
            "sampled_temperature": .8, "sampled_top_p": .95, "samples": outputs}
