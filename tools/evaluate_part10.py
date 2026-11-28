"""Run the matched Part 10 evaluation in restartable, independently checked stages."""

import argparse
import fcntl
import gc
import importlib.metadata
import json
from pathlib import Path
import random
import time

import torch

from drm.data.shard import file_sha256
from drm.part10_evaluation import (
    CONTEXT, MAIN_NAME, MAIN_SHA256, MAIN_TARGETS, PILOT_ROWS, REFERENCE_NAME,
    REFERENCE_SHA256, SEED, SUBSET_ROWS, ExactGPT2Tokenizer, bounded_audit,
    canonical_digest, decode_quantization, estimate_benchmark_seconds, fixed_roster,
    harness_case, heldout_measurements, load_pinned_tasks, load_task_configs,
    prompt_panel, same_benchmark_inputs, task_pins, verified_heldouts,
    verified_original, verify_main_model, verify_reference_model, verify_staircase,
)
from drm.train.target_budget import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_bytes())


def memo(output, name, identity, compute):
    path = output / (name + ".json")
    if path.exists():
        saved = read_json(path)
        if saved["identity"] != identity or saved["result_sha256"] != canonical_digest(saved["result"]):
            raise ValueError(f"cached {name} does not match the experiment identity")
        return saved["result"]
    result = compute()
    atomic_json(path, {"identity": identity, "result": result, "result_sha256": canonical_digest(result)})
    return result


def release_cuda(device):
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def pilot_checkpoints(args, task_dict, counts, identity, tokenizer, loaders):
    pilot_roster = fixed_roster(counts, PILOT_ROWS, seed=SEED + 1)
    pilots = {}
    for name, load in loaders.items():
        model = load().to(args.device)
        pilot_rows = {}
        for task in counts:
            tasks = {**task_dict, "tasks": {task: task_dict["tasks"][task]}}
            measured = harness_case(model, tokenizer, tasks, {task: counts[task]},
                                    {task: pilot_roster[task]}, bootstrap_iters=0)
            pilot_rows[task] = {**measured["tasks"][task], "seconds": measured["seconds"]}
        pilots[name] = pilot_rows
        del model
        release_cuda(args.device)
    for task in counts:
        if len({pilots[name][task]["evaluated_inputs_sha256"] for name in loaders}) != 1:
            raise ValueError(f"benchmark pilot inputs differ for {task}")
    estimated = estimate_benchmark_seconds(pilots, counts)
    return {"model_pilots": pilots, "pilot_roster": pilot_roster, "mode": "full" if
            estimated <= args.pilot_budget_seconds else "subset", "estimated_full_seconds": estimated,
            "budget_seconds": args.pilot_budget_seconds, "identity_sha256": canonical_digest(identity)}


def measurements(args):
    configs, task_digest = load_task_configs()
    pins_path = args.output / "task-pins.json"
    if pins_path.exists():
        pins = read_json(pins_path)
    else:
        pins = task_pins(configs, task_digest)
        atomic_json(pins_path, pins)
    task_dict = load_pinned_tasks(configs, task_digest, pins)
    task_counts = {name: len(task.eval_docs) for name, task in task_dict["tasks"].items()}
    if args.pins_only:
        print(json.dumps({"status": "pinned", "tasks": task_counts,
                          "pins_sha256": file_sha256(pins_path)}), flush=True)
        return
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = ExactGPT2Tokenizer()
    corpora = verified_heldouts(args.part08_root)
    panel_hash = file_sha256(args.prompt_panel)
    loaders = {
        MAIN_NAME: lambda: verify_main_model(args.part08_root),
        REFERENCE_NAME: lambda: verify_reference_model(args.part08_root),
    }
    identity = {
        "task_pins_sha256": file_sha256(pins_path), "task_counts": task_counts, "seed": SEED,
        "checkpoint_sha256": {MAIN_NAME: MAIN_SHA256, REFERENCE_NAME: REFERENCE_SHA256},
        "heldout_sha256": {name: row["source_sha256"] for name, row in corpora.items()},
        "harness_pilot_budget_seconds": args.pilot_budget_seconds, "scoring_context": CONTEXT,
        "precision": "FP32 forward; TF32 disabled; held-out BPB log loss FP64",
        "prompt_panel_sha256": panel_hash,
        "source_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in [
            Path(__file__).resolve(), ROOT / "src/drm/part10_evaluation.py",
            ROOT / "src/drm/eval/harness.py", ROOT / "src/drm/part08_evaluation.py",
            ROOT / "src/drm/models/gpt.py", ROOT / "src/drm/models/attention.py",
            ROOT / "src/drm/infer/quantize.py", ROOT / "src/drm/infer/decode_bench.py",
        ]},
        "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "device": torch.device(args.device).type,
                    "accelerator": torch.cuda.get_device_name(args.device) if
                    torch.device(args.device).type == "cuda" else None,
                    "tiktoken": importlib.metadata.version("tiktoken"),
                    "datasets": importlib.metadata.version("datasets")},
    }
    pilot = memo(args.output, "pilot", identity,
                 lambda: pilot_checkpoints(args, task_dict, task_counts, identity, tokenizer, loaders))
    print(json.dumps({"status": "benchmark_pilot_passed", "mode": pilot["mode"],
                      "estimated_full_seconds": pilot["estimated_full_seconds"]}), flush=True)
    roster = None if pilot["mode"] == "full" else fixed_roster(task_counts, SUBSET_ROWS)
    case_identity = {**identity, "harness_scope": pilot["mode"], "harness_roster": roster}

    def measure_case(name, load):
        model = load().to(args.device)
        print(json.dumps({"status": "checkpoint_verified", "model": name,
                          "params_total": model.num_params()}), flush=True)
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        row = {"name": name, "params_total": model.num_params(),
               "target_count": MAIN_TARGETS if name == MAIN_NAME else None,
               "checkpoint_sha256": identity["checkpoint_sha256"][name]}
        row["heldout"] = memo(folder, "heldout", case_identity,
                              lambda: heldout_measurements(model, corpora, tokenizer, args.device))
        row["benchmark"] = memo(folder, "benchmark", case_identity,
                                lambda: harness_case(model, tokenizer, task_dict, task_counts, roster))
        row["prompt_panel"] = memo(folder, "prompt-panel", case_identity,
                                   lambda: prompt_panel(model, tokenizer, args.prompt_panel))
        if name == MAIN_NAME:
            row["decode_quantization"] = memo(folder, "decode-quantization", case_identity,
                                              lambda: decode_quantization(model, corpora, tokenizer, args.device))
            row["audit"] = memo(folder, "bounded-audit", case_identity,
                                lambda: bounded_audit(model, args.part08_root, corpora, tokenizer))
        del model
        release_cuda(args.device)
        return row

    cases = [measure_case(name, load) for name, load in loaders.items()]
    same_benchmark_inputs(cases[0]["benchmark"], cases[1]["benchmark"])
    common = {"schema_version": 1, "identity": identity, "benchmark_task_pins": pins,
              "benchmark_pilot": pilot, "benchmark_roster": roster, "models": cases}
    atomic_json(args.output / "main-evaluation.json", {**common, "status": "main_evaluation_complete"})
    if args.training_manifest is None:
        print(json.dumps({"status": "main_evaluation_complete",
                          "sha256": file_sha256(args.output / "main-evaluation.json")}), flush=True)
        return
    manifest = args.training_manifest
    manifest_hash = file_sha256(manifest)
    rows = []
    for model_row, config in verify_staircase(manifest):
        stage = model_row["stage"]
        print(json.dumps({"status": "evaluating_staircase", "stage": stage}), flush=True)

        def score_variant():
            original = verified_original(manifest.parent / model_row["checkpoint_path"], config,
                                         digest=model_row["checkpoint_sha256"],
                                         step=model_row["stop_updates"], targets=model_row["target_count"],
                                         horizon=model_row["stop_updates"], size=model_row["checkpoint_bytes"])
            started = time.perf_counter()
            measured = heldout_measurements(original.to(args.device), corpora, tokenizer, args.device)
            return {"heldout": measured, "seconds": time.perf_counter() - started}

        variant_identity = {**identity, "checkpoint_sha256": model_row["checkpoint_sha256"],
                            "training_manifest_sha256": manifest_hash}
        result = memo(args.output, f"staircase-{stage}", variant_identity, score_variant)
        rows.append({key: model_row[key] for key in ("stage", "run_id", "params_total", "params_nonembed",
                                                    "target_count", "checkpoint_sha256")} | result)
        release_cuda(args.device)
    final = {**common, "status": "complete", "training_manifest_sha256": manifest_hash, "staircase": rows}
    atomic_json(args.output / "evaluation.json", final)
    print(json.dumps({"status": "complete", "evaluation_sha256": file_sha256(args.output / "evaluation.json"),
                      "benchmark_scope": pilot["mode"], "models": len(cases), "staircase_arms": len(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part08-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/part10/capstone/evaluation"))
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument("--prompt-panel", type=Path, default=ROOT / "heldout/prompt_panel.json")
    parser.add_argument("--pilot-budget-seconds", type=float, default=5400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pins-only", action="store_true")
    args = parser.parse_args()
    if args.pilot_budget_seconds <= 0:
        parser.error("--pilot-budget-seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        measurements(args)


if __name__ == "__main__":
    main()
