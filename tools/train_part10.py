"""Pilot and run the six matched Part 10 architecture configurations."""
import argparse
from dataclasses import replace
import fcntl
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import tempfile

import torch

from drm.data.shard import file_sha256
from drm.models.gpt3_configs import get_config, parameter_counts
from drm.models.modern import staircase_configs
from drm.part08 import FixedStream, Part08GPT, attention_layout, optimizer_for
from drm.part08_training import Engine, restore_progress, save_progress, seed_all, tensor_comparison
from drm.part09_training import FINEWEB_HELDOUT_SHA256, Rung, verify_input_pins, verify_update_rows
from drm.train.checkpoint import capture_rng_state, load_checkpoint
from drm.train.target_budget import atomic_json
from train_part09 import append_row, read_json

ROOT = Path(__file__).resolve().parents[1]
STUDY = "part10-matched-staircase-v1"
UPDATES = 382
WARMUP = 40
EFFECTIVE_BATCH = 64
SEED = 42


def configure_execution():
    """One deterministic native SDPA route for all matched arms and resume."""
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    return {"revision": "deterministic-efficient-v2", "deterministic_algorithms": True,
            "sdpa_kernel": "EFFICIENT_ATTENTION", "cublas_workspace_config": ":4096:8"}


def plan():
    base = get_config("drm-gpt-30m-fw")
    for stage, config in staircase_configs(base, n_kv_heads=2):
        rung = Rung(stage, **parameter_counts(config), stop_updates=UPDATES,
                    warmup_updates=WARMUP, horizon_updates=UPDATES)
        yield rung, config


def preflight(args, stages):
    source_files = [*sorted((ROOT / "src/drm").rglob("*.py")),
                    ROOT / "tools/train_part09.py", Path(__file__).resolve()]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This study requires CUDA with native BF16")
    if shutil.disk_usage(args.output).free < 8_000_000_000:
        raise RuntimeError("The study directory needs 8 GB free for final and rolling checkpoints")
    execution_policy = configure_execution()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = verify_input_pins(args.train_manifest, args.heldout)
    stream = FixedStream(args.train_manifest)
    identity = {
        "execution_policy": execution_policy,
        "study_id": STUDY, "training_manifest_sha256": stream.fingerprint,
        "fineweb_heldout_sha256": FINEWEB_HELDOUT_SHA256, "seed": SEED,
        "source_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in source_files},
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                    "capability": list(torch.cuda.get_device_capability()), "tf32": False},
        "attention": "dense document-isolated SDPA", "precision": "bf16_autocast_fp32_parameters",
        "effective_batch": EFFECTIVE_BATCH, "microbatch": args.microbatch, "context": 2048,
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.1,
                      "matrix_parameters_only": True, "clip_grad_norm": 1.0, "fused": True},
        "stages": [{"rung": rung.as_record(), "config": config.to_dict(), "schedule": rung.schedule()}
                   for rung, config in stages],
    }
    path = args.output / "preflight.json"
    if path.exists() and read_json(path)["identity"] != identity:
        raise ValueError("Study identity differs. Use a separate output directory.")
    record = {"status": "passed", "identity": identity, "shards_verified": len(manifest["shards"]),
              "free_cuda_bytes": torch.cuda.mem_get_info()[0]}
    atomic_json(path, record)
    print(json.dumps({key: val for key, val in record.items() if key != "identity"}), flush=True)
    return identity, stream


def engine(stream, rung, config, identity):
    if configure_execution() != identity["execution_policy"]:
        raise ValueError("Execution policy differs from the sealed study")
    stream.cursor = 0
    seed_all(SEED)
    model = Part08GPT(config, backend="sdpa").cuda()
    if model.num_params() != rung.params_total:
        raise ValueError(f"{rung.name} parameter count mismatch")
    return Engine(model, optimizer_for(model, fused=True), stream,
                  microbatch=identity["microbatch"], effective_batch=EFFECTIVE_BATCH,
                  precision="bf16", backend="sdpa", schedule=rung.schedule())


def gpu_parity(run):
    """Check document isolation and relative RoPE positions on the CUDA route."""
    eot = run.stream.eot_id
    tokens = torch.tensor([[eot, 11, 24, eot, 9, 32]], device="cuda")
    layout = attention_layout(tokens, eot, "cuda", "sdpa")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = run.model(tokens, attn_mask=layout)
        changed = tokens.clone()
        changed[0, 1:3] = torch.tensor([13, 26], device="cuda")
        alternate = run.model(changed, attn_mask=layout)
        torch.testing.assert_close(logits[:, 3:], alternate[:, 3:], atol=0.005, rtol=0.005)
        same_suffix = run.model(tokens[:, 3:], attn_mask=attention_layout(tokens[:, 3:], eot, "cuda", "sdpa"))
        if run.model.config.position == "rope":
            torch.testing.assert_close(logits[:, 3:], same_suffix, atol=0.015, rtol=0.015)


def clean_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def pilot_stage(folder, stream, rung, config, identity):
    ledger = folder / "updates.jsonl"
    run = engine(stream, rung, config, identity)
    torch.cuda.reset_peak_memory_stats()
    gpu_parity(run)
    rows = []
    for index in range(5):
        row = run.update(index)
        append_row(ledger, row)
        rows.append(row)
    verify_update_rows(rows, rung, len(rows))
    pilot_id = {"purpose": "pilot_only", "study": identity, "stage": rung.name}
    save_progress(run, folder, step=5, identity=pilot_id, milestone=False)
    expected_row = run.update(5)
    expected = {key: value.detach().cpu().clone() for key, value in run.model.state_dict().items()}
    expected_optimizer = run.optimizer.state_dict()
    expected_rng = capture_rng_state()
    peak = torch.cuda.max_memory_allocated()
    del run
    clean_cuda()
    resumed = engine(stream, rung, config, identity)
    restored = restore_progress(resumed, folder, identity=pilot_id)
    if restored != 5:
        raise ValueError("Pilot resumed at a different update")
    actual = resumed.update(restored)
    verify_update_rows([*rows, actual], rung, 6)
    weights = tensor_comparison(expected, resumed.model.state_dict(), atol=1e-6, rtol=1e-5)
    optimizer = tensor_comparison(expected_optimizer, resumed.optimizer.state_dict(), atol=1e-8, rtol=1e-4)
    rng = tensor_comparison(expected_rng, capture_rng_state(), atol=0, rtol=0)
    passed = all(result["passed"] for result in (weights, optimizer, rng))
    if not passed or abs(expected_row["loss"] - actual["loss"]) > 1e-5:
        raise RuntimeError(f"{rung.name} failed the interruption/resume pilot")
    del resumed, expected_optimizer
    clean_cuda()
    median = statistics.median(row["update_seconds"] for row in rows[2:])
    return {"name": rung.name, "status": "passed", "peak_allocated_bytes": peak,
            "median_update_seconds": median, "estimated_active_seconds": median * UPDATES,
            "resume_weights": weights, "resume_optimizer": optimizer, "resume_rng": rng}


def pilot(output, stream, stages, identity):
    base = output / "pilot"
    base.mkdir(exist_ok=True)
    results = []
    for rung, config in stages:
        folder = Path(tempfile.mkdtemp(prefix=f"{rung.name}-", dir=base))
        row = pilot_stage(folder, stream, rung, config, identity)
        results.append(row)
        print(json.dumps({"stage": "pilot", **row}), flush=True)
    atomic_json(output / "pilot.json", {"status": "passed", "identity": identity, "stages": results,
                                       "estimated_active_seconds": sum(r["estimated_active_seconds"] for r in results)})


def final_row(output, folder, rung, config, stage_id):
    receipt = read_json(folder / "latest.json")
    checkpoint = folder / receipt["file"]
    ledger = folder / "updates.jsonl"
    if (receipt["step"] != UPDATES or receipt["targets"] != rung.target_count or not receipt["milestone"]
            or checkpoint.stat().st_size != receipt["bytes"] or file_sha256(checkpoint) != receipt["sha256"]
            or ledger.stat().st_size != receipt["ledger_bytes"] or file_sha256(ledger) != receipt["ledger_sha256"]):
        raise ValueError(f"{rung.name} final file or update-ledger mismatch")
    state = load_checkpoint(checkpoint)
    if (state["config"] != stage_id or state["model_config"] != config.to_dict()
            or state["step"] != UPDATES or state["targets"] != rung.target_count
            or state["data_state"] != {"manifest_sha256": stage_id["study"]["training_manifest_sha256"],
                                        "cursor": rung.target_count, "epochs": 0}
            or state["ledger_sha256"] != receipt["ledger_sha256"]
            or state["ledger_bytes"] != receipt["ledger_bytes"]
            or not all(torch.isfinite(tensor).all().item() for tensor in state["model"].values())):
        raise ValueError(f"{rung.name} final checkpoint state mismatch")
    measured = verify_update_rows([json.loads(line) for line in ledger.read_text().splitlines()], rung, UPDATES)
    return {"run_id": stage_id["run_id"], "stage": rung.name, **rung.as_record(), **measured,
            "model_config": config.to_dict(), "checkpoint_path": str(checkpoint.relative_to(output)),
            "checkpoint_sha256": receipt["sha256"], "checkpoint_bytes": receipt["bytes"],
            "ledger_sha256": receipt["ledger_sha256"],
            "targets_per_second": rung.target_count / measured["active_update_seconds"]}


def train_stage(output, stream, rung, config, identity, interrupted):
    folder = output / "staircase" / rung.name
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = {"purpose": "measured_matched_staircase", "study": identity, "stage": rung.name,
                "run_id": f"{STUDY}-{rung.name}"}
    latest = folder / "latest.json"
    if latest.exists() and read_json(latest)["step"] == UPDATES:
        return final_row(output, folder, rung, config, stage_id)
    run = engine(stream, rung, config, identity)
    ledger = folder / "updates.jsonl"
    if latest.exists():
        step = restore_progress(run, folder, identity=stage_id)
    else:
        if ledger.exists() and ledger.stat().st_size:
            raise ValueError("An uncheckpointed update ledger exists")
        ledger.touch()
        step = 0
        save_progress(run, folder, step=step, identity=stage_id, milestone=False)
    while step < UPDATES and not interrupted:
        row = run.update(step)
        append_row(ledger, row)
        step += 1
        if step == UPDATES or step % 50 == 0 or interrupted:
            save_progress(run, folder, step=step, identity=stage_id, milestone=step == UPDATES)
        if step == UPDATES or step % 10 == 0 or interrupted:
            heartbeat = {"stage": rung.name, "step": step, "planned_steps": UPDATES,
                         "targets": row["committed_candidate_targets"], "loss": row["loss"],
                         "update_seconds": row["update_seconds"]}
            atomic_json(output / "heartbeat.json", heartbeat)
            print(json.dumps(heartbeat), flush=True)
    if interrupted:
        if read_json(latest)["step"] != step:
            save_progress(run, folder, step=step, identity=stage_id, milestone=False)
        raise SystemExit(128 + interrupted[0])
    del run
    clean_cuda()
    result = final_row(output, folder, rung, config, stage_id)
    atomic_json(folder / "result.json", result)
    return result


def train(output, stream, stages, identity):
    report = read_json(output / "pilot.json")
    expected = [rung.name for rung, _ in stages]
    if (report["status"] != "passed" or report["identity"] != identity
            or [row["name"] for row in report["stages"]] != expected
            or any(row["status"] != "passed" for row in report["stages"])):
        raise ValueError("A complete matching six-stage pilot is required")
    interrupted = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _: interrupted.append(number))
    models = [train_stage(output, stream, rung, config, identity, interrupted) for rung, config in stages]
    record = {"schema_version": 1, "status": "completed", "study_id": STUDY, "identity": identity,
              "new_training_targets": sum(row["target_count"] for row in models), "models": models}
    atomic_json(output / "training-manifest.json", record)
    print(json.dumps({"status": "completed", "models": len(models),
                      "new_training_targets": record["new_training_targets"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "preflight", "pilot", "train"))
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/part10/capstone-v2")
    parser.add_argument("--microbatch", type=int, choices=(2, 4, 8, 16), default=4)
    args = parser.parse_args()
    stages = list(plan())
    if args.mode == "plan":
        print(json.dumps([{"rung": rung.as_record(), "model": config.to_dict(), "schedule": rung.schedule()}
                          for rung, config in stages], indent=2))
        return
    if args.train_manifest is None or args.heldout is None:
        parser.error("GPU modes require --train-manifest and --heldout")
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT / "results/part10") or args.output == ROOT / "results/part10":
        parser.error("Choose an isolated results/part10 subdirectory")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity, stream = preflight(args, stages)
        if args.mode == "pilot":
            pilot(args.output, stream, stages, identity)
        elif args.mode == "train":
            train(args.output, stream, stages, identity)


if __name__ == "__main__":
    main()
