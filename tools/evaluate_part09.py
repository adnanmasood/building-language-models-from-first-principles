"""Capture matched Part 9 evaluations and seal a separate exploratory forecast."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import tiktoken
import torch

from drm.data.shard import file_sha256
from drm.models.gpt import GPT
from drm.part08_evaluation import evaluate_bpb
from drm.part09_evaluation import (
    CONTEXT, QUERY_COUNT, contiguous_positions, exploratory_forecast,
    hellaswag_windows, score_hellaswag, select_hellaswag,
)
from drm.part09_training import (
    ANCHOR_RECEIPT, FINEWEB_HELDOUT_SHA256, STUDY_ID, TRAIN_MANIFEST_SHA256, ladder_plan, model_config,
)
from drm.train.checkpoint import load_checkpoint
from drm.train.target_budget import atomic_json


HOLDOUT_PINS = {
    "fineweb": (FINEWEB_HELDOUT_SHA256, 970, 4_648_929, 1_000_085),
    "tinystories": ("d12c50ee49d60f30751e3093b29663c580eee0663abc3d62a5ba991b360ae2c5", 1278, 999_513, 244_254),
}
HELLASWAG_SHA256 = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
DEFAULT_OUTPUT = Path("results/part09/short-study/evaluation")
DEFAULT_TRAINING = Path("results/part09/short-study/training-manifest.json")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def verified_heldouts(part08_root):
    corpora = {}
    for name, (digest, count, raw_bytes, targets) in HOLDOUT_PINS.items():
        path = part08_root / "data/heldout" / name / "documents.jsonl"
        if file_sha256(path) != digest:
            raise ValueError(f"{name} held-out file differs from the frozen Part 8 bytes")
        texts = [json.loads(line)["text"] for line in path.read_bytes().splitlines()]
        if len(texts) != count or sum(len(text.encode("utf-8")) for text in texts) != raw_bytes:
            raise ValueError(f"{name} held-out accounting differs")
        corpora[name] = {"texts": texts, "source_sha256": digest, "documents": count,
                         "source_bytes": raw_bytes, "targets": targets}
    return corpora


def verified_hellaswag(part08_root):
    from pyarrow import parquet

    path = part08_root / "data/references/hellaswag/data/validation-00000-of-00001.parquet"
    if file_sha256(path) != HELLASWAG_SHA256:
        raise ValueError("HellaSwag validation bytes differ from the frozen Part 8 reference")
    rows = parquet.read_table(path).to_pylist()
    if len(rows) != 10_042:
        raise ValueError("unexpected HellaSwag validation row count")
    return rows


def checked_training_manifest(path):
    manifest = read_json(path)
    if (manifest.get("schema_version") != 1
            or manifest.get("status") != "completed"
            or manifest.get("tier") != "short-study"
            or manifest.get("publication_eligible_for_flagship") is not False
            or manifest.get("study_id") != STUDY_ID
            or manifest.get("fineweb_heldout_sha256") != FINEWEB_HELDOUT_SHA256
            or manifest.get("identity", {}).get("train_manifest_sha256") != TRAIN_MANIFEST_SHA256):
        raise ValueError("the matching six-rung short-study training manifest is required")
    rows = manifest["models"]
    check_rungs(rows)
    if rows[-1]["checkpoint_sha256"] != ANCHOR_RECEIPT["sha256"]:
        raise ValueError("the retained Part 8 anchor is required")
    return rows


def check_rungs(rows):
    plan = ladder_plan()
    if len(rows) != len(plan):
        raise ValueError("six canonical rungs in ascending order are required")
    for row, rung in zip(rows, plan, strict=True):
        fields = ("name", "params_total", "params_nonembed", "stop_updates", "horizon_updates",
                  "warmup_updates", "target_count")
        if any(row[key] != getattr(rung, key) for key in fields):
            raise ValueError(f"training model, parameter count, or budget differs for {rung.name}")


def verified_model(root, row, *, device):
    checkpoint_path = Path(row["checkpoint_path"])
    if checkpoint_path.is_absolute():
        raise ValueError("training manifest must record a project-relative checkpoint path")
    checkpoint = root / checkpoint_path
    if checkpoint.stat().st_size != row["checkpoint_bytes"] or file_sha256(checkpoint) != row["checkpoint_sha256"]:
        raise ValueError(f"checkpoint checksum differs for {row['name']}")
    state = load_checkpoint(checkpoint)
    if (state["step"], state["targets"], state["scheduler"]["horizon"]) != (
        row["stop_updates"], row["target_count"], row["horizon_updates"]
    ):
        raise ValueError(f"checkpoint update, target count, or horizon differs for {row['name']}")
    config = model_config(row["name"])
    if state["model_config"] != config.to_dict() or state["data_state"] != {
        "manifest_sha256": TRAIN_MANIFEST_SHA256, "cursor": row["target_count"], "epochs": 0,
    }:
        raise ValueError(f"checkpoint architecture or shard lineage differs for {row['name']}")
    model = GPT(config)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


def evidence_protocol(device):
    files = (
        "tools/evaluate_part09.py", "src/drm/part09_evaluation.py", "src/drm/part08_evaluation.py",
        "src/drm/part08.py", "src/drm/part09_training.py", "src/drm/eval/scaling.py", "src/drm/models/gpt.py",
        "src/drm/models/attention.py", "src/drm/models/transformer.py", "src/drm/models/positional.py",
    )
    repo_root = Path(__file__).resolve().parents[1]
    return {
        "training_context": 2048, "scoring_context": CONTEXT, "tokenizer": "published GPT-2",
        "forward_precision": "float32", "loss_precision": "float64", "tf32": False,
        "device_type": torch.device(device).type, "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda, "tiktoken_version": tiktoken.__version__,
        "source_sha256": {file: file_sha256(repo_root / file) for file in files},
        "hellaswag_validation_sha256": HELLASWAG_SHA256,
        "hellaswag_protocol": {
            "format": "Part 8 cleaned context and ending, with each labeled demonstration separated by two newlines",
            "normalization": "sum of ending log-probabilities divided by cleaned ending character count",
            "queries": QUERY_COUNT, "demonstrations": "separate subset of the frozen validation file",
            "continuation": "score full ending only, without terminal EOT; no prompt truncation",
            "interval": "95% paired percentile bootstrap over the fixed query roster",
        },
    }


def cached_measurement(path, compute):
    if path.exists():
        return read_json(path)
    result = compute()
    atomic_json(path, result)
    return result


def score_study(args):
    from functools import partial

    rows = checked_training_manifest(args.training_manifest)
    manifest_hash = file_sha256(args.training_manifest)
    heldout = verified_heldouts(args.part08_root)
    benchmark = verified_hellaswag(args.part08_root)
    tokenizer = tiktoken.get_encoding("gpt2")
    if (tokenizer.n_vocab, tokenizer.eot_token) != (50257, 50256):
        raise ValueError("unexpected GPT-2 tokenizer identity")
    fineweb_ids = [tokenizer.encode_ordinary(text) for text in heldout["fineweb"]["texts"]]
    panel = select_hellaswag(benchmark)
    windows = list(hellaswag_windows(benchmark, panel, tokenizer))
    protocol = evidence_protocol(args.device)
    destination = args.output
    destination.mkdir(parents=True, exist_ok=True)
    identity = {"study_id": STUDY_ID, "training_manifest_sha256": manifest_hash,
                "protocol": protocol, "hellaswag_panel": panel,
                "heldout_sources": {name: corpus["source_sha256"] for name, corpus in heldout.items()}}
    identity_path = destination / "identity.json"
    if cached_measurement(identity_path, lambda: identity) != identity:
        raise ValueError("existing evaluation uses different inputs, source, or runtime")
    summary_path = destination / "evaluation.json"
    if summary_path.exists():
        completed = read_json(summary_path)
        if any(completed[key] != value for key, value in identity.items()):
            raise ValueError("completed evaluation lineage differs")
        verify_completed_evaluation(summary_path, completed)
        print(json.dumps({"status": "already_complete", "sha256": file_sha256(summary_path)}), flush=True)
        return

    def measure_bpb(model):
        result = {}
        for name, corpus in heldout.items():
            measurement = evaluate_bpb(model, corpus["texts"], tokenizer, context=CONTEXT, device=args.device)
            if any(measurement[key] != corpus[key] for key in ("documents", "targets", "source_bytes")):
                raise ValueError(f"held-out denominator or target coverage differs for {name}")
            measurement["source_sha256"] = corpus["source_sha256"]
            measurement["loss_nats_per_target"] = measurement["nll_nats"] / measurement["targets"]
            result[name] = measurement
        return result

    output = {**identity, "status": "running", "models": []}
    for row in rows:
        started = time.perf_counter()
        name = row["name"]
        folder = destination / name
        folder.mkdir(exist_ok=True)
        model = verified_model(args.root, row, device=args.device)
        heldout_result = cached_measurement(folder / "heldout.json", partial(measure_bpb, model))
        position_result = cached_measurement(
            folder / "positions.json",
            partial(contiguous_positions, model, fineweb_ids, device=args.device),
        )
        hellaswag_result = cached_measurement(
            folder / "hellaswag.json", partial(score_hellaswag, model, windows, device=args.device)
        )
        measured = {key: row[key] for key in ("name", "params_total", "params_nonembed", "target_count",
                                              "stop_updates", "horizon_updates", "warmup_updates",
                                              "checkpoint_sha256", "source", "run_id")}
        measured.update(
            heldout=heldout_result,
            contiguous={key: value for key, value in position_result.items() if key != "records"},
            hellaswag={key: value for key, value in hellaswag_result.items() if key != "records"},
            evidence_sha256={f"{name}/{filename}": file_sha256(folder / filename)
                             for filename in ("heldout.json", "positions.json", "hellaswag.json")},
            elapsed_seconds_this_invocation=time.perf_counter() - started,
        )
        output["models"].append(measured)
        print(json.dumps({"model": name, "fineweb_bpb": heldout_result["fineweb"]["bpb"],
                          "tinystories_bpb": heldout_result["tinystories"]["bpb"],
                          "position_500_minus_50": position_result["mean_late_minus_early_nats"],
                          "hellaswag": hellaswag_result["conditions"]}), flush=True)
        del model
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
    output["status"] = "complete"
    seal_json(summary_path, output)


def seal_json(path, data):
    """Publish atomically after fsync. An existing forecast always wins."""
    if path.exists():
        raise FileExistsError("exploratory forecast already exists and will not be overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temporary_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_path, path)
        descriptor = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary_path is not None:
            temporary_path.unlink()


def verify_completed_evaluation(path, evaluation):
    if evaluation["study_id"] != STUDY_ID or evaluation["status"] != "complete":
        raise ValueError("a completed matching short-study evaluation is required")
    rows = evaluation["models"]
    check_rungs(rows)
    for row in rows:
        expected_evidence = {f"{row['name']}/{file}" for file in ("heldout.json", "positions.json", "hellaswag.json")}
        record = row["evidence_sha256"]
        if record.keys() != expected_evidence:
            raise ValueError("rung evidence paths differ from the portable evaluation layout")
        for file, digest in record.items():
            if file_sha256(path.parent / file) != digest:
                raise ValueError("rung evaluation artifact does not match its recorded hash")
        if row["heldout"] != read_json(path.parent / row["name"] / "heldout.json"):
            raise ValueError("rung held-out summary differs from its measured artifact")
    return rows


def fit_study(args):
    if args.output.exists():
        raise FileExistsError("exploratory forecast already exists and will not be overwritten")
    evaluation = read_json(args.evaluation)
    rows = verify_completed_evaluation(args.evaluation, evaluation)
    forecast = exploratory_forecast(rows)
    forecast.update(
        evaluation_sha256=file_sha256(args.evaluation),
        training_manifest_sha256=evaluation["training_manifest_sha256"],
        scoring_protocol=evaluation["protocol"],
        budget_ratio_targets_per_parameter=[row["target_count"] / row["params_total"] for row in rows],
        fit_observation_count=len(rows),
    )
    if forecast["status"] == "exploratory_fit" and not math.isfinite(forecast["predicted_loss"]):
        raise ValueError("forecast is nonfinite")
    seal_json(args.output, forecast)
    print(json.dumps({"status": forecast["status"], "sha256": file_sha256(args.output),
                      "predicted_loss": forecast.get("predicted_loss")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score")
    score.add_argument("--root", type=Path, default=Path("."))
    score.add_argument("--part08-root", type=Path, required=True)
    score.add_argument("--training-manifest", type=Path, default=DEFAULT_TRAINING)
    score.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    score.add_argument("--device", default="cuda")
    fit = commands.add_parser("forecast")
    fit.add_argument("--evaluation", type=Path, default=DEFAULT_OUTPUT / "evaluation.json")
    fit.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "exploratory-forecast.json")
    args = parser.parse_args()
    if args.command == "score":
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        score_study(args)
    else:
        fit_study(args)


if __name__ == "__main__":
    main()
