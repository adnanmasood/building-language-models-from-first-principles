"""Export original trained DRM weights and verify the resulting native release assets."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from zipfile import ZIP_STORED, ZipFile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drm.infer.release import load_release, save_release
from drm.models.gpt import GPT, GPTConfig
from drm.provenance import write_json
from drm.tokenizers import BPETokenizer, CharTokenizer
from drm.tokenizers.tiktoken_gpt2 import TiktokenGPT2
from drm.train.checkpoint import load_checkpoint

INVENTORY = ROOT / "configs/release/trained-models.json"
ASSET_FILES = {"config.json", "tokenizer.json", "weights.pt", "manifest.json", "model-card.md"}
ASSET_LIMIT = 2 * 1024**3
TOKENIZER_TYPES = {"character": CharTokenizer, "bpe": BPETokenizer, "gpt2": TiktokenGPT2}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_hash(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("malformed SHA-256")


def relative_path(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("receipt paths must be relative to their episode root")
    candidate = root / path
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError("receipt path escapes the episode root")
    return candidate


def inventory_rows(inventory, part10_summary_path=None, part10_root=None):
    if inventory.get("schema_version") != 1:
        raise ValueError("unsupported model inventory")
    rows = inventory["models"]
    model_ids = [row["id"] for row in rows]
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("duplicate model ID in inventory")
    for name in model_ids:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
            raise ValueError("invalid model ID")
    if part10_summary_path is None:
        return rows
    part10_summary = read_json(part10_summary_path)
    stages = part10_summary["models"]
    manifest_dir = part10_summary_path.resolve().parent
    manifest_base = manifest_dir.relative_to(part10_root.resolve()) if part10_root else Path()
    by_stage = {record["stage"]: record for record in stages}
    expected = {row["stage"] for row in rows if row["part"] == 10}
    if (part10_summary["status"] != "completed" or part10_summary.get("schema_version") != 1
            or expected != by_stage.keys() or len(stages) != len(expected)):
        raise ValueError("Part 10 requires all completed staircase stages")
    resolved = []
    for row in rows:
        if row["part"] != 10:
            resolved.append(row)
            continue
        stage = by_stage[row["stage"]]
        if (stage["params_total"], stage["stop_updates"], stage["target_count"]) != (
            row["parameters"], row["step"], row["targets"]
        ):
            raise ValueError(f"{row['id']}: Part 10 completion receipt differs from the planned arm")
        require_hash(stage["checkpoint_sha256"])
        relative_path(manifest_dir, stage["checkpoint_path"])
        resolved.append(dict(row, status="verified_source_receipt",
                             file=str(manifest_base / stage["checkpoint_path"]),
                             bytes=stage["checkpoint_bytes"], sha256=stage["checkpoint_sha256"]))
    return resolved


def inspect_asset(path, expected, *, verify_logits):
    """Safely read the fixed asset layout and use the native weights-only loader."""
    if path.stat().st_size >= ASSET_LIMIT:
        raise ValueError("asset exceeds the GitHub Release individual-file limit")
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if {entry.filename for entry in entries} != ASSET_FILES or len(entries) != len(ASSET_FILES):
            raise ValueError("unexpected, duplicate, or missing archive entries")
        if sum(entry.file_size for entry in entries) >= ASSET_LIMIT:
            raise ValueError("uncompressed model package exceeds the size limit")
        manifest = json.loads(archive.read("manifest.json"))
        metadata = manifest["metadata"]
        if manifest["model_name"] != expected["model_id"] or manifest["params_total"] != expected["parameters"]:
            raise ValueError("asset manifest model ID or parameter count does not match the inventory")
        for field in ("source_checkpoint_sha256", "source_tokenizer_sha256", "training_targets", "training_step"):
            if metadata[field] != expected[field]:
                raise ValueError(f"asset manifest mismatch: {field}")
        if verify_logits:
            with tempfile.TemporaryDirectory(prefix="drm-verify-release-") as extracted:
                folder = Path(extracted)
                for filename in sorted(ASSET_FILES - {"model-card.md"}):
                    with archive.open(filename) as source, (folder / filename).open("wb") as target:
                        shutil.copyfileobj(source, target)
                model, tokenizer, _ = load_release(folder)
                if model.config.tie_embeddings and model.token_embedding.weight is not model.lm_head.weight:
                    raise ValueError("reloaded embedding and output weights are not tied")
                observed = probe(model, tokenizer)
                reference = metadata["reload_probe"]
                if observed["token_ids"] != reference["token_ids"]:
                    raise ValueError("reloaded tokenizer changed the verification IDs")
                torch.testing.assert_close(
                    torch.tensor(observed["selected_logits"]), torch.tensor(reference["selected_logits"]),
                    atol=1e-4, rtol=1e-5,
                )
    return metadata


@torch.inference_mode()
def probe(model, tokenizer):
    # All ordinary characters here came from the exact character vocabulary.
    prompts = ("Once upon a time,\n", "  café 世界 <|endoftext|>")
    if isinstance(tokenizer, CharTokenizer):
        prompts = ("".join(tokenizer.characters[:12]), "".join(tokenizer.characters[-12:]))
    token_ids, selected_logits, full_logits = [], [], []
    for text in prompts:
        ids = [tokenizer.eot_id] + tokenizer.encode(text)[: min(32, model.context_length - 1)]
        logits = model(torch.tensor([ids], dtype=torch.long)).float()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite fixed-input logits")
        token_ids.append(ids)
        full_logits.append(logits.cpu())
        token_indices = torch.linspace(0, model.config.vocab_size - 1, 16).long().unique()
        selected_logits.append(logits[0, -1, token_indices].tolist())
    return {"token_ids": token_ids, "selected_logits": selected_logits, "full_logits": full_logits}


def model_card(row, dtype):
    if row["part"] == 7:
        data = "Pinned TinyStories training split"
    else:
        data = "Pinned FineWeb-Edu sample-10BT, with the series' held-out exclusion protocol"
    return (
        f"# {row['id']}\n\n"
        f"An original decoder from Part {row['part']} of Building Language Models from First Principles.\n\n"
        f"The model has {row['parameters']:,} parameters and trained on {row['targets']:,} targets.\n\n"
        f"The data came from {data}. The native DRM weights use {dtype} storage.\n\n"
        "See `manifest.json` for the portable config, tokenizer identity, and source-checkpoint SHA-256.\n\n"
        "This is an educational base model. Outputs may be inaccurate, biased, or reproduce "
        "training content. License selection is pending owner review. See the source "
        "handoff's upstream notices for provenance.\n"
    )


def read_source_checkpoint(path, row):
    # Only called after the independent run-receipt hash and size are checked.
    state = load_checkpoint(path)
    expected_targets = state["targets_seen"] if row["part"] == 7 else state["targets"]
    if (state["step"], expected_targets) != (row["step"], row["targets"]):
        raise ValueError("source checkpoint step or target count differs from its receipt")
    if row["part"] == 7 and state["experiment"]["data_manifest_sha256"] != row["data_manifest_sha256"]:
        raise ValueError("source checkpoint was fitted on a different token document store")
    tensors = state["model"]
    if not isinstance(tensors, dict) or not tensors or not all(isinstance(value, torch.Tensor) for value in tensors.values()):
        raise ValueError("source model state must contain tensors only")
    if any(not torch.isfinite(value).all() for value in tensors.values() if value.is_floating_point()):
        raise ValueError("nonfinite source tensors")
    config = GPTConfig(**state["model_config"])
    if config.tie_embeddings and not torch.equal(tensors["lm_head.weight"], tensors["token_embedding.weight"]):
        raise ValueError("checkpoint declares tied embeddings but stores inconsistent weights")
    dtypes = {value.dtype for value in tensors.values() if value.is_floating_point()}
    if len(dtypes) != 1:
        raise ValueError("mixed source storage dtypes need an explicit converter")
    model = GPT(config).to(dtype=dtypes.pop()).eval()
    model.load_state_dict(tensors, strict=True)
    if model.num_params() != row["parameters"]:
        raise ValueError("source parameter count differs from its receipt")
    for name, value in model.state_dict().items():
        if value.dtype != tensors[name].dtype or not torch.equal(value, tensors[name]):
            raise ValueError(f"restored weight differs: {name}")
    return model


def export_asset(row, roots, tokenizers, output, prior_receipt=None):
    require_hash(row["sha256"])
    specification = tokenizers[row["tokenizer"]]
    require_hash(specification["sha256"])
    checkpoint = relative_path(roots[row["part"]], row["file"])
    tokenizer_path = relative_path(roots[specification["part"]], specification["file"])
    asset = output / f"{row['id']}.zip"
    metadata = {
        "model_id": row["id"], "part": row["part"],
        "source_checkpoint_sha256": row["sha256"], "source_tokenizer_sha256": specification["sha256"],
        "training_step": row["step"], "training_targets": row["targets"], "parameters": row["parameters"],
        "also_used_in": row.get("also_used_in", []), "license_status": "pending_owner_review",
    }
    if asset.exists() and prior_receipt and prior_receipt["status"] == "verified":
        if asset.stat().st_size != prior_receipt["bytes"] or file_sha256(asset) != prior_receipt["sha256"]:
            raise ValueError("existing archive no longer matches the verified export receipt")
        checked = inspect_asset(asset, metadata, verify_logits=True)
        return dict(checked, archive=asset.name, bytes=prior_receipt["bytes"], sha256=prior_receipt["sha256"])
    if checkpoint.stat().st_size != row["bytes"] or file_sha256(checkpoint) != row["sha256"]:
        raise ValueError("source checkpoint SHA-256 or byte count differs from verified receipt")
    if file_sha256(tokenizer_path) != specification["sha256"]:
        raise ValueError("tokenizer SHA-256 differs from verified receipt")
    tokenizer_class = TOKENIZER_TYPES[row["tokenizer"]]
    tokenizer = (tokenizer_class(read_json(tokenizer_path)) if row["tokenizer"] == "gpt2"
                 else tokenizer_class.load(tokenizer_path))
    model = read_source_checkpoint(checkpoint, row)
    source_probe = probe(model, tokenizer)
    metadata["reload_probe"] = {key: source_probe[key] for key in ("token_ids", "selected_logits")}
    with tempfile.TemporaryDirectory(prefix=f".{row['id']}-", dir=output) as temporary:
        folder = Path(temporary) / "native"
        manifest = save_release(model, tokenizer, folder, model_name=row["id"], metadata=metadata)
        if row["tokenizer"] != "gpt2" and file_sha256(folder / "tokenizer.json") != specification["sha256"]:
            raise ValueError("serialization changed the exact fitted tokenizer bytes")
        restored, restored_tokenizer, reloaded = load_release(folder)
        reloaded_probe = probe(restored, restored_tokenizer)
        if source_probe["token_ids"] != reloaded_probe["token_ids"] or reloaded != manifest:
            raise ValueError("reloaded package doesn't match source metadata or token IDs")
        for expected, measured in zip(source_probe["full_logits"], reloaded_probe["full_logits"], strict=True):
            torch.testing.assert_close(expected, measured, atol=0, rtol=0)
        restored_state = restored.state_dict()
        for name, value in model.state_dict().items():
            if value.dtype != restored_state[name].dtype or not torch.equal(value, restored_state[name]):
                raise ValueError(f"weight changed during export and reload: {name}")
        (folder / "model-card.md").write_text(model_card(row, manifest["parameter_dtype"]), encoding="utf-8")
        archive_path = Path(temporary) / asset.name
        with ZipFile(archive_path, "w", compression=ZIP_STORED) as archive:
            for filename in sorted(ASSET_FILES):
                archive.write(folder / filename, filename)
        inspect_asset(archive_path, metadata, verify_logits=False)
        if asset.exists():
            # Recover a crash after publishing the ZIP and before its receipt.
            # Compare every member against the package rebuilt from the input.
            inspect_asset(asset, metadata, verify_logits=True)
            with ZipFile(asset) as prior:
                for filename in ASSET_FILES:
                    with prior.open(filename) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != file_sha256(folder / filename):
                            raise ValueError("existing archive differs from the independently rebuilt package")
        else:
            # Link fails if a concurrent export already published the asset.
            asset.hardlink_to(archive_path)
    return dict(metadata, archive=asset.name, bytes=asset.stat().st_size, sha256=file_sha256(asset))


def export_inventory(args):
    if not args.trust_local_checkpoint:
        raise ValueError("--trust-local-checkpoint is required for raw locally generated training files")
    inventory = read_json(args.inventory)
    rows = inventory_rows(inventory, args.part10_summary, args.part10_root)
    model_ids = {row["id"] for row in rows}
    selected = set(args.models or model_ids)
    if unknown := selected - model_ids:
        raise ValueError(f"unknown model IDs: {sorted(unknown)}")
    roots = {part: getattr(args, f"part{part:02d}_root") for part in range(7, 11)}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    path = output / "registry.json"
    previous = read_json(path) if path.exists() else {"models": []}
    entries = {item["id"]: item for item in previous["models"]}
    all_entries = []
    for row in rows:
        model_id = row["id"]
        if model_id not in selected and model_id in entries:
            all_entries.append(entries[model_id])
            continue
        result = {"id": model_id, "part": row["part"], "status": "awaiting_export"}
        if model_id in selected and "sha256" not in row:
            result["status"] = "awaiting_measured_receipt"
        elif model_id in selected:
            parts = (row["part"], inventory["tokenizers"][row["tokenizer"]]["part"])
            if any(roots[part] is None for part in parts):
                result["status"] = "missing_episode_root"
            else:
                try:
                    result.update(export_asset(row, roots, inventory["tokenizers"], output,
                                               prior_receipt=entries.get(model_id)), status="verified")
                except FileNotFoundError:
                    result["status"] = "missing_source_file"
        all_entries.append(result)
        if model_id in selected:
            print(json.dumps({"id": model_id, "status": result["status"]}), flush=True)
        # Keep the receipt for each model even if the process is interrupted later.
        remaining = [entries[other["id"]] for other in rows[len(all_entries):] if other["id"] in entries]
        write_json(path, {"schema_version": 1, "models": all_entries + remaining})
    write_json(output / "registry.json", {"schema_version": 1, "models": all_entries})
    return 0 if all(entry["status"] == "verified" for entry in all_entries if entry["id"] in selected) else 1


def verify_registry(args):
    registry = read_json(args.assets / "registry.json")
    inventory = read_json(args.inventory)
    rows = inventory_rows(inventory, args.part10_summary)
    expected = {row["id"]: row for row in rows}
    if registry.get("schema_version") != 1 or len(registry["models"]) != len(expected):
        raise ValueError("registry does not cover the complete inventory")
    verified = []
    for row in registry["models"]:
        model_id = row["id"]
        original = expected.pop(model_id)
        if row["status"] != "verified":
            if not args.allow_partial:
                raise ValueError(f"{model_id}: {row['status']}")
            continue
        if row["archive"] != f"{model_id}.zip":
            raise ValueError("invalid archive name")
        if original["part"] == 10 and "sha256" not in original:
            raise ValueError("verify Part 10 assets against the independently verified training manifest")
        if "sha256" in original and row["source_checkpoint_sha256"] != original["sha256"]:
            raise ValueError("exported checkpoint lineage differs from original inventory")
        if row["source_tokenizer_sha256"] != inventory["tokenizers"][original["tokenizer"]]["sha256"]:
            raise ValueError("exported tokenizer lineage differs from original inventory")
        if (row["training_step"], row["training_targets"], row["parameters"]) != (
            original["step"], original["targets"], original["parameters"]
        ):
            raise ValueError("incorrect measured budget or parameter count")
        path = args.assets / row["archive"]
        if path.stat().st_size != row["bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError(f"{model_id}: archive size or SHA-256 differs")
        inspect_asset(path, row, verify_logits=True)
        verified.append(model_id)
    if not verified:
        raise ValueError("no exported model archive could be verified")
    result = {"status": "passed" if len(verified) == len(rows) else "partial", "verified": verified,
              "expected_count": len(rows)}
    print(json.dumps(result, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--inventory", type=Path, default=INVENTORY)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--trust-local-checkpoint", action="store_true")
    export.add_argument("--models", nargs="+")
    for part in range(7, 11):
        export.add_argument(f"--part{part:02d}-root", type=Path)
    export.add_argument("--part10-summary", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("--assets", type=Path, required=True)
    verify.add_argument("--inventory", type=Path, default=INVENTORY)
    verify.add_argument("--part10-summary", type=Path)
    verify.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    return export_inventory(args) if args.command == "export" else verify_registry(args)


if __name__ == "__main__":
    raise SystemExit(main())
