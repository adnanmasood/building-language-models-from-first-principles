"""Stage a clean Git source tree for Parts 0–10 with a checksum manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".py", ".yaml", ".json", ".txt"}
# The Part 9 transfer test contains the reserved synthetic hostname spark-abcd.
PRIVATE = re.compile(rb"/Users/|/home/|spark-(?!abcd\b)[0-9a-f]{4}\b|/work/part08|(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
PUBLIC_IGNORE = b"""
# Local experiment and benchmark outputs
/.cache/
/results/
/data/*
!/data/part07-full/
/data/part07-full/*
!/data/part07-full/tokenizers/
/release-assets/
"""
TOOLS = (
    "benchmark_part04_spark", "build_configs", "build_series_handoff", "capture_terminal",
    "check_harness_adapter", "check_published_parity", "check_tokenizer_parity",
    "evaluate_part08", "evaluate_part09", "evaluate_part10", "export_part08",
    "part05_experiments", "part06_bert", "part06_experiments", "part06_fixtures",
    "part07_compression", "part07_experiments", "part07_fidelity", "part07_fixtures",
    "part08_acquire", "part08_backend_probe", "part08_benchmark", "part08_experiments",
    "part08_fixtures", "part08_inventory", "part08_pipeline", "part08_provenance",
    "prepare_part07_data", "prepare_part07_languages", "prepare_part08_data",
    "probe_part09", "release_series_weights", "render_part10", "run_smoke", "train_part09", "train_part10",
    "transfer_part09", "validate_publication", "verify_part08_data", "verify_part08_results",
)
DOCS = ("model-and-evaluation-api.md", "part09-short-study.md", "part10-capstone.md",
        "references.md", "refs.json", "schedule-ablation.md")


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def manifest_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def release_metadata(members, asset_registry, part10_summary):
    expected = json.loads(members["configs/release/trained-models.json"])["models"]
    if asset_registry:
        registry = json.loads(asset_registry.read_bytes())
        if (registry["schema_version"] != 1
                or [row["id"] for row in registry["models"]] != [row["id"] for row in expected]):
            raise ValueError("asset registry disagrees with the model inventory")
        members["configs/release/asset-registry.json"] = manifest_json(registry)
    elif "configs/release/asset-registry.json" not in members:
        members["configs/release/asset-registry.json"] = manifest_json({
            "schema_version": 1,
            "models": [{"id": row["id"], "part": row["part"], "status": row.get("status", "awaiting_export")}
                       for row in expected],
        })
    if part10_summary:
        summary = json.loads(part10_summary.read_bytes())
        if summary["status"] != "completed":
            raise ValueError("Part 10 training manifest must document a complete study")
        required = ("stage", "params_total", "stop_updates", "target_count", "checkpoint_path",
                    "checkpoint_bytes", "checkpoint_sha256")
        portable = {"schema_version": 1, "status": "completed", "study_id": summary["study_id"],
                    "source_sha256": summary["identity"]["source_sha256"],
                    "models": [{key: row[key] for key in required} for row in summary["models"]]}
        members["configs/release/part10-training.json"] = manifest_json(portable)


def payloads(root, asset_registry=None, part10_summary=None):
    members = {}
    for directory in ("src", "configs", "tests", "examples", "replay", "heldout"):
        for path in sorted((root / directory).rglob("*")):
            relative = path.relative_to(root)
            if (path.is_file() and not path.is_symlink() and path.suffix in SOURCE_SUFFIXES
                    and not any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info")
                                for part in relative.parts)):
                members[relative.as_posix()] = path.read_bytes()

    for name in TOOLS:
        path = f"tools/{name}.py"
        members[path] = (root / path).read_bytes()
    for path in (
        "pyproject.toml", "uv.lock", ".gitignore", "REPLAY.md", "DECISIONS.md",
        *(f"docs/{name}" for name in DOCS),
    ):
        members[path] = (root / path).read_bytes()

    for destination, original in {
        "README.md": "docs/github-handoff.md",
        "UPSTREAM.md": "docs/github-upstream.md",
        "notices/makemore-LICENSE.txt": "data/names/LICENSE.source",
    }.items():
        path = root / original
        members[destination] = (path if path.is_file() else root / destination).read_bytes()
    if PUBLIC_IGNORE not in members[".gitignore"]:
        members[".gitignore"] += PUBLIC_IGNORE
    inventory = json.loads(members["configs/release/trained-models.json"])
    for kind in ("character", "bpe"):
        specification = inventory["tokenizers"][kind]
        path = specification["file"]
        members[path] = (root / path).read_bytes()
        if sha(members[path]) != specification["sha256"]:
            raise ValueError(f"fitted tokenizer differs from its training receipt: {kind}")
    release_metadata(members, asset_registry, part10_summary)

    # The measured exporter had literal local paths for text redaction. In the
    # public replay copy derive the private path from the active working tree.
    path = "tools/export_part08.py"
    pattern = rb"content\.replace\('/(?:home|Users)/[^'\n]+','<part08>'\)\.replace\('/work/part08','<part08>'\)"
    members[path] = re.sub(pattern, b"content.replace(str(Path.cwd().resolve()),'<part08>')", members[path])

    for path, data in members.items():
        # Match normal source values while allowing the scanner's meta patterns.
        if path != "tools/build_series_handoff.py" and PRIVATE.search(data):
            raise ValueError(f"potential private path or key in {path}")
        if len(data) >= 100 * 1024**2:
            raise ValueError(f"oversized Git source file {path}")
        if path.endswith(".py"):
            compile(data, path, "exec")
    return members


def verify_source(source):
    record = json.loads((source / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    expected = set(record["files"]) | {"SOURCE_MANIFEST.json"}
    actual = {path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("source tree membership differs from its manifest")
    for name, expected_file in record["files"].items():
        path = source / name
        if path.is_symlink() or path.stat().st_size != expected_file["bytes"] or sha(path.read_bytes()) != expected_file["sha256"]:
            raise ValueError(f"source file differs from its manifest: {name}")
    return record


def build(root, output, asset_registry=None, part10_summary=None):
    members = payloads(root, asset_registry, part10_summary)
    manifest = {
        "schema_version": 1, "parts": list(range(11)),
        "license_status": "pending_owner_review", "assets_directory": "../release-assets",
        "files": {name: {"bytes": len(data), "sha256": sha(data)} for name, data in sorted(members.items())},
    }
    output.mkdir(parents=True, exist_ok=True)
    final = output / "source"
    if final.exists():
        existing = verify_source(final)
        if existing == manifest:
            return manifest
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=output) as directory:
        staging = Path(directory) / "source"
        for name, data in members.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (staging / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_source(staging)
        if final.exists():
            # Only a previously verified generated tree can be replaced.
            previous = Path(directory) / "previous"
            final.rename(previous)
            try:
                staging.rename(final)
            except OSError:
                previous.rename(final)
                raise
        else:
            staging.rename(final)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "ep10-github")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--asset-registry", type=Path)
    parser.add_argument("--part10-summary", type=Path)
    args = parser.parse_args()
    registry = args.asset_registry or args.output / "release-assets" / "registry.json"
    record = (verify_source(args.output / "source") if args.verify else
              build(ROOT, args.output, registry if registry.is_file() else None, args.part10_summary))
    print(json.dumps({"status": "verified", "parts": record["parts"], "source_files": len(record["files"]),
                      "source_bytes": sum(item["bytes"] for item in record["files"].values())}, indent=2))


if __name__ == "__main__":
    main()
