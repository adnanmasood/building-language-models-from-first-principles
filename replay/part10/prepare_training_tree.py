"""Reconstruct the measured Part 10 training source from the release checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RELEASE_MODULE = "src/drm/infer/release.py"


def prepare(destination):
    if destination.exists():
        raise FileExistsError(f"already exists: {destination}")
    metadata = json.loads((ROOT / "configs/release/part10-training.json").read_bytes())
    recorded = metadata["source_sha256"]
    if RELEASE_MODULE not in recorded:
        raise ValueError("expected a complete recorded training source inventory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".part10-training-", dir=destination.parent) as directory:
        staging = Path(directory) / "checkout"
        for name, expected in recorded.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {"src", "tools"}:
                raise ValueError(f"invalid recorded source path: {name}")
            source = ROOT / relative
            if name == RELEASE_MODULE:
                source = Path(__file__).with_name("training_release.py")
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"training source hash differs: {name}")
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        # capture_terminal is the launcher used for manuscript evidence. It
        # sits outside the imported training engine's runtime identity.
        (staging / "tools/capture_terminal.py").write_bytes((ROOT / "tools/capture_terminal.py").read_bytes())
        staging.rename(destination)
    return len(recorded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Reconstructed {prepare(args.destination)} measured training files.")
