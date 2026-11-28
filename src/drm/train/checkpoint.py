"""Atomic checkpoints for trusted, locally produced training artifacts."""
import os
import random
import tempfile
from pathlib import Path
import numpy as np
import torch


def capture_rng_state() -> dict:
    result = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        result["mps"] = torch.mps.get_rng_state()
    return result


def restore_rng_state(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG state cannot be restored without CUDA")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    if "mps" in state:
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS RNG state cannot be restored without MPS")
        torch.mps.set_rng_state(state["mps"].cpu())


def save_checkpoint(path: str | Path, payload: dict) -> Path:
    """Write to a unique sibling, fsync, then atomically replace the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def load_checkpoint(path: str | Path, *, map_location="cpu") -> dict:
    # Optimizer/RNG state contains Python and NumPy objects. Only load checkpoints
    # produced by this trusted workflow, never arbitrary downloaded pickle files.
    state = torch.load(path, map_location=map_location, weights_only=False)
    if state.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint schema")
    required = {"model", "optimizer", "rng", "data_state", "step", "config", "scheduler"}
    if not required <= state.keys():
        raise ValueError("incomplete checkpoint")
    return state
