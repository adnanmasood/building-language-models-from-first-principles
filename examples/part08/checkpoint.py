import hashlib
import os
import random
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
def atomic_save(path: Path, payload: dict) -> str:
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return hashlib.sha256(path.read_bytes()).hexdigest()
def run_step(model, opt, rows, cursor):
    x = rows[cursor : cursor + 1]
    noise = torch.rand_like(x) * 0.05
    target = torch.tensor([cursor % 2], dtype=torch.long)
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x + noise), target)
    loss.backward()
    opt.step()
    return cursor + 1, loss.item(), x
torch.manual_seed(7)
random.seed(7)
np.random.seed(7)
rows = torch.tensor([[1.0, -2.0], [2.0, 1.0]], dtype=torch.float32)
base_weight = torch.tensor([[0.3, -0.4], [0.2, 0.5]], dtype=torch.float32)
model_a = nn.Linear(2, 2, bias=False)
with torch.no_grad():
    model_a.weight.copy_(base_weight)
opt_a = torch.optim.AdamW(model_a.parameters(), lr=0.1, weight_decay=0.01)
cursor_a, _, _ = run_step(model_a, opt_a, rows, 0)
with tempfile.TemporaryDirectory() as tmpdir:
    ckpt_path = Path(tmpdir) / "step00001.pt"
    digest = atomic_save(ckpt_path, {
        "schema_version": 1,
        "model": model_a.state_dict(),
        "optimizer": opt_a.state_dict(),
        "cursor": cursor_a,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
    })
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == digest
    # Reference Engine A continues directly to update 2
    cursor_a, loss_a, batch_a = run_step(model_a, opt_a, rows, cursor_a)
    # Fresh Engine B restores full checkpoint (model, AdamW, cursor, RNG)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_b = nn.Linear(2, 2, bias=False)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=0.1, weight_decay=0.01)
    model_b.load_state_dict(saved["model"])
    opt_b.load_state_dict(saved["optimizer"])
    random.setstate(saved["rng"]["python"])
    np.random.set_state(saved["rng"]["numpy"])
    torch.set_rng_state(saved["rng"]["torch"].cpu())
    cursor_b, loss_b, batch_b = run_step(model_b, opt_b, rows, saved["cursor"])
    # Fresh Engine C loads weights only (same cursor and RNG, blank AdamW state)
    model_c = nn.Linear(2, 2, bias=False)
    opt_c = torch.optim.AdamW(model_c.parameters(), lr=0.1, weight_decay=0.01)
    model_c.load_state_dict(saved["model"])
    random.setstate(saved["rng"]["python"])
    np.random.set_state(saved["rng"]["numpy"])
    torch.set_rng_state(saved["rng"]["torch"].cpu())
    cursor_c, loss_c, batch_c = run_step(model_c, opt_c, rows, saved["cursor"])
full_gap = (model_a.weight - model_b.weight).abs().max().item()
weights_only_gap = (model_a.weight - model_c.weight).abs().max().item()
assert torch.equal(batch_a, batch_b) and cursor_a == cursor_b == 2
assert full_gap == 0.0 and loss_a == loss_b
assert loss_a == loss_c and weights_only_gap > 1e-3
print("checksum prefix:", digest[:12])
print("full resume weight gap:", full_gap)
print("weights-only weight gap:", round(weights_only_gap, 6))
