import hashlib
import tempfile
from pathlib import Path
import torch
def check_close(reference: torch.Tensor, candidate: torch.Tensor, atol: float, rtol: float):
    diff = (candidate - reference).abs()
    bound = atol + rtol * reference.abs()
    passed = bool((diff <= bound).all().item())
    return passed, float(diff.max().item())
# 1. Verify the three worked tolerance examples (atol=1e-6, rtol=1e-5)
passed_a, gap_a = check_close(torch.tensor([2.0]), torch.tensor([2.000015]), 1e-6, 1e-5)
passed_b, gap_b = check_close(torch.tensor([0.0001]), torch.tensor([0.0001005]), 1e-6, 1e-5)
passed_c, gap_c = check_close(torch.tensor([2.0]), torch.tensor([2.000050]), 1e-6, 1e-5)
assert passed_a and passed_b and not passed_c
# 2. Same numerical tensor saved with distinct metadata -> different archive SHA-256
weights = torch.tensor([[0.25, -0.5], [0.75, 1.0]], dtype=torch.float32)
with tempfile.TemporaryDirectory() as tmp:
    path_a = Path(tmp) / "uninterrupted.pt"
    path_b = Path(tmp) / "resumed.pt"
    torch.save({"run_label": "uninterrupted", "weight": weights}, path_a)
    torch.save({"run_label": "resumed", "weight": weights}, path_b)
    hash_a = hashlib.sha256(path_a.read_bytes()).hexdigest()
    hash_b = hashlib.sha256(path_b.read_bytes()).hexdigest()
    loaded_a = torch.load(path_a, map_location="cpu", weights_only=False)
    loaded_b = torch.load(path_b, map_location="cpu", weights_only=False)
    state_ok, max_abs = check_close(loaded_a["weight"], loaded_b["weight"], 1e-6, 1e-5)
assert hash_a != hash_b
assert state_ok and max_abs == 0.0
print("case A/B/C pass flags:", passed_a, passed_b, passed_c)
print("archive hashes equal:", hash_a == hash_b)
print("loaded tensor max_abs:", max_abs)
