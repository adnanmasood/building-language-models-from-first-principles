import torch
import torch.nn.functional as F
# Verified FP64 CPU teaching check; not a GPU or DGX Spark measurement.
x = torch.tensor([[1.0, 2.0], [3.0, -1.0], [-2.0, 1.0], [0.5, 3.0]], dtype=torch.float64)
y = torch.tensor([0, 1, 1, 0], dtype=torch.long)
initial = torch.tensor([[0.2, -0.3], [0.4, 0.1]], dtype=torch.float64)
full = initial.clone().requires_grad_()
full_loss = F.cross_entropy(x @ full, y)
full_loss.backward()
split = initial.clone().requires_grad_()
split_loss = 0.0
for a, b in [(0, 3), (3, 4)]:
    loss = F.cross_entropy(x[a:b] @ split, y[a:b], reduction="sum") / len(y)
    loss.backward()
    # Pedagogical CPU .item() read to verify the scalar sum; avoid per-microbatch GPU syncs.
    split_loss += loss.item()
gap = (full.grad - split.grad).abs().max().item()
assert gap < 1e-14
assert abs(full_loss.item() - split_loss) < 1e-14
print("full_loss:", repr(full_loss.item()))
print("split_loss:", repr(split_loss))
print("full_gradient:", full.grad.tolist())
print("split_gradient:", split.grad.tolist())
print("maximum_gradient_gap:", gap)
