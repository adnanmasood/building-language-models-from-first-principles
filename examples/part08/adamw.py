import torch
# Verified FP64 CPU teaching check; these are teaching values, not Part 8 baseline settings.
weight = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.AdamW(
    [weight],
    lr=0.1,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    foreach=False,
    fused=False,
)
weight.grad = torch.tensor([0.2], dtype=torch.float64)
opt.step()
state = opt.state[weight]
first_m = state["exp_avg"].item()
first_v = state["exp_avg_sq"].item()
m_hat = first_m / (1.0 - 0.9 ** 1)
v_hat = first_v / (1.0 - 0.999 ** 1)
expected = 1.0 * (1.0 - 0.1 * 0.01) - 0.1 * 0.2 / (0.2 + 1e-8)
assert abs(first_m - 0.02) < 1e-15
assert abs(first_v - 4e-5) < 1e-15
assert abs(m_hat - 0.2) < 1e-15
assert abs(v_hat - 0.04) < 1e-15
assert abs(weight.item() - expected) < 1e-14
print("first_m:", first_m, "first_v:", first_v)
print("bias_corrected_m:", m_hat, "bias_corrected_v:", v_hat)
print("new_weight:", repr(weight.item()))
