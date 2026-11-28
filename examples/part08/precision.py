import torch
import torch.nn as nn
import torch.nn.functional as F
# All tensors below are small teaching values run on CPU.
f32 = torch.finfo(torch.float32)
bf16 = torch.finfo(torch.bfloat16)
assert f32.bits == 32 and bf16.bits == 16
assert bf16.eps == 2.0 ** -7
assert bf16.max < f32.max
w_f32 = torch.tensor(1.0, dtype=torch.float32)
step = torch.tensor(0.001, dtype=torch.float32)
updated_f32 = w_f32 + step
updated_bf16 = w_f32.to(torch.bfloat16) + step.to(torch.bfloat16)
assert updated_f32.item() > 1.0
assert updated_bf16.item() == 1.0
layer = nn.Linear(4, 3, bias=False)
x = torch.tensor([[0.5, -0.25, 1.0, 0.75]], dtype=torch.float32)
y = torch.tensor([1], dtype=torch.long)
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits = layer(x)
    loss = F.cross_entropy(logits.float(), y)
loss.backward()
assert layer.weight.dtype == torch.float32
assert logits.dtype == torch.bfloat16
assert loss.dtype == torch.float32
assert layer.weight.grad.dtype == torch.float32
assert torch.isfinite(loss).item()
bad_values = torch.tensor([1.0, float("inf"), float("nan")])
assert not torch.isfinite(bad_values).all().item()
print("fp32 max:", f"{f32.max:.4e}", "bf16 max:", f"{bf16.max:.4e}")
print("1.0 + 0.001 -> fp32:", round(updated_f32.item(), 4), "bf16:", updated_bf16.item())
print("dtypes (w/logits/loss/grad):", layer.weight.dtype, logits.dtype, loss.dtype, layer.weight.grad.dtype)
