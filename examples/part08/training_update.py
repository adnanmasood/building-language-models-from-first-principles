import torch
import torch.nn as nn
import torch.nn.functional as F
# All dimensions, IDs, and weights below are small teaching values.
B, T, V, D = 2, 3, 4, 2
x = torch.tensor([[0, 1, 2], [0, 3, 1]], dtype=torch.long)
y = torch.tensor([[1, 2, 0], [3, 1, 0]], dtype=torch.long)
embed = nn.Embedding(V, D)
head = nn.Linear(D, V, bias=False)
with torch.no_grad():
    embed.weight.copy_(torch.tensor([
        [0.2, -0.1],
        [0.5, 0.3],
        [-0.4, 0.2],
        [0.1, -0.6],
    ]))
    head.weight.copy_(torch.tensor([
        [0.3, -0.2],
        [-0.1, 0.4],
        [0.6, 0.1],
        [-0.5, 0.2],
    ]))
optimizer = torch.optim.SGD([embed.weight, head.weight], lr=0.1)
# Stage 1: Forward pass ([B, T] -> [B, T, D] -> [B, T, V])
hidden = embed(x)
logits = head(hidden)
assert logits.shape == (B, T, V)
# Stage 2: Flattened cross-entropy loss across all B * T targets
loss = F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T))
# Check that flattened cross-entropy matches manual per-target -ln(p_y)
probs = F.softmax(logits, dim=-1)
target_probs = probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
manual_loss = -torch.log(target_probs).mean()
assert torch.allclose(loss, manual_loss, atol=1e-6)
# Stage 3: Backward differentiation (autograd populates .grad tensors)
optimizer.zero_grad(set_to_none=True)
loss.backward()
assert embed.weight.grad is not None and head.weight.grad is not None
assert head.weight.grad.shape == head.weight.shape
# Stage 4: Optimizer update (one teaching SGD step)
optimizer.step()
# Verify that the updated weights achieve a lower loss on this teaching batch
with torch.no_grad():
    loss_after = F.cross_entropy(head(embed(x)).reshape(B * T, V), y.reshape(B * T))
assert loss_after.item() < loss.item()
print("logits shape:", tuple(logits.shape))
print("teaching loss before:", round(loss.item(), 4))
print("teaching loss after:", round(loss_after.item(), 4))
print("head grad norm:", round(head.weight.grad.norm().item(), 4))
