import math
import numpy as np
import torch
from drm.data.pack import document_attention_mask
# 1. Verify dense SDPA, Flex predicate, and varlen cuts match on a 2x5 packed batch
EOT = 0
x = torch.tensor([[0, 10, 11, 0, 12], [13, 0, 14, 15, 0]], dtype=torch.long)
B, T = x.shape
dense = document_attention_mask(x, EOT).squeeze(1)
doc = (x == EOT).long().cumsum(-1)
q_idx = torch.arange(T).unsqueeze(1)
k_idx = torch.arange(T).unsqueeze(0)
flex_mask = (q_idx >= k_idx).unsqueeze(0) & (doc.unsqueeze(2) == doc.unsqueeze(1))
# Build varlen cumulative cuts combining EOT positions and batch row boundaries
raw = x.numpy()
cuts = np.flatnonzero(raw.reshape(-1) == EOT)
cuts = np.unique(np.concatenate((cuts, np.arange(B + 1) * T))).astype(np.int32)
# Reconstruct pairwise mask from varlen segment intervals inside each row
varlen_mask = torch.zeros((B, T, T), dtype=torch.bool)
for start, end in zip(cuts[:-1], cuts[1:]):
    row = int(start // T)
    local_start, local_end = int(start % T), int(end - row * T)
    for q in range(local_start, local_end):
        for k in range(local_start, q + 1):
            varlen_mask[row, q, k] = True
assert torch.equal(dense, flex_mask)
assert torch.equal(dense, varlen_mask)
assert cuts.tolist() == [0, 3, 5, 6, 9, 10]
# 2. Verify Part 8 speedup ratios and four-element RMS teaching example
mlp_speedup = 8.348090818006312 / 4.487409804511117
total_speedup = 9.80049628551933 / 4.290063348511467
diffs = [1e-5, -1e-5, 3e-5, -5e-5]
rms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
assert abs(mlp_speedup - 1.8603) < 1e-3
assert abs(total_speedup - 2.2845) < 1e-3
assert abs(rms - 3e-5) < 1e-12
print("varlen cumulative cuts:", cuts.tolist(), "max_length:", int(np.diff(cuts).max()))
print("dense, flex, and varlen masks identical:", bool(torch.equal(dense, flex_mask) and torch.equal(dense, varlen_mask)))
print(f"compiled_mlp speedup: {mlp_speedup:.2f}x, total speedup: {total_speedup:.2f}x, toy RMS: {rms:.1e}")
