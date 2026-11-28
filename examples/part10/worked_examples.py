"""Small, deterministic examples for the final decoder chapter."""
import torch
from torch.nn.functional import silu

from drm.models.positional import apply_rope
from drm.models.transformer import RMSNorm
from drm.models.attention import CausalSelfAttention


def main():
    vector = torch.tensor([[3., 4.]], dtype=torch.float64)
    norm = RMSNorm(2, eps=0).double()
    print("RMS of [3, 4]:", round(vector.square().mean().sqrt().item(), 6))
    print("RMSNorm:", [round(x, 6) for x in norm(vector).flatten().tolist()])
    q = torch.tensor([[[[1., 0.]]]], dtype=torch.float64)
    k = torch.tensor([[[[1., 0.]]]], dtype=torch.float64)
    for start in (0, 8):
        dot = (apply_rope(q, offset=start) * apply_rope(k, offset=start+1)).sum()
        print(f"RoPE dot at positions {start} and {start+1}: {dot.item():.6f}")
    print(f"SwiGLU with gate 2 and value 3: {(silu(torch.tensor(2.)) * 3).item():.6f}")
    # Eight positions, six blocks, two arrays (K and V), 64 values per head,
    # and two bytes per value in BF16. Excludes allocator overhead.
    for heads in (6, 2):
        print(f"KV cache at {heads} KV heads:", 8 * 6 * 2 * 64 * 2 * heads, "bytes")
    attn = CausalSelfAttention(2, qk_norm=True, norm_eps=0).double()
    raw_query = torch.tensor([[[[3., 4.]]]], dtype=torch.float64)
    raw_key = torch.tensor([[[[6., 8.]]]], dtype=torch.float64)
    normalized_query = attn._normalize(raw_query, attn.q_scale)
    normalized_key = attn._normalize(raw_key, attn.k_scale)
    print(f"QK-normalized dot: {(normalized_query * normalized_key).sum().item():.6f}")


if __name__ == "__main__":
    main()
