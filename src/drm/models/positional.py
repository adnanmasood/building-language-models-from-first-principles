"""Position encodings with explicit offsets for incremental decoding."""
import math
import torch
from torch import Tensor, nn


def sinusoidal_positions(length: int, dim: int, *, offset: int = 0,
                         device=None, dtype=torch.float32) -> Tensor:
    if length < 0 or dim < 1 or offset < 0:
        raise ValueError("length/offset must be nonnegative and dim positive")
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    positions = torch.arange(offset, offset + length, device=device, dtype=work_dtype)
    frequencies = torch.exp(torch.arange(0, dim, 2, device=device, dtype=work_dtype)
                            * (-math.log(10000.0) / dim))
    angles = positions[:, None] * frequencies[None, :]
    result = torch.empty(length, dim, device=device, dtype=work_dtype)
    result[:, 0::2] = angles.sin()
    result[:, 1::2] = angles[:, :dim // 2].cos()
    return result.to(dtype)


def apply_rope(x: Tensor, *, offset: int = 0, base: float = 10000.0) -> Tensor:
    """Rotate adjacent coordinate pairs in [..., time, head_dim].

    Interleaved pairs are a declared convention, not a claim of checkpoint
    compatibility with every model family using rotary positions.
    """
    dim = x.shape[-1]
    if dim % 2 or offset < 0 or base <= 0:
        raise ValueError("RoPE requires even head_dim, nonnegative offset, positive base")
    # Float64 inputs retain precision for invariance tests; low precision uses fp32 angles.
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    freqs = base ** (-torch.arange(0, dim, 2, device=x.device, dtype=work_dtype) / dim)
    pos = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=work_dtype)
    angles = pos[:, None] * freqs
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_length: int, kind: str = "learned"):
        super().__init__()
        if kind not in {"learned", "sinusoidal", "rope", "none"}:
            raise ValueError(f"unsupported position encoding {kind}")
        self.dim, self.max_length, self.kind = dim, max_length, kind
        self.embedding = nn.Embedding(max_length, dim) if kind == "learned" else None

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        if self.kind == "learned":
            if offset + x.shape[1] > self.max_length:
                raise ValueError("learned positional embedding range exceeded")
            positions = torch.arange(offset, offset + x.shape[1], device=x.device)
            return x + self.embedding(positions)
        if self.kind == "sinusoidal":
            return x + sinusoidal_positions(x.shape[1], self.dim, offset=offset,
                                            device=x.device, dtype=x.dtype)
        return x
