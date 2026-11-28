"""Composable Transformer blocks with explicit normalization placement."""
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .attention import CausalSelfAttention


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        work = x if x.dtype == torch.float64 else x.float()
        return (work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def make_norm(dim: int, kind: str, eps: float) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    if kind == "rmsnorm":
        return RMSNorm(dim, eps)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unsupported normalization {kind}")


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, *, activation: str = "gelu",
                 bias: bool = True, dropout: float = 0.0):
        super().__init__()
        if activation not in {"gelu", "gelu_new", "relu", "swiglu"}:
            raise ValueError(f"unsupported activation {activation}")
        self.activation = activation
        self.d_ff = d_ff or (int(8 * d_model / 3 + 63) // 64 * 64 if activation == "swiglu" else 4 * d_model)
        self.up = nn.Linear(d_model, self.d_ff, bias=bias)
        self.gate = nn.Linear(d_model, self.d_ff, bias=bias) if activation == "swiglu" else None
        self.down = nn.Linear(self.d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        values = self.up(x)
        if self.activation == "swiglu":
            values = F.silu(self.gate(x)) * values
        elif self.activation == "relu":
            values = F.relu(values)
        elif self.activation == "gelu_new":
            # Published GPT-2's operation order, including its FP32 rounding.
            values = 0.5 * values * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) *
                        (values + 0.044715 * torch.pow(values, 3))))
        else:
            values = F.gelu(values)
        return self.dropout(self.down(values))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, d_ff: int | None = None,
                 norm: str = "layernorm", norm_eps: float = 1e-5, prenorm: bool = True,
                 activation: str = "gelu", bias: bool = True, dropout: float = 0.0,
                 residual: bool = True, use_mlp: bool = True, **attention_options):
        super().__init__()
        self.prenorm, self.residual, self.use_mlp = prenorm, residual, use_mlp
        self.norm1 = make_norm(d_model, norm, norm_eps)
        self.norm2 = make_norm(d_model, norm, norm_eps) if use_mlp else nn.Identity()
        self.attn = CausalSelfAttention(d_model, n_heads, bias=bias, dropout=dropout,
                                      norm_eps=norm_eps, **attention_options)
        self.mlp = FeedForward(d_model, d_ff, activation=activation, bias=bias, dropout=dropout) if use_mlp else None

    def forward(self, x: Tensor, kv_cache: dict | None = None, *, attn_mask: Tensor | None = None) -> Tensor:
        attended = self.attn(self.norm1(x) if self.prenorm else x, kv_cache, attn_mask=attn_mask)
        x = x + attended if self.residual else attended
        if not self.prenorm:
            x = self.norm1(x)
        if self.mlp is not None:
            transformed = self.mlp(self.norm2(x) if self.prenorm else x)
            x = x + transformed if self.residual else transformed
            if not self.prenorm:
                x = self.norm2(x)
        return x
