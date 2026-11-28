"""Attention as averaging, content weighting, and learned Q/K/V projections."""
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .positional import apply_rope
from .base import BaseLM


def causal_mask(query_length: int, key_length: int, *, offset: int = 0, device=None) -> Tensor:
    """True means visible; query positions start at offset in the key sequence."""
    q = torch.arange(offset, offset + query_length, device=device)
    k = torch.arange(key_length, device=device)
    return k[None, :] <= q[:, None]


def explicit_attention(q: Tensor, k: Tensor, v: Tensor, *, mask: Tensor | None = None,
                       scale: float | None = None, dropout: float = 0.0,
                       training: bool = False) -> tuple[Tensor, Tensor]:
    """Mask semantics match SDPA: boolean True permits attention."""
    scores = q @ k.transpose(-2, -1) * (scale if scale is not None else q.shape[-1] ** -0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask.to(scores.dtype)
    valid_row = torch.isfinite(scores).any(dim=-1, keepdim=True)
    weights = torch.softmax(scores.masked_fill(~valid_row, 0), dim=-1).masked_fill(~valid_row, 0)
    weights = F.dropout(weights, p=dropout, training=training)
    return weights @ v, weights


class CausalAvg(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        length = x.shape[-2]
        weights = torch.ones(length, length, device=x.device, dtype=x.dtype).tril()
        weights = weights / weights.sum(-1, keepdim=True)
        return weights @ x


class DotAttention(nn.Module):
    def __init__(self, causal: bool = True, scaled: bool = True):
        super().__init__()
        self.causal, self.scaled = causal, scaled

    def forward(self, x: Tensor, *, return_weights: bool = False):
        mask = causal_mask(x.shape[-2], x.shape[-2], device=x.device) if self.causal else None
        out, weights = explicit_attention(x, x, x, mask=mask,
                                           scale=None if self.scaled else 1.0)
        return (out, weights) if return_weights else out


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 1, *, n_kv_heads: int | None = None,
                 bias: bool = True, dropout: float = 0.0, causal: bool = True,
                 use_sdpa: bool = False, rope: bool = False, rope_base: float = 10000.0,
                 qk_norm: bool = False, norm_eps: float = 1e-5):
        super().__init__()
        n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if n_heads < 1 or n_kv_heads < 1 or d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must divide into heads; query heads must divide into KV groups")
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        if rope and self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        self.dropout, self.causal, self.use_sdpa = dropout, causal, use_sdpa
        self.rope, self.rope_base, self.qk_norm, self.norm_eps = rope, rope_base, qk_norm, norm_eps
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)
        # The QK-norm variant is explicitly RMS normalization per head, with learned scales.
        self.q_scale = nn.Parameter(torch.ones(self.head_dim)) if qk_norm else None
        self.k_scale = nn.Parameter(torch.ones(self.head_dim)) if qk_norm else None

    def _normalize(self, x: Tensor, weight: Tensor) -> Tensor:
        work = x if x.dtype == torch.float64 else x.float()
        normalized = work * torch.rsqrt(work.pow(2).mean(-1, keepdim=True) + self.norm_eps)
        return (normalized * weight).to(x.dtype)

    def forward(self, x: Tensor, kv_cache: dict | None = None, *,
                attn_mask: Tensor | None = None, return_weights: bool = False):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        offset = kv_cache["k"].shape[-2] if kv_cache is not None and "k" in kv_cache else 0
        if self.qk_norm:
            q, k = self._normalize(q, self.q_scale), self._normalize(k, self.k_scale)
        if self.rope:
            q, k = apply_rope(q, offset=offset, base=self.rope_base), apply_rope(k, offset=offset, base=self.rope_base)
        if kv_cache is not None:
            if self.training:
                raise ValueError("KV caches are inference-only; call eval() first")
            if "k" in kv_cache:
                if kv_cache["k"].shape[:2] != k.shape[:2]:
                    raise ValueError("cache batch/head shape does not match input")
                k, v = torch.cat((kv_cache["k"], k), -2), torch.cat((kv_cache["v"], v), -2)
            kv_cache["k"], kv_cache["v"] = k.detach(), v.detach()
        # Cache stores compact KV heads; expansion is only for the attention computation.
        repeats = self.n_heads // self.n_kv_heads
        if repeats != 1:
            k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        mask = causal_mask(length, k.shape[-2], offset=offset, device=x.device) if self.causal else None
        if attn_mask is not None:
            if mask is None:
                mask = attn_mask
            elif attn_mask.dtype == torch.bool:
                mask = mask & attn_mask
            else:
                mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill(~mask, -torch.inf) + attn_mask
        if self.use_sdpa and not return_weights:
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                         dropout_p=self.dropout if self.training else 0.0, is_causal=False)
            weights = None
        else:
            attended, weights = explicit_attention(q, k, v, mask=mask,
                                                    dropout=self.dropout, training=self.training)
        out = self.resid_dropout(self.out_proj(attended.transpose(1, 2).reshape(batch, length, self.d_model)))
        return (out, weights) if return_weights else out


MultiHeadAttention = CausalSelfAttention


class AttentionLM(BaseLM):
    """Part 5 language model: embeddings, one attention operation, vocabulary head.

    Deliberately has no positions, residual stack, or per-token nonlinear MLP.
    `stage` isolates averaging, symmetric content scores, or separate Q/K/V.
    """
    def __init__(self, vocab_size: int, d_model: int = 32, context_length: int = 128,
                 stage: str = "qkv", scaled: bool = True):
        super().__init__()
        self.context_length = context_length
        self.embedding = nn.Embedding(vocab_size, d_model)
        if stage == "average":
            self.attention = CausalAvg()
        elif stage == "dot":
            self.attention = DotAttention(scaled=scaled)
        elif stage == "qkv":
            self.attention = CausalSelfAttention(d_model)
        else:
            raise ValueError("stage must be average, dot, or qkv")
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        if kv_cache is not None:
            raise ValueError("the educational Part 5 wrapper does not use a generation cache")
        if tokens.ndim != 2 or tokens.shape[1] > self.context_length:
            raise ValueError("expected [batch,time] within context length")
        return self.head(self.attention(self.embedding(tokens)))
