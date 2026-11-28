"""The single-head, position-free path taught in Part 5."""
import torch
from torch import nn
from .attention import causal_mask, explicit_attention


class SingleHeadAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x, *, return_weights=False):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        mask = causal_mask(x.shape[1], x.shape[1], device=x.device)
        mixed, weights = explicit_attention(q, k, v, mask=mask)
        output = self.out_proj(mixed)
        return (output, weights) if return_weights else output
