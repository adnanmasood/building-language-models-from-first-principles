"""A local causal attention experiment, separate from the dense scaling ladder."""
import torch
from torch import Tensor


def banded_causal_mask(length: int, window: int, *, offset: int = 0,
                       key_length: int | None = None, device=None) -> Tensor:
    if length < 1 or window < 1 or offset < 0:
        raise ValueError("positive length/window and nonnegative offset required")
    key_length = offset + length if key_length is None else key_length
    q = torch.arange(offset, offset + length, device=device)[:, None]
    k = torch.arange(key_length, device=device)[None, :]
    return (k <= q) & (k > q - window)


def alternating_attention_mask(length: int, window: int, layer_index: int, *, device=None) -> Tensor:
    return banded_causal_mask(length, length if layer_index % 2 == 0 else window, device=device)
