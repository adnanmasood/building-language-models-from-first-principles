"""Explicit EOT packing and document-isolated attention masks."""
from collections.abc import Iterable, Sequence
import numpy as np
import torch


def pack_documents(documents: Iterable[Sequence[int]], eot_id: int = 0) -> np.ndarray:
    """Pack as [EOT], doc, [EOT], doc, [EOT] without duplicating starts.

    A terminal boundary is also the next document's initial input. Ordinary
    document tokens must not contain the reserved EOT ID.
    """
    pieces = [np.asarray([eot_id], dtype=np.int64)]
    for document in documents:
        values = np.asarray(document, dtype=np.int64)
        if values.ndim != 1 or (values < 0).any() or (values == eot_id).any():
            raise ValueError("documents must be one-dimensional ordinary token IDs")
        pieces.extend((values, np.asarray([eot_id], dtype=np.int64)))
    return np.concatenate(pieces)


def document_attention_mask(tokens: torch.Tensor, eot_id: int = 0) -> torch.Tensor:
    """Return [B,1,T,T] True-for-allowed block-diagonal causal attention."""
    if tokens.ndim != 2:
        raise ValueError("tokens must have shape [batch, time]")
    document_ids = (tokens == eot_id).long().cumsum(-1)
    same_document = document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)
    causal = torch.ones(tokens.shape[-1], tokens.shape[-1], device=tokens.device, dtype=torch.bool).tril()
    return (same_document & causal).unsqueeze(1)
