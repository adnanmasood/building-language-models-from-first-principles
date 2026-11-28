from collections.abc import Iterable, Sequence
import numpy as np
import torch
def pack_documents(documents: Iterable[Sequence[int]], eot_id: int = 0) -> np.ndarray:
    pieces = [np.asarray([eot_id], dtype=np.int64)]
    for document in documents:
        values = np.asarray(document, dtype=np.int64)
        if values.ndim != 1 or (values < 0).any() or (values == eot_id).any():
            raise ValueError("documents must be one-dimensional ordinary token IDs")
        pieces.extend((values, np.asarray([eot_id], dtype=np.int64)))
    return np.concatenate(pieces)
def document_attention_mask(tokens: torch.Tensor, eot_id: int = 0) -> torch.Tensor:
    if tokens.ndim != 2:
        raise ValueError("tokens must have shape [batch, time]")
    document_ids = (tokens == eot_id).long().cumsum(-1)
    same_document = document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)
    causal = torch.ones(tokens.shape[-1], tokens.shape[-1], device=tokens.device, dtype=torch.bool).tril()
    return (same_document & causal).unsqueeze(1)
EOT, A, B, C = 0, 10, 11, 12
stream = pack_documents([[A, B], [C]], eot_id=EOT)
x = torch.from_numpy(stream[:-1]).unsqueeze(0)
y = torch.from_numpy(stream[1:]).unsqueeze(0)
mask = document_attention_mask(x, eot_id=EOT)
rows = ["".join("1" if cell else "0" for cell in row) for row in mask[0, 0].tolist()]
assert stream.tolist() == [EOT, A, B, EOT, C, EOT]
assert x.tolist() == [[EOT, A, B, EOT, C]]
assert y.tolist() == [[A, B, EOT, C, EOT]]
assert tuple(mask.shape) == (1, 1, 5, 5)
assert rows == ["10000", "11000", "11100", "00010", "00011"]
print("inputs x:", x.tolist()[0])
print("targets y:", y.tolist()[0])
print("mask shape:", tuple(mask.shape))
print("mask rows:", rows)
