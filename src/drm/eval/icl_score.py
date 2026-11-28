"""Position-specific causal losses within individual contiguous documents."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def icl_score(model, documents, *, positions: tuple[int, int] = (50, 500),
              minimum_length: int = 600, bos_id: int = 0) -> dict:
    """Positions are 1-based target indices. Negative late-minus-early is improvement.

    Each target is scored from its real preceding document tokens, cropped only
    to the model's context limit. No packed-document crossings or future tokens.
    """
    early, late = positions
    if early < 1 or late <= early or minimum_length < late:
        raise ValueError("require 1 <= early < late <= minimum_length")
    device = next(model.parameters()).device
    limit = getattr(model, "context_length", None)
    was_training = model.training
    model.eval()
    records, skipped = [], 0
    try:
        for index, document in enumerate(documents):
            ids = list(document)
            if len(ids) < minimum_length:
                skipped += 1
                continue
            if bos_id in ids:
                raise ValueError("pass individual document content without embedded boundary tokens")
            losses = []
            for position in positions:
                context = [bos_id] + ids[:position - 1]
                context = context[-limit:] if limit is not None else context
                x = torch.tensor([context], dtype=torch.long, device=device)
                logits = model(x)[:, -1]
                target = torch.tensor([ids[position - 1]], device=device)
                losses.append(float(F.cross_entropy(logits, target).item()))
            records.append({"document_index": index, "length": len(ids),
                            "early_loss": losses[0], "late_loss": losses[1],
                            "late_minus_early": losses[1] - losses[0]})
    finally:
        model.train(was_training)
    if not records:
        raise ValueError("no eligible contiguous documents")
    delta = sum(row["late_minus_early"] for row in records) / len(records)
    return {"positions_1_based": list(positions), "minimum_length": minimum_length,
            "context_tokens": limit, "documents_scored": len(records), "documents_skipped": skipped,
            "mean_late_minus_early_nats": delta, "mean_loss_reduction_nats": -delta,
            "records": records}
