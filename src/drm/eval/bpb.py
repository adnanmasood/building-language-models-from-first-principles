"""Score every content/EOT target once, using actual raw UTF-8 bytes."""
import math
import torch
from torch.nn import functional as F


@torch.no_grad()
def evaluate_bpb(model, tokenizer, documents, context_length=None, stride=None, device=None):
    context_length = context_length or getattr(model, 'context_length', None)
    if context_length is not None and context_length < 1:
        raise ValueError('context_length must be positive')
    if stride is not None and (stride < 1 or (context_length and stride > context_length)):
        raise ValueError('stride must be between one and context_length')
    device = device or next(model.parameters(), next(model.buffers(), torch.empty(0))).device
    was_training = model.training
    model.eval()
    nll, byte_count, token_count, doc_count = 0.0, 0, 0, 0
    try:
        for document in documents:
            ids = [tokenizer.eot_id] + tokenizer.encode(document) + [tokenizer.eot_id]
            byte_count += len(document.encode('utf-8'))
            targets = len(ids) - 1
            window = context_length or targets
            step = stride or max(1, window // 2)
            scored = 0
            while scored < targets:
                end = min(targets, window if scored == 0 else scored + step)
                begin = max(0, end - window)
                x = torch.tensor([ids[begin:end]], dtype=torch.long, device=device)
                y = torch.tensor(ids[begin + 1:end + 1], dtype=torch.long, device=device)
                logits = model(x)[0]
                first = scored - begin
                losses = F.cross_entropy(logits[first:].double(), y[first:], reduction='sum')
                nll += float(losses.cpu())
                token_count += end - scored
                scored = end
            doc_count += 1
    finally:
        model.train(was_training)
    if byte_count == 0:
        raise ValueError('bits per byte requires nonempty raw content')
    return {'bpb': nll / (math.log(2) * byte_count), 'nll_nats': nll,
            'bytes_scored': byte_count, 'targets_scored': token_count,
            'documents_scored': doc_count, 'includes_terminal_eot': True,
            'context_length': context_length, 'stride': stride or (max(1, context_length // 2) if context_length else None)}

