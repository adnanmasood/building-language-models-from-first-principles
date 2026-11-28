"""Common FP32/FP64 heldout BPB and zero-shot HellaSwag evaluation."""
import math
import json
import os
from pathlib import Path
import uuid
import torch
from torch.nn import functional as F


def evaluation_prefix(path):
    """Only complete, fsynced rows count; preserve any crash-truncated tail."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    boundary = data.rfind(b'\n') + 1
    complete, tail = data[:boundary], data[boundary:]
    rows = [json.loads(line) for line in complete.splitlines()]
    if [row['index'] for row in rows] != list(range(len(rows))):
        raise ValueError('evaluation ledger ordering differs')
    if tail:
        path.with_name(path.name+'.uncommitted-'+uuid.uuid4().hex).write_bytes(tail)
        with path.open('r+b') as file:
            file.truncate(boundary)
            file.flush()
            os.fsync(file.fileno())
    return rows


def document_windows(text, tokenizer, context=1024):
    sequence = [tokenizer.eot_token] + tokenizer.encode_ordinary(text) + [tokenizer.eot_token]
    total, scored, windows = len(sequence)-1, 0, []
    while scored < total:
        end = min(total, context if scored == 0 else scored + context//2)
        begin = max(0, end-context)
        windows.append((sequence[begin:end], sequence[begin+1:end+1], scored-begin))
        scored = end
    return windows


def choice_inputs(context, choices, tokenizer, limit=1024):
    prompt = tokenizer.encode_ordinary(context)
    continuation = [tokenizer.encode_ordinary(choice) for choice in choices]
    # Reserve the same context suffix for all four choices, without using labels.
    available = limit + 1 - max(len(s) for s in continuation)
    if available < 1 or any(not s for s in continuation):
        raise ValueError('choice too long or empty for the common evaluation limit')
    prompt = prompt[-available:] or [tokenizer.eot_token]
    result = []
    for tokens in continuation:
        sequence = prompt + tokens
        result.append((sequence[:-1], sequence[1:], len(prompt)-1))
    return result


def rank_choices(scores, choices):
    raw = max(range(len(scores)), key=lambda i: scores[i])
    normalized = max(range(len(scores)), key=lambda i: scores[i] / max(1, len(choices[i].removeprefix(' '))))
    return raw, normalized


@torch.no_grad()
def score_windows(model, windows, *, device='cuda', batch=2):
    """Forward FP32; selected-token logsumexp and losses FP64, bounded in chunks."""
    model.eval().float()
    scores = []
    for start in range(0, len(windows), batch):
        part = windows[start:start+batch]
        length = max(len(w[0]) for w in part)
        x = torch.full((len(part), length), 50256, dtype=torch.long, device=device)
        for row, (inputs, _, _) in enumerate(part):
            x[row, :len(inputs)] = torch.tensor(inputs, device=device)
        logits = model(x)
        for row, (_, labels, first) in enumerate(part):
            target = torch.tensor(labels[first:], device=device)
            total = torch.zeros((), dtype=torch.float64, device=device)
            for offset in range(0, len(target), 128):
                selected = logits[row, first+offset:first+offset+128][:len(target[offset:offset+128])].double()
                total += F.cross_entropy(selected, target[offset:offset+128], reduction='sum')
            value = total.item()
            if not math.isfinite(value):
                raise FloatingPointError('nonfinite evaluation loss')
            scores.append(-value)
        del logits
    return scores


def evaluate_bpb(model, texts, tokenizer, *, context=1024, device='cuda'):
    nll, targets, raw_bytes = 0., 0, 0
    pending = []
    for text in texts:
        pending.extend(document_windows(text, tokenizer, context))
        targets += len(tokenizer.encode_ordinary(text)) + 1
        raw_bytes += len(text.encode('utf-8'))
    actual = sum(len(y)-first for _, y, first in pending)
    if actual != targets:
        raise ValueError('evaluation target coverage mismatch')
    nll = -sum(score_windows(model, pending, device=device))
    return {'bpb': nll / math.log(2) / raw_bytes, 'nll_nats': nll, 'targets': targets,
            'source_bytes': raw_bytes, 'documents': len(texts), 'context': context, 'stride': context//2,
            'forward_precision': 'float32', 'loss_precision': 'float64',
            'framing': 'leading EOT context only; terminal EOT scored; denominator original UTF-8 bytes'}
