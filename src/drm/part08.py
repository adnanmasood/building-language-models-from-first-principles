"""Part 8 contract, document-isolated attention, and a non-repeating shard cursor.

The inherited GPT implementation and its parameter names remain canonical.
Packed EOT starts the next document's input; the preceding ordinary token scores
the terminal EOT. Every input position has exactly one scored next-token target.
Learned positions are sequence-local (0..2047), including packed documents.
"""
from dataclasses import dataclass
import bisect
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .models.gpt import GPT, GPTConfig
from .models.attention import CausalSelfAttention
from .data.pack import document_attention_mask
from .data.shard import file_sha256
from .eval.contamination import ngram_hashes
from .train.schedule import cosine_lr

HORIZON = 19109
STOP_UPDATE = 3815
TARGETS_PER_UPDATE = 131072
EOT = 50256


def canonical_config(context: int = 2048) -> GPTConfig:
    return GPTConfig(50257, context_length=context, d_model=768, n_layers=12,
                     n_heads=12, d_ff=3072, dropout=0., activation='gelu_new',
                     use_sdpa=True, tie_embeddings=True)


def lr_for(step: int) -> float:
    return cosine_lr(step, learning_rate=.0006, total_steps=HORIZON,
                     warmup_steps=100, min_lr_ratio=.1)


def optimizer_for(model: torch.nn.Module, *, fused: bool = False) -> torch.optim.Optimizer:
    params = list(model.parameters())
    return torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': .1},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.}],
        lr=.0006, betas=(.9, .999), eps=1e-8, fused=fused, foreach=False)


@dataclass
class Layout:
    backend: str
    dense: torch.Tensor | None = None
    cu: torch.Tensor | None = None
    max_length: int = 0
    block_mask: object | None = None


def attention_layout(x: torch.Tensor, eot: int, device: str | torch.device,
                     backend: str) -> Layout:
    """Layout constructed once per microbatch, shared across all 12 layers."""
    if backend == 'sdpa':
        return Layout(backend, dense=document_attention_mask(x.to(device), eot))
    if backend == 'varlen':
        # CPU preparation avoids data-dependent device synchronization in each layer.
        raw = x.detach().cpu().numpy()
        batch, length = raw.shape
        cuts = np.flatnonzero(raw.reshape(-1) == eot)
        cuts = np.unique(np.concatenate((cuts, np.arange(batch + 1) * length))).astype(np.int32)
        return Layout(backend, cu=torch.from_numpy(cuts).to(device),
                      max_length=int(np.diff(cuts).max()))
    if backend == 'flex':
        from torch.nn.attention.flex_attention import create_block_mask
        doc = (x.to(device) == eot).long().cumsum(-1)
        def mask(b, h, q, k):
            return (q >= k) & (doc[b, q] == doc[b, k])
        block = create_block_mask(mask, x.shape[0], None, x.shape[1], x.shape[1],
                                  device=device, _compile=True)
        return Layout(backend, block_mask=block)
    raise ValueError('unknown attention backend')


class Part08Attention(CausalSelfAttention):
    def forward(self, x, kv_cache=None, *, attn_mask=None, return_weights=False):
        if not isinstance(attn_mask, Layout) or attn_mask.backend == 'sdpa':
            dense = attn_mask.dense if isinstance(attn_mask, Layout) else attn_mask
            return super().forward(x, kv_cache, attn_mask=dense, return_weights=return_weights)
        if kv_cache is not None or return_weights or self.dropout:
            raise ValueError('packed optimized attention requires zero dropout and no KV cache')
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim)
        if attn_mask.backend == 'varlen':
            from torch.nn.attention.varlen import varlen_attn
            out = varlen_attn(q.reshape(-1, self.n_heads, self.head_dim),
                k.reshape(-1, self.n_heads, self.head_dim), v.reshape(-1, self.n_heads, self.head_dim),
                attn_mask.cu, attn_mask.cu, attn_mask.max_length, attn_mask.max_length,
                window_size=(-1, 0))
        elif attn_mask.backend == 'flex':
            from torch.nn.attention.flex_attention import flex_attention
            out = flex_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                  block_mask=attn_mask.block_mask).transpose(1, 2)
        else:
            raise ValueError('unknown attention backend')
        return self.out_proj(out.reshape(b, t, self.d_model))


class Part08GPT(GPT):
    def __init__(self, config: GPTConfig, *, backend: str = 'sdpa'):
        super().__init__(config)
        self.backend = backend
        for block in self.blocks:
            # Same fields, same weights, same state keys; only dispatch changes.
            block.attn.__class__ = Part08Attention

    def hidden(self, tokens: torch.Tensor, layout: Layout) -> torch.Tensor:
        x = self.dropout(self.position(self.token_embedding(tokens)))
        for block in self.blocks:
            x = block(x, attn_mask=layout)
        return self.final_norm(x)


class FixedStream:
    """No epochs or implicit wrap; updates consume each input/target pair once."""
    def __init__(self, manifest: str | Path, *, verify: bool = True):
        self.path = Path(manifest)
        self.manifest = json.loads(self.path.read_text())
        self.fingerprint = file_sha256(self.path)
        self.eot_id = self.manifest['eot_id']
        self.arrays, self.offsets = [], [0]
        for record in self.manifest['shards']:
            path = self.path.parent / record['file']
            if path.stat().st_size != record['tokens'] * 2:
                raise ValueError('shard size mismatch')
            if verify and file_sha256(path) != record['sha256']:
                raise ValueError('shard checksum mismatch')
            self.arrays.append(np.memmap(path, mode='r', dtype='<u2'))
            self.offsets.append(self.offsets[-1] + record['tokens'])
        if self.offsets[-1] != self.manifest['tokens']:
            raise ValueError('manifest token count mismatch')
        self.cursor = 0

    def read(self, start: int, count: int) -> np.ndarray:
        if start < 0 or start + count > self.offsets[-1]:
            raise ValueError('dataset exhausted; repetition is forbidden')
        result = np.empty(count, dtype=np.int64)
        written = 0
        while written < count:
            index = bisect.bisect_right(self.offsets, start + written) - 1
            offset = start + written - self.offsets[index]
            take = min(count - written, len(self.arrays[index]) - offset)
            result[written:written+take] = self.arrays[index][offset:offset+take]
            written += take
        return result

    def next_batch(self, batch: int, context: int) -> tuple[torch.Tensor, torch.Tensor]:
        if min(batch, context) < 1:
            raise ValueError('positive batch and context required')
        raw = self.read(self.cursor, batch * context + 1)
        self.cursor += batch * context
        return torch.from_numpy(raw[:-1].reshape(batch, context).copy()), torch.from_numpy(raw[1:].reshape(batch, context).copy())

    def state_dict(self) -> dict:
        return {'manifest_sha256': self.fingerprint, 'cursor': self.cursor, 'epochs': 0}

    def load_state_dict(self, state: dict) -> None:
        if state['manifest_sha256'] != self.fingerprint or state.get('epochs', 0) != 0:
            raise ValueError('dataset identity or repetition mismatch')
        if not 0 <= state['cursor'] < self.offsets[-1]:
            raise ValueError('invalid cursor')
        self.cursor = state['cursor']


def clean_hellaswag(text: str) -> str:
    text = text.strip().replace(' [title]', '. ')
    text = re.sub(r'\[.*?\]', '', text)
    return text.replace('  ', ' ')


def hellaswag_fields(row: dict) -> tuple[str, list[str], int]:
    context = row['ctx_a'] + ' ' + row['ctx_b'].capitalize()
    context = clean_hellaswag(row['activity_label'] + ': ' + context)
    return context, [' ' + clean_hellaswag(s) for s in row['endings']], int(row['label'])


def overlap_matches(text: str, grams: set[bytes]) -> int:
    return len(ngram_hashes(text, 13) & grams)
