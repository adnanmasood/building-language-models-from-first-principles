"""Count language models, including interpolated absolute-discount Kneser–Ney.

``fit`` accepts documents without boundary IDs. EOT is both the initial context
and the final prediction. Unobserved rows of an unsmoothed bigram use a uniform
distribution; unseen outcomes of observed rows retain zero probability.
"""
from collections import Counter, defaultdict, OrderedDict
from collections.abc import Iterable, Sequence
import math
import torch
from torch import Tensor
from .base import BaseLM


def _documents(documents: Iterable[Sequence[int]], vocab_size: int, eot_id: int):
    any_document = False
    for document in documents:
        any_document = True
        ids = [int(i) for i in document]
        if any(i < 0 or i >= vocab_size or i == eot_id for i in ids):
            raise ValueError("documents must contain valid ordinary token IDs, without EOT")
        yield ids
    if not any_document:
        raise ValueError("fit requires at least one document")


class Unigram(BaseLM):
    def __init__(self, vocab_size: int, eot_id: int = 0):
        super().__init__()
        if vocab_size < 1 or not 0 <= eot_id < vocab_size:
            raise ValueError("invalid vocabulary or EOT ID")
        self.vocab_size, self.eot_id = vocab_size, eot_id
        self.context_length = 1
        self.register_buffer("counts", torch.zeros(vocab_size, dtype=torch.float64))
        self.register_buffer("probs", torch.full((vocab_size,), 1 / vocab_size, dtype=torch.float64))

    def fit(self, documents: Iterable[Sequence[int]]):
        self.counts.zero_()
        for doc in _documents(documents, self.vocab_size, self.eot_id):
            ids = torch.tensor(doc + [self.eot_id], device=self.counts.device)
            self.counts.add_(torch.bincount(ids, minlength=self.vocab_size))
        self.probs.copy_(self.counts / self.counts.sum())
        return self

    def probabilities(self, history: Sequence[int] = ()) -> Tensor:
        return self.probs.clone()

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, time]")
        return self.probs.log().expand(*tokens.shape, self.vocab_size)

    def num_params(self, include_embeddings: bool = True) -> int:
        return self.vocab_size


class Bigram(BaseLM):
    def __init__(self, vocab_size: int, add_k: float = 0.0, eot_id: int = 0):
        super().__init__()
        if vocab_size < 1 or not 0 <= eot_id < vocab_size or add_k < 0:
            raise ValueError("invalid vocabulary, boundary ID, or smoothing")
        self.vocab_size, self.eot_id, self.add_k = vocab_size, eot_id, float(add_k)
        self.context_length = 1
        self.register_buffer("counts", torch.zeros(vocab_size, vocab_size, dtype=torch.float64))
        self.register_buffer("probs", torch.full_like(self.counts, 1 / vocab_size))

    def fit(self, documents: Iterable[Sequence[int]]):
        self.counts.zero_()
        for doc in _documents(documents, self.vocab_size, self.eot_id):
            ids = torch.tensor([self.eot_id] + doc + [self.eot_id], device=self.counts.device)
            flat = ids[:-1] * self.vocab_size + ids[1:]
            self.counts.add_(torch.bincount(flat, minlength=self.vocab_size ** 2).reshape_as(self.counts))
        smoothed = self.counts + self.add_k
        totals = smoothed.sum(-1, keepdim=True)
        self.probs.copy_(torch.where(totals > 0, smoothed / totals.clamp_min(1e-300),
                                     torch.full_like(smoothed, 1 / self.vocab_size)))
        return self

    def probabilities(self, history: Sequence[int] = ()) -> Tensor:
        last = int(history[-1]) if len(history) else self.eot_id
        if not 0 <= last < self.vocab_size:
            raise ValueError("history token outside vocabulary")
        return self.probs[last].clone()

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, time]")
        return self.probs[tokens].log()

    def num_params(self, include_embeddings: bool = True) -> int:
        return self.vocab_size ** 2


class AddKBigram(Bigram):
    def __init__(self, vocab_size: int, k: float = 1.0, eot_id: int = 0):
        if k <= 0:
            raise ValueError("AddKBigram requires k > 0")
        super().__init__(vocab_size, add_k=k, eot_id=eot_id)


class KneserNey(BaseLM):
    """Interpolated KN with one fixed discount, not modified multi-discount KN.

    The highest order uses occurrence counts. Each lower order uses distinct
    predecessor counts; its unigram distribution therefore models continuation
    diversity rather than raw token frequency. Padding consists of order-1 EOT
    tokens and does not become an extra prediction target.
    """
    def __init__(self, vocab_size: int, order: int = 5, discount: float = 0.75,
                 eot_id: int = 0):
        super().__init__()
        if vocab_size < 1 or order < 1 or not 0 < discount < 1 or not 0 <= eot_id < vocab_size:
            raise ValueError("invalid vocabulary, order, discount, or EOT ID")
        self.vocab_size, self.order = vocab_size, order
        self.discount, self.eot_id = float(discount), eot_id
        self.context_length = max(1, order - 1)
        self.register_buffer("base_probs", torch.full((vocab_size,), 1 / vocab_size, dtype=torch.float64))
        self.tables: dict[int, dict[tuple[int, ...], Counter]] = {}
        self._cache: OrderedDict[tuple[int, ...], Tensor] = OrderedDict()

    def fit(self, documents: Iterable[Sequence[int]]):
        raw = {n: Counter() for n in range(1, self.order + 1)}
        for doc in _documents(documents, self.vocab_size, self.eot_id):
            history = [self.eot_id] * max(1, self.order - 1)
            for token in doc + [self.eot_id]:
                for n in range(1, self.order + 1):
                    key = tuple(history[-(n - 1):]) + (token,) if n > 1 else (token,)
                    raw[n][key] += 1
                history.append(token)
        effective = {self.order: raw[self.order]}
        for n in range(self.order - 1, 0, -1):
            # Each distinct (predecessor, suffix) contributes one continuation.
            effective[n] = Counter(gram[1:] for gram in raw[n + 1])
        base = torch.zeros_like(self.base_probs)
        for (token,), count in effective[1].items():
            base[token] = count
        # The separately named open-vocabulary variant adds a declared prior at
        # this base distribution. Classic KN has no prior and retains its zeros.
        base.add_(getattr(self, "continuation_alpha", 0.0))
        self.base_probs.copy_(base / base.sum())
        self.tables = {}
        for n in range(2, self.order + 1):
            rows = defaultdict(Counter)
            for gram, count in effective[n].items():
                rows[gram[:-1]][gram[-1]] = count
            self.tables[n] = dict(rows)
        self._cache.clear()
        return self

    def _distribution(self, history: tuple[int, ...]) -> Tensor:
        if not history:
            return self.base_probs.clone()
        lower = self._distribution(history[1:])
        row = self.tables.get(len(history) + 1, {}).get(history)
        if not row:
            return lower
        total = sum(row.values())
        result = lower * (self.discount * len(row) / total)
        for token, count in row.items():
            result[token] += max(count - self.discount, 0) / total
        return result

    def probabilities(self, history: Sequence[int] = ()) -> Tensor:
        key = tuple(int(i) for i in history[-(self.order - 1):]) if self.order > 1 else ()
        if any(i < 0 or i >= self.vocab_size for i in key):
            raise ValueError("history token outside vocabulary")
        # A short history denotes the start of a document, hence left padding.
        key = (self.eot_id,) * (self.order - 1 - len(key)) + key
        if key not in self._cache:
            self._cache[key] = self._distribution(key)
            if len(self._cache) > 8192:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return self._cache[key].clone()

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, time]")
        batches = []
        for document in tokens.detach().cpu().tolist():
            history = []
            rows = []
            for token in document:
                if token == self.eot_id:
                    history = []
                history.append(token)
                rows.append(self.probabilities(history))
            batches.append(torch.stack(rows) if rows else self.base_probs.new_empty((0, self.vocab_size)))
        return torch.stack(batches).log()

    def get_extra_state(self):
        return {"tables": {n: {h: dict(row) for h, row in rows.items()}
                           for n, rows in self.tables.items()}}

    def set_extra_state(self, state):
        self.tables = state["tables"]
        self._cache.clear()

    def _apply(self, fn, recurse=True):
        self._cache.clear()
        return super()._apply(fn, recurse=recurse)

    def num_params(self, include_embeddings: bool = True) -> int:
        return self.vocab_size + sum(len(row) for rows in self.tables.values() for row in rows.values())


class OpenVocabKneserNey(KneserNey):
    """KN interpolation with an explicit symmetric continuation prior.

    This extension is not classic Kneser–Ney. Its base probability is
    ``(continuations[token] + alpha) / (total_continuations + alpha * V)``.
    Every tokenizer ID, including unseen byte-fallback outcomes, therefore has
    positive probability. Choose alpha before held-out evaluation and report it;
    no log-probability floor or held-out-derived vocabulary is introduced.
    """
    def __init__(self, vocab_size: int, order: int = 5, discount: float = 0.75,
                 eot_id: int = 0, continuation_alpha: float = 0.1):
        if not math.isfinite(continuation_alpha) or continuation_alpha <= 0:
            raise ValueError("open-vocabulary KN requires a finite continuation_alpha > 0")
        super().__init__(vocab_size, order, discount, eot_id)
        self.continuation_alpha = float(continuation_alpha)
