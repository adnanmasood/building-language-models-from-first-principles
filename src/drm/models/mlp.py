"""Neural bigram and Bengio-style fixed-context language models."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .base import BaseLM


class BigramNN(BaseLM):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size, self.context_length = vocab_size, 1
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.table.weight)

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        return self.table(tokens)

    def count_objective(self, counts: Tensor, add_k: float = 0.0) -> Tensor:
        """Exact count-weighted likelihood, optionally with pseudocounts.

        This explicitly matches an add-k target; ordinary unsmoothed training
        does not magically recover add-k probabilities.
        """
        if add_k < 0 or counts.shape != self.table.weight.shape or (counts < 0).any():
            raise ValueError("invalid counts or smoothing")
        weights = counts.to(self.table.weight) + add_k
        if weights.sum() == 0:
            raise ValueError("objective has no observations")
        return -(weights * F.log_softmax(self.table.weight, dim=-1)).sum() / weights.sum()


class MLPLM(BaseLM):
    def __init__(self, vocab_size: int, context_k: int = 3, d_emb: int = 16,
                 d_hidden: int = 64, activation: str = "tanh", eot_id: int = 0):
        super().__init__()
        if min(vocab_size, context_k, d_emb, d_hidden) < 1 or activation not in {"tanh", "relu"}:
            raise ValueError("invalid MLP dimensions or activation")
        self.vocab_size, self.context_length, self.context_k = vocab_size, context_k, context_k
        self.eot_id, self.activation_name = eot_id, activation
        self.embedding = nn.Embedding(vocab_size, d_emb)
        self.hidden = nn.Linear(context_k * d_emb, d_hidden)
        self.output = nn.Linear(d_hidden, vocab_size)
        nn.init.normal_(self.embedding.weight, std=0.1)
        if activation == "relu":
            nn.init.kaiming_normal_(self.hidden.weight, nonlinearity="relu")
        else:
            nn.init.xavier_normal_(self.hidden.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_normal_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def contexts(self, tokens: Tensor) -> Tensor:
        """Return left-padded contexts, including the current input token."""
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, time]")
        padded = F.pad(tokens, (self.context_k - 1, 0), value=self.eot_id)
        contexts = padded.unfold(1, self.context_k, 1)
        # A boundary resets context even in a packed stream of documents.
        positions = torch.arange(self.context_k, device=tokens.device)
        last_boundary = torch.where(contexts == self.eot_id, positions, -1).amax(-1, keepdim=True)
        return contexts.masked_fill(positions < last_boundary, self.eot_id)

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        embedded = self.embedding(self.contexts(tokens)).flatten(-2)
        hidden = self.hidden(embedded)
        hidden = torch.tanh(hidden) if self.activation_name == "tanh" else F.relu(hidden)
        return self.output(hidden)
