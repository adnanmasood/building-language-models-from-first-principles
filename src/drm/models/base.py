"""Shared causal language-model contract; logits predict the next token."""
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Sampler:
    temperature: float = 0.8
    top_k: int | None = None
    top_p: float = 1.0
    seed: int = 42

    def sample(self, logits: Tensor, generator: torch.Generator) -> Tensor:
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("temperature must be nonnegative and top_p in (0, 1]")
        if self.temperature == 0:
            return logits.argmax(-1, keepdim=True)
        scores = logits / self.temperature
        if self.top_k is not None:
            if self.top_k < 1:
                raise ValueError("top_k must be positive")
            k = min(self.top_k, scores.shape[-1])
            scores = scores.masked_fill(scores < scores.topk(k).values[..., -1:], -torch.inf)
        if self.top_p < 1:
            values, indices = scores.sort(descending=True)
            remove = values.softmax(-1).cumsum(-1) - values.softmax(-1) >= self.top_p
            values = values.masked_fill(remove, -torch.inf)
            scores = torch.full_like(scores, -torch.inf).scatter(-1, indices, values)
        return torch.multinomial(scores.softmax(-1), 1, generator=generator)


class BaseLM(nn.Module):
    context_length: int | None = None

    def loss(self, tokens: Tensor, targets: Tensor) -> Tensor:
        logits = self(tokens)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    def num_params(self, include_embeddings: bool = True) -> int:
        excluded = set()
        if not include_embeddings:
            for module in self.modules():
                if isinstance(module, nn.Embedding):
                    excluded.update(id(p) for p in module.parameters())
        return sum(p.numel() for p in self.parameters() if id(p) not in excluded)

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int,
                 sampler: Sampler | None = None) -> list[int]:
        if not prompt_ids or max_new_tokens < 0:
            raise ValueError("provide a nonempty prompt and nonnegative token count")
        sampler = sampler or Sampler()
        device = next(self.parameters(), next(self.buffers(), torch.empty(0))).device
        generator = torch.Generator(device=device).manual_seed(sampler.seed)
        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                context = tokens if self.context_length is None else tokens[:, -self.context_length:]
                nxt = sampler.sample(self(context)[:, -1], generator)
                tokens = torch.cat((tokens, nxt), dim=1)
        finally:
            self.train(was_training)
        return tokens[0].tolist()

