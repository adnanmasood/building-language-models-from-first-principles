"""A configurable causal decoder, including GPT-2-compatible choices."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import Tensor, nn
from .base import BaseLM, Sampler
from .positional import PositionalEncoding
from .transformer import TransformerBlock, make_norm


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.0
    bias: bool = True
    norm: str = "layernorm"
    norm_eps: float = 1e-5
    prenorm: bool = True
    position: str = "learned"
    activation: str = "gelu"
    d_ff: int | None = None
    n_kv_heads: int | None = None
    qk_norm: bool = False
    use_sdpa: bool = False
    tie_embeddings: bool = True
    residual: bool = True
    use_mlp: bool = True
    rope_base: float = 10000.0

    def to_dict(self) -> dict:
        return asdict(self)


class GPT(BaseLM):
    def __init__(self, config: GPTConfig):
        super().__init__()
        if min(config.vocab_size, config.context_length, config.d_model, config.n_layers) < 1:
            raise ValueError("vocabulary, context, width, and depth must be positive")
        self.config, self.context_length = config, config.context_length
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position = PositionalEncoding(config.d_model, config.context_length, config.position)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(
            config.d_model, config.n_heads, d_ff=config.d_ff, norm=config.norm,
            norm_eps=config.norm_eps, prenorm=config.prenorm, activation=config.activation,
            bias=config.bias, dropout=config.dropout, residual=config.residual, use_mlp=config.use_mlp,
            n_kv_heads=config.n_kv_heads, qk_norm=config.qk_norm, use_sdpa=config.use_sdpa,
            rope=config.position == "rope", rope_base=config.rope_base)
            for _ in range(config.n_layers)])
        self.final_norm = make_norm(config.d_model, config.norm, config.norm_eps) if config.prenorm else nn.Identity()
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, std=0.02 / math.sqrt(2 * config.n_layers))
            if block.mlp is not None:
                nn.init.normal_(block.mlp.down.weight, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def new_cache(self) -> list[dict]:
        return [{} for _ in self.blocks]

    def forward(self, tokens: Tensor, kv_cache: list[dict] | None = None,
                *, attn_mask: Tensor | None = None) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("tokens must be nonempty [batch,time]")
        if kv_cache is not None and len(kv_cache) != len(self.blocks):
            raise ValueError("one cache dictionary is required per layer")
        if kv_cache is not None:
            if self.training:
                raise ValueError("KV caches are inference-only; call eval() first")
            expected_dtype = self.token_embedding.weight.dtype
            if expected_dtype != torch.float64 and torch.is_autocast_enabled(tokens.device.type):
                expected_dtype = torch.get_autocast_dtype(tokens.device.type)
            # Validate every layer before any cache is appended. A malformed
            # later layer must not leave earlier layers partially advanced.
            for cache, block in zip(kv_cache, self.blocks):
                if not isinstance(cache, dict) or ('k' in cache) != ('v' in cache):
                    raise ValueError("each cache requires both K and V, or neither")
                if 'k' not in cache:
                    continue
                k, v = cache['k'], cache['v']
                if not isinstance(k, Tensor) or not isinstance(v, Tensor) or k.ndim != 4 or v.shape != k.shape:
                    raise ValueError("cached K and V must have equal [batch,heads,time,head_dim] shapes")
                if k.shape[0] != tokens.shape[0] or k.shape[1] != block.attn.n_kv_heads or k.shape[3] != block.attn.head_dim:
                    raise ValueError("cache batch/head shape does not match model input")
                if k.device != tokens.device or v.device != tokens.device or k.dtype != expected_dtype or v.dtype != expected_dtype:
                    raise ValueError("cache device/dtype does not match model computation")
        offset = kv_cache[0]["k"].shape[-2] if kv_cache is not None and "k" in kv_cache[0] else 0
        if offset + tokens.shape[1] > self.context_length:
            raise ValueError("context length exceeded; start a fresh window/cache")
        if kv_cache is not None:
            lengths = [c["k"].shape[-2] if "k" in c else 0 for c in kv_cache]
            if len(set(lengths)) != 1:
                raise ValueError("layer caches have inconsistent lengths")
        x = self.dropout(self.position(self.token_embedding(tokens), offset))
        for i, block in enumerate(self.blocks):
            x = block(x, None if kv_cache is None else kv_cache[i], attn_mask=attn_mask)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def generate_cached(self, prompt_ids: list[int], max_new_tokens: int,
                        sampler: Sampler | None = None) -> list[int]:
        if not prompt_ids or max_new_tokens < 0:
            raise ValueError("provide a nonempty prompt and nonnegative token count")
        if len(prompt_ids) + max(0, max_new_tokens - 1) > self.context_length:
            raise ValueError("cached generation exceeds fixed context; use a shorter prompt or generation")
        if max_new_tokens == 0:
            return list(prompt_ids)
        sampler = sampler or Sampler()
        device = self.token_embedding.weight.device
        generator = torch.Generator(device=device).manual_seed(sampler.seed)
        result, cache = list(prompt_ids), self.new_cache()
        was_training = self.training
        self.eval()
        try:
            tokens = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            for _ in range(max_new_tokens):
                logits = self(tokens, cache)[:, -1]
                tokens = sampler.sample(logits, generator)
                result.append(tokens.item())
        finally:
            self.train(was_training)
        return result
