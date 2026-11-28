"""Dense educational scaling configurations, not a GPT-3 checkpoint replica.

Model labels are approximate size classes. Actual total counts govern budgets.
The historical alternating sparse mask is a separate controlled experiment.
"""
from .gpt import GPTConfig


LADDER_SPECS = {
    "drm-gpt-10m": (5, 160, 5),
    "drm-gpt-18m": (6, 256, 4),
    "drm-gpt-30m-fw": (6, 384, 6),
    "drm-gpt-46m": (6, 512, 8),
    "drm-gpt-77m": (9, 640, 10),
    "drm-gpt-125m": (12, 768, 12),
}
FLAGSHIP_NAME = "drm-gpt3m-350m"


def get_config(name: str, *, vocab_size: int = 50257, context_length: int = 2048,
               use_sdpa: bool = True) -> GPTConfig:
    if name == FLAGSHIP_NAME:
        layers, width, heads = 24, 1024, 16
    else:
        try:
            layers, width, heads = LADDER_SPECS[name]
        except KeyError:
            raise ValueError(f"unknown size class {name}; use {list(LADDER_SPECS)} or {FLAGSHIP_NAME}") from None
    return GPTConfig(vocab_size=vocab_size, context_length=context_length,
                     n_layers=layers, d_model=width, n_heads=heads,
                     activation="gelu_new", position="learned", use_sdpa=use_sdpa)


def parameter_counts(config: GPTConfig) -> dict[str, int]:
    """Exact counts for GPT(config), including biases and tied weights, without allocation."""
    d, h = config.d_model, config.n_heads
    kv_heads = config.n_kv_heads or h
    if d % h or h % kv_heads:
        raise ValueError("invalid head grouping")
    kv = kv_heads * (d // h)
    embeddings = config.vocab_size * d + (config.context_length * d if config.position == "learned" else 0)
    attn = 2 * d * d + 2 * d * kv
    if config.bias:
        attn += 2 * d + 2 * kv
    if config.qk_norm:
        attn += 2 * (d // h)
    norm = {"layernorm": 2 * d, "rmsnorm": d, "none": 0}[config.norm]
    block = attn + norm
    if config.use_mlp:
        hidden = config.d_ff or (int(8 * d / 3 + 63) // 64 * 64 if config.activation == "swiglu" else 4 * d)
        matrices = 3 if config.activation == "swiglu" else 2
        block += matrices * d * hidden + norm
        if config.bias:
            block += (matrices - 1) * hidden + d
    nonembed = config.n_layers * block + (norm if config.prenorm else 0)
    if not config.tie_embeddings:
        nonembed += config.vocab_size * d
    return {"params_total": embeddings + nonembed, "params_nonembed": nonembed}


def ladder_manifest(*, tokens_per_parameter: float = 20.0,
                    vocab_size: int = 50257, context_length: int = 2048) -> list[dict]:
    if tokens_per_parameter <= 0:
        raise ValueError("tokens_per_parameter must be positive")
    records = []
    for name in [*LADDER_SPECS, FLAGSHIP_NAME]:
        config = get_config(name, vocab_size=vocab_size, context_length=context_length)
        counts = parameter_counts(config)
        records.append({"model": name, "config": config.to_dict(), **counts,
                        "target_tokens": round(tokens_per_parameter * counts["params_total"]),
                        "parameter_definition": "total_trainable",
                        "attention_pattern": "dense_causal",
                        "role": "target" if name == FLAGSHIP_NAME else "fit"})
    return records
