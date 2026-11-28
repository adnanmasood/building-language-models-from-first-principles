"""Modern decoder variants; configuration makes every intervention explicit."""
from dataclasses import replace
from .gpt import GPT, GPTConfig
from .transformer import RMSNorm, FeedForward
from .positional import apply_rope


class ModernGPT(GPT):
    """Uses the provided config verbatim; use modern_config for standard choices."""


def modern_config(vocab_size: int, **kwargs) -> GPTConfig:
    options = dict(norm="rmsnorm", position="rope", activation="swiglu", bias=False)
    options.update(kwargs)
    return GPTConfig(vocab_size=vocab_size, **options)


def staircase_configs(base: GPTConfig, n_kv_heads: int | None = None) -> list[tuple[str, GPTConfig]]:
    """Six cumulative architecture configurations. WSD is intentionally separate.

    Counts may change: rounded SwiGLU width and GQA are reported, not claimed
    to preserve an exact budget. All runs need a matched full training schedule.
    """
    configs = [("base", replace(base))]
    current = replace(base, norm="rmsnorm")
    configs.append(("rmsnorm", current))
    current = replace(current, position="rope")
    configs.append(("rope", current))
    current = replace(current, activation="swiglu", d_ff=None)
    configs.append(("swiglu", current))
    current = replace(current, n_kv_heads=n_kv_heads or max(1, base.n_heads // 3))
    if current.n_heads % current.n_kv_heads:
        raise ValueError("choose n_kv_heads dividing n_heads")
    configs.append(("gqa", current))
    configs.append(("qknorm", replace(current, qk_norm=True)))
    return configs
