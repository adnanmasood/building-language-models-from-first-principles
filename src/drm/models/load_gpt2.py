"""Map published GPT-2 weights into the independently implemented decoder.

Reference downloads are explicit and optional. Importing this module is offline.
"""
import torch
from .gpt import GPT, GPTConfig


def gpt2_config(hf_config) -> GPTConfig:
    activation = hf_config.activation_function
    if activation not in {"gelu", "gelu_new", "relu"}:
        raise ValueError(f"unsupported GPT-2 activation {activation}")
    if not getattr(hf_config, "scale_attn_weights", True):
        raise ValueError("unscaled GPT-2 attention is not supported by this compatibility adapter")
    if getattr(hf_config, "scale_attn_by_inverse_layer_idx", False) or getattr(hf_config, "reorder_and_upcast_attn", False):
        raise ValueError("adapter supports the original GPT-2 attention settings")
    return GPTConfig(vocab_size=hf_config.vocab_size, context_length=hf_config.n_positions,
                     d_model=hf_config.n_embd, n_layers=hf_config.n_layer,
                     n_heads=hf_config.n_head, d_ff=hf_config.n_inner or 4 * hf_config.n_embd,
                     norm_eps=hf_config.layer_norm_epsilon, activation=activation,
                     tie_embeddings=getattr(hf_config, "tie_word_embeddings", True),
                     dropout=hf_config.resid_pdrop, position="learned", prenorm=True)


@torch.no_grad()
def load_gpt2_state_dict(state: dict, config: GPTConfig) -> GPT:
    """State keys use Hugging Face GPT2LMHeadModel names, not a copied model."""
    model = GPT(config)
    destination = model.state_dict()
    mapped = {"token_embedding.weight": state["transformer.wte.weight"],
              "position.embedding.weight": state["transformer.wpe.weight"],
              "final_norm.weight": state["transformer.ln_f.weight"],
              "final_norm.bias": state["transformer.ln_f.bias"],
              "lm_head.weight": state.get("lm_head.weight", state["transformer.wte.weight"])}
    if config.tie_embeddings and not torch.equal(mapped["token_embedding.weight"], mapped["lm_head.weight"]):
        raise ValueError("checkpoint embedding/head weights are not tied")
    for i in range(config.n_layers):
        source, target = f"transformer.h.{i}.", f"blocks.{i}."
        for original, ours in [("ln_1", "norm1"), ("ln_2", "norm2")]:
            for suffix in ("weight", "bias"):
                mapped[target + ours + "." + suffix] = state[source + original + "." + suffix]
        qkv_w = state[source + "attn.c_attn.weight"].split(config.d_model, dim=1)
        qkv_b = state[source + "attn.c_attn.bias"].split(config.d_model, dim=0)
        for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
            mapped[target + "attn." + name + ".weight"] = qkv_w[j].T
            mapped[target + "attn." + name + ".bias"] = qkv_b[j]
        for original, ours in [("attn.c_proj", "attn.out_proj"), ("mlp.c_fc", "mlp.up"),
                               ("mlp.c_proj", "mlp.down")]:
            mapped[target + ours + ".weight"] = state[source + original + ".weight"].T
            mapped[target + ours + ".bias"] = state[source + original + ".bias"]
    missing, extra = set(destination) - set(mapped), set(mapped) - set(destination)
    if missing or extra:
        raise ValueError(f"incompatible GPT-2 configuration; missing={missing}, extra={extra}")
    model.load_state_dict(mapped, strict=True)
    return model.eval()


def from_hf_gpt2(reference) -> GPT:
    model = load_gpt2_state_dict(reference.state_dict(), gpt2_config(reference.config))
    model.dropout.p = reference.config.embd_pdrop
    for block in model.blocks:
        block.attn.dropout = reference.config.attn_pdrop
    return model


def load_gpt2(checkpoint: str, *, local_files_only: bool = True) -> GPT:
    """Load an explicitly selected reference checkpoint; never auto-download on import."""
    from transformers import GPT2LMHeadModel
    reference = GPT2LMHeadModel.from_pretrained(checkpoint, local_files_only=local_files_only,
                                               attn_implementation="eager")
    return from_hf_gpt2(reference)
