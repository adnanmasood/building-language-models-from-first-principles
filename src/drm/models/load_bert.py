"""A BERT-compatible masked encoder, separate from the causal BaseLM contract.

BERT parity requires token, segment, and position embeddings; post-normalized
blocks; its MLM transform and tied output head; and the matching tokenizer.
Changing one causal mask cannot provide those requirements.
"""
from dataclasses import dataclass, asdict
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .transformer import TransformerBlock


@dataclass
class BertConfig:
    vocab_size: int
    hidden_size: int = 256
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    intermediate_size: int = 1024
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    layer_norm_eps: float = 1e-12
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    hidden_act: str = "gelu"
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True

    def to_dict(self):
        return asdict(self)


class BertMLM(nn.Module):
    """Bidirectional masked-LM logits. Deliberately does not expose causal generate."""
    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.segment_embedding = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.embedding_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.blocks = nn.ModuleList([TransformerBlock(config.hidden_size, config.num_attention_heads,
            d_ff=config.intermediate_size, norm_eps=config.layer_norm_eps, prenorm=False,
            activation=config.hidden_act, dropout=config.hidden_dropout_prob, causal=False)
            for _ in range(config.num_hidden_layers)])
        for block in self.blocks:
            block.attn.dropout = config.attention_probs_dropout_prob
        self.transform = nn.Linear(config.hidden_size, config.hidden_size)
        self.transform_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size)
        self.apply(self._initialize)
        if config.tie_word_embeddings:
            self.decoder.weight = self.token_embedding.weight

    def _initialize(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens: Tensor, *, token_type_ids: Tensor | None = None,
                attention_mask: Tensor | None = None) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] > self.config.max_position_embeddings:
            raise ValueError("expected [batch,time] within position range")
        token_type_ids = torch.zeros_like(tokens) if token_type_ids is None else token_type_ids
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions) + self.segment_embedding(token_type_ids)
        x = self.dropout(self.embedding_norm(x))
        mask = None
        if attention_mask is not None:
            if attention_mask.shape != tokens.shape:
                raise ValueError("BERT attention mask must have shape [batch,time]")
            mask = attention_mask[:, None, None, :].bool()
        for block in self.blocks:
            x = block(x, attn_mask=mask)
        x = self.transform(x)
        if self.config.hidden_act == "relu":
            x = F.relu(x)
        else:
            x = F.gelu(x, approximate="tanh" if self.config.hidden_act == "gelu_new" else "none")
        return self.decoder(self.transform_norm(x))


def bert_config(hf_config) -> BertConfig:
    if getattr(hf_config, "position_embedding_type", "absolute") != "absolute":
        raise ValueError("this adapter supports original absolute-position BERT")
    if getattr(hf_config, "is_decoder", False) or getattr(hf_config, "add_cross_attention", False):
        raise ValueError("this adapter supports bidirectional encoder BERT")
    return BertConfig(**{name: getattr(hf_config, name) for name in BertConfig.__dataclass_fields__})


@torch.no_grad()
def load_bert_state_dict(state: dict, config: BertConfig) -> BertMLM:
    model = BertMLM(config)
    mapping = {
        "token_embedding.weight": "bert.embeddings.word_embeddings.weight",
        "position_embedding.weight": "bert.embeddings.position_embeddings.weight",
        "segment_embedding.weight": "bert.embeddings.token_type_embeddings.weight",
        "embedding_norm.weight": "bert.embeddings.LayerNorm.weight",
        "embedding_norm.bias": "bert.embeddings.LayerNorm.bias",
        "transform.weight": "cls.predictions.transform.dense.weight",
        "transform.bias": "cls.predictions.transform.dense.bias",
        "transform_norm.weight": "cls.predictions.transform.LayerNorm.weight",
        "transform_norm.bias": "cls.predictions.transform.LayerNorm.bias",
        "decoder.weight": "cls.predictions.decoder.weight",
        "decoder.bias": "cls.predictions.bias",
    }
    for i in range(config.num_hidden_layers):
        source, target = f"bert.encoder.layer.{i}.", f"blocks.{i}."
        for original, ours in [("attention.self.query", "attn.q_proj"),
                               ("attention.self.key", "attn.k_proj"),
                               ("attention.self.value", "attn.v_proj"),
                               ("attention.output.dense", "attn.out_proj"),
                               ("attention.output.LayerNorm", "norm1"),
                               ("intermediate.dense", "mlp.up"),
                               ("output.dense", "mlp.down"), ("output.LayerNorm", "norm2")]:
            for suffix in ("weight", "bias"):
                mapping[target + ours + "." + suffix] = source + original + "." + suffix
    converted = {ours: state[original] for ours, original in mapping.items()}
    if config.tie_word_embeddings and not torch.equal(converted["token_embedding.weight"], converted["decoder.weight"]):
        raise ValueError("checkpoint MLM decoder and input embeddings are not tied")
    model.load_state_dict(converted, strict=True)
    return model.eval()


def from_hf_bert(reference) -> BertMLM:
    return load_bert_state_dict(reference.state_dict(), bert_config(reference.config))


def load_bert(checkpoint: str, *, local_files_only: bool = True) -> BertMLM:
    """The caller must also use the tokenizer belonging to this exact checkpoint."""
    from transformers import BertForMaskedLM
    reference = BertForMaskedLM.from_pretrained(checkpoint, local_files_only=local_files_only,
                                               attn_implementation="eager")
    return from_hf_bert(reference)
