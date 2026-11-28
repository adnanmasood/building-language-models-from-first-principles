"""Small attention-only model and transparent induction-score diagnostic."""
from dataclasses import replace
import torch
from torch import Tensor
from .gpt import GPT, GPTConfig


class AttentionOnlyLM(GPT):
    def __init__(self, config: GPTConfig):
        super().__init__(replace(config, use_mlp=False))

    @torch.no_grad()
    def attention_maps(self, tokens: Tensor) -> list[Tensor]:
        was_training = self.training
        self.eval()
        try:
            x = self.position(self.token_embedding(tokens))
            maps = []
            for block in self.blocks:
                inputs = block.norm1(x) if block.prenorm else x
                attended, weights = block.attn(inputs, return_weights=True)
                maps.append(weights)
                x = x + attended if block.residual else attended
                if not block.prenorm:
                    x = block.norm1(x)
            return maps
        finally:
            self.train(was_training)


def induction_score(weights: Tensor, repeated_length: int) -> Tensor:
    """Mean attention to the successor of the matching first-half token.

    Input sequence is exactly [s0,...,s(L-1), s0,...,s(L-1)]. For second-half
    query L+i (i < L-1), the induction target is first-half position i+1.
    Returns one score per batch/head without assuming a phase transition.
    """
    if repeated_length < 2 or weights.shape[-2:] != (2 * repeated_length, 2 * repeated_length):
        raise ValueError("expected attention over two equal repeated spans of length >=2")
    i = torch.arange(repeated_length - 1, device=weights.device)
    return weights[..., repeated_length + i, i + 1].mean(-1)
