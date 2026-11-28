"""Explicit recurrent equations and optional truncated backpropagation."""
import torch
from torch import Tensor, nn
from .base import BaseLM


class RNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.input = nn.Linear(input_size, hidden_size)
        self.recurrent = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.orthogonal_(self.recurrent.weight)

    def forward(self, x: Tensor, state: Tensor | None = None) -> Tensor:
        if state is None:
            state = x.new_zeros(x.shape[0], self.hidden_size)
        return torch.tanh(self.input(x) + self.recurrent(state))


class LSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.input = nn.Linear(input_size, 4 * hidden_size)
        self.recurrent = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        nn.init.zeros_(self.input.bias)
        with torch.no_grad():
            self.input.bias[:hidden_size].fill_(1.0)  # forget gate starts biased toward retention
        for weight in self.recurrent.weight.chunk(4):
            nn.init.orthogonal_(weight)

    def gates(self, x: Tensor, hidden: Tensor):
        forget, write, output, candidate = (self.input(x) + self.recurrent(hidden)).chunk(4, -1)
        return forget.sigmoid(), write.sigmoid(), output.sigmoid(), candidate.tanh()

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor] | None = None):
        if state is None:
            zero = x.new_zeros(x.shape[0], self.hidden_size)
            state = (zero, zero)
        hidden, cell = state
        forget, write, output, candidate = self.gates(x, hidden)
        cell = forget * cell + write * candidate
        hidden = output * cell.tanh()
        return hidden, cell


class RecurrentLM(BaseLM):
    def __init__(self, vocab_size: int, d_emb: int = 16, hidden_size: int = 64,
                 cell_type: str = "lstm", eot_id: int = 0):
        super().__init__()
        if cell_type not in {"rnn", "lstm"}:
            raise ValueError("cell_type must be rnn or lstm")
        self.vocab_size, self.hidden_size, self.cell_type = vocab_size, hidden_size, cell_type
        self.eot_id = eot_id
        self.embedding = nn.Embedding(vocab_size, d_emb)
        self.cell = (LSTMCell if cell_type == "lstm" else RNNCell)(d_emb, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward_with_state(self, tokens: Tensor, state=None, detach_every: int | None = None):
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("tokens must have nonempty [batch, time] shape")
        if detach_every is not None and detach_every < 1:
            raise ValueError("detach_every must be positive")
        outputs = []
        for t, x in enumerate(self.embedding(tokens).unbind(1)):
            if state is not None:
                # EOT begins a fresh document, including packed training streams.
                keep = (tokens[:, t] != self.eot_id).to(x.dtype).unsqueeze(-1)
                state = tuple(s * keep for s in state) if isinstance(state, tuple) else state * keep
            if detach_every is not None and t and t % detach_every == 0:
                state = tuple(s.detach() for s in state) if isinstance(state, tuple) else state.detach()
            state = self.cell(x, state)
            hidden = state[0] if isinstance(state, tuple) else state
            outputs.append(self.output(hidden))
        return torch.stack(outputs, 1), state

    def forward(self, tokens: Tensor, kv_cache=None) -> Tensor:
        return self.forward_with_state(tokens)[0]
