import copy
import pytest
import torch
from drm.models.rnn import LSTMCell, RecurrentLM

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("cell_type", ["rnn", "lstm"])
def test_truncation_longer_than_sequence_matches_full_bptt(cell_type):
    torch.manual_seed(20)
    model = RecurrentLM(7, 4, 5, cell_type).double()
    truncated = copy.deepcopy(model)
    tokens = torch.tensor([[0, 2, 4, 1, 5], [0, 3, 2, 1, 6]])
    model(tokens).square().sum().backward()
    out, _ = truncated.forward_with_state(tokens, detach_every=tokens.shape[1])
    out.square().sum().backward()
    for p, q in zip(model.parameters(), truncated.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.parametrize("cell_type", ["rnn", "lstm"])
def test_chunk_state_matches_full_forward(cell_type):
    torch.manual_seed(21)
    model = RecurrentLM(7, 4, 5, cell_type).double()
    tokens = torch.tensor([[0, 2, 4, 1, 5, 6]])
    first, state = model.forward_with_state(tokens[:, :3])
    second, _ = model.forward_with_state(tokens[:, 3:], state)
    torch.testing.assert_close(torch.cat((first, second), 1), model(tokens), rtol=0, atol=0)


def test_lstm_gate_ranges_and_document_reset():
    torch.manual_seed(22)
    cell = LSTMCell(3, 5).double()
    gates = cell.gates(torch.randn(2, 3, dtype=torch.float64), torch.randn(2, 5, dtype=torch.float64))
    for gate in gates[:3]: assert ((gate >= 0) & (gate <= 1)).all()
    assert ((gates[3] >= -1) & (gates[3] <= 1)).all()
    model = RecurrentLM(7, 4, 5, "lstm").double()
    tokens = torch.tensor([[0, 2, 4, 0, 1, 5]])
    torch.testing.assert_close(model(tokens)[:, 3:], model(tokens[:, 3:]), rtol=0, atol=0)


def test_shorter_truncation_preserves_forward_and_changes_backward():
    torch.manual_seed(23)
    full = RecurrentLM(7, 4, 5, "rnn").double()
    truncated = copy.deepcopy(full)
    tokens = torch.tensor([[0, 1, 2, 3, 4, 5]])
    a = full(tokens)
    b, _ = truncated.forward_with_state(tokens, detach_every=2)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a[:, -1].square().sum().backward()
    b[:, -1].square().sum().backward()
    assert not torch.allclose(full.cell.recurrent.weight.grad, truncated.cell.recurrent.weight.grad)
