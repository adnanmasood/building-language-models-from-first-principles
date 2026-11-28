import pytest
import torch
from drm.models.mlp import BigramNN, MLPLM
from drm.models.rnn import RecurrentLM

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("factory", [lambda: BigramNN(5), lambda: MLPLM(5, 3, 8, 24),
                                    lambda: RecurrentLM(5, 8, 24, "rnn"),
                                    lambda: RecurrentLM(5, 8, 24, "lstm")])
def test_consistent_batch_can_be_memorized(factory):
    torch.manual_seed(4)
    model = factory()
    # Each input context has one target. Contradictory bigram labels cannot
    # legitimately be forced to zero loss, regardless of optimizer quality.
    x = torch.tensor([[0, 1, 2, 3]]).repeat(8, 1)
    y = torch.tensor([[1, 2, 3, 4]]).repeat(8, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.08)
    for step in range(500):
        opt.zero_grad(set_to_none=True)
        loss = model.loss(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if loss.item() < .009:
            break
    assert model.loss(x, y).item() < .01


def test_pseudocount_objective_recovers_smoothed_probabilities():
    torch.manual_seed(9)
    counts = torch.tensor([[0., 4., 1.], [2., 0., 3.], [4., 2., 0.]], dtype=torch.float64)
    model = BigramNN(3).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    for _ in range(250):
        optimizer.zero_grad()
        loss = model.count_objective(counts, add_k=.5)
        loss.backward()
        optimizer.step()
    expected = (counts + .5) / (counts + .5).sum(-1, keepdim=True)
    torch.testing.assert_close(model.table.weight.softmax(-1), expected, atol=1e-5, rtol=1e-4)
