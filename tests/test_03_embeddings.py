import pytest
import torch
from torch.nn import functional as F
from drm.models.mlp import MLPLM

pytestmark = pytest.mark.unit


def test_embedding_lookup_equals_one_hot_matmul():
    torch.manual_seed(3)
    model = MLPLM(7, 3, 4, 9).double()
    ids = torch.tensor([[0, 3, 2], [1, 4, 3]])
    expected = F.one_hot(ids, 7).double() @ model.embedding.weight
    torch.testing.assert_close(model.embedding(ids), expected, rtol=0, atol=0)


def test_mlp_shapes_and_finite_context_invariance():
    torch.manual_seed(8)
    model = MLPLM(9, context_k=3, d_emb=4, d_hidden=10)
    x = torch.tensor([[0, 1, 2, 3, 4, 5]])
    changed = x.clone()
    changed[0, 1] = 8
    assert model(x).shape == (1, 6, 9)
    torch.testing.assert_close(model(x)[:, 4:], model(changed)[:, 4:], rtol=0, atol=0)
    assert model.contexts(x)[0, 0].tolist() == [0, 0, 0]
    assert model.contexts(x)[0, -1].tolist() == [3, 4, 5]
    # Different GEMM batch sizes can change fp32 roundoff despite equal input.
    torch.testing.assert_close(model(x)[:, -1], model(x[:, -3:])[:, -1], rtol=1e-6, atol=1e-7)


def test_mlp_context_resets_at_document_boundary():
    model = MLPLM(9, context_k=4, d_emb=4, d_hidden=10)
    tokens = torch.tensor([[0, 1, 2, 3, 0, 5]])
    assert model.contexts(tokens)[0, -1].tolist() == [0, 0, 0, 5]
    torch.testing.assert_close(model(tokens)[:, 4:], model(tokens[:, 4:]), rtol=1e-6, atol=1e-7)


def test_stacking_linear_maps_collapses_without_activation():
    torch.manual_seed(19)
    x, a, b = torch.randn(2, 3, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64), torch.randn(4, 5, dtype=torch.float64)
    torch.testing.assert_close((x @ a) @ b, x @ (a @ b), atol=1e-12, rtol=1e-12)
