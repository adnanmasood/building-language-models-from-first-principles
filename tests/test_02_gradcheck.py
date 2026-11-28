import numpy as np
import pytest
import torch
from drm.autograd import ScalarValue, TensorValue

pytestmark = pytest.mark.unit


def test_scalar_shared_graph_matches_finite_difference():
    rng = np.random.default_rng(12)
    for x0, y0 in rng.normal(size=(20, 2)):
        x, y = ScalarValue(x0), ScalarValue(y0)
        shared = (x * y + x).tanh()
        loss = shared * shared + (y * y + 1).log() + x.exp() / 5
        loss.backward()
        def fn(a, b): return np.tanh(a * b + a) ** 2 + np.log(b * b + 1) + np.exp(a) / 5
        h = 1e-6
        expected = [(fn(x0+h, y0) - fn(x0-h, y0)) / (2*h),
                    (fn(x0, y0+h) - fn(x0, y0-h)) / (2*h)]
        np.testing.assert_allclose([x.grad, y.grad], expected, rtol=1e-6, atol=1e-8)


def test_tensor_mlp_ce_and_broadcast_against_torch_and_finite_differences():
    rng = np.random.default_rng(13)
    arrays = [rng.normal(size=s) for s in [(3, 4), (4, 5), (1, 5)]]
    a, w, b = [TensorValue(v) for v in arrays]
    target = np.array([0, 3, 1])
    loss = (a @ w + b).tanh().cross_entropy(target)
    loss.backward()
    ta, tw, tb = [torch.tensor(v, requires_grad=True) for v in arrays]
    tloss = torch.nn.functional.cross_entropy((ta @ tw + tb).tanh(), torch.tensor(target))
    tloss.backward()
    np.testing.assert_allclose(loss.data, tloss.detach().numpy(), atol=1e-12)
    for value, reference in zip((a, w, b), (ta, tw, tb)):
        np.testing.assert_allclose(value.grad, reference.grad.numpy(), rtol=1e-7, atol=1e-10)
    h = 1e-6
    for index in np.ndindex(w.shape):
        original = w.data[index]
        w.data[index] = original+h
        plus = (a @ w + b).tanh().cross_entropy(target).data
        w.data[index] = original-h
        minus = (a @ w + b).tanh().cross_entropy(target).data
        w.data[index] = original
        assert w.grad[index] == pytest.approx(float((plus-minus)/(2*h)), rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("shapes", [((4,), (4,)), ((4,), (2,4,3)), ((2,3,4),(4,)),
                                    ((2,1,3,4),(1,5,4,2))])
def test_batched_and_vector_matmul(shapes):
    rng = np.random.default_rng(14)
    av, bv = [rng.normal(size=s) for s in shapes]
    a, b = TensorValue(av), TensorValue(bv)
    result = ((a @ b) ** 2).mean()
    result.backward()
    ta, tb = [torch.tensor(v, requires_grad=True) for v in (av, bv)]
    ((ta @ tb) ** 2).mean().backward()
    np.testing.assert_allclose(a.grad, ta.grad.numpy(), rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(b.grad, tb.grad.numpy(), rtol=1e-7, atol=1e-10)


def test_repeated_embedding_indices_accumulate_gradients():
    values = np.arange(15, dtype=float).reshape(5, 3) / 10
    ids = np.array([[1, 1, 3], [4, 1, 4]])
    table = TensorValue(values)
    out = table.embedding(ids).reshape(2, 9).relu().sum(axis=1).mean()
    out.backward()
    expected = np.zeros_like(values)
    expected[1], expected[3], expected[4] = 1.5, .5, 1.0
    np.testing.assert_array_equal(table.grad, expected)


def test_softmax_stability_reductions_and_transpose():
    values = np.array([[1000., 1001., 999.], [-1000., -1001., -999.]])
    x = TensorValue(values)
    out = (x.softmax(-1).T * np.array([[1.], [2.], [4.]])).sum(axis=(0, 1))
    out.backward()
    tx = torch.tensor(values, requires_grad=True)
    (tx.softmax(-1).T * torch.tensor([[1.], [2.], [4.]])).sum().backward()
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-7, atol=1e-10)


def test_backward_does_not_accumulate_stale_intermediates():
    x = TensorValue([1., 2.])
    loss = (x * x).sum()
    loss.backward()
    first = x.grad.copy()
    loss.backward()
    np.testing.assert_array_equal(first, x.grad)
    with pytest.raises(ValueError): x.backward()
