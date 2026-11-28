import io
import itertools
import pytest
import torch
from drm.models.ngram import Unigram, Bigram, AddKBigram, KneserNey, OpenVocabKneserNey

pytestmark = pytest.mark.unit
DOCS = [[1, 2], [3, 2], [3, 2]]


@pytest.mark.parametrize("model", [Unigram(5), Bigram(5), AddKBigram(5, k=0.1)])
def test_dense_probability_normalization(model):
    model.fit(DOCS)
    for history in [[], [0], [1], [2], [3], [4]]:
        probs = model.probabilities(history)
        assert torch.all(probs >= 0)
        assert probs.sum().item() == pytest.approx(1, abs=1e-12)


def test_bigram_boundaries_and_unsmoothed_zeros():
    model = Bigram(4).fit(DOCS)
    assert model.counts[0].tolist() == [0, 1, 0, 2]
    assert model.counts[2, 0].item() == 3
    assert model.probabilities([1])[3].item() == 0
    assert torch.isneginf(model(torch.tensor([[1]]))[0, 0, 3])
    smoothed = AddKBigram(4, k=0.5).fit(DOCS)
    assert torch.allclose(smoothed.probs[1], torch.tensor([.5, .5, 1.5, .5], dtype=torch.float64) / 3)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_sparse_kn_seen_and_unseen_normalized(order):
    model = KneserNey(5, order=order).fit(DOCS)
    for history in itertools.product(range(5), repeat=min(order - 1, 3)):
        probs = model.probabilities(history)
        assert torch.all(probs >= 0)
        assert probs.sum().item() == pytest.approx(1, abs=1e-12)


def test_kn_uses_distinct_predecessors_not_raw_unigrams():
    model = KneserNey(4, order=2, discount=0.75).fit(DOCS)
    assert torch.allclose(model.base_probs, torch.tensor([.2, .2, .4, .2], dtype=torch.float64))
    assert torch.allclose(model.probabilities([3]), torch.tensor([.075, .075, .775, .075], dtype=torch.float64))


def test_kn_state_roundtrip_and_document_reset():
    model = KneserNey(4, order=3).fit(DOCS)
    other = KneserNey(4, order=3)
    other.load_state_dict(model.state_dict())
    tokens = torch.tensor([[0, 1, 2, 0, 3, 2]])
    assert torch.equal(model(tokens), other(tokens))
    assert torch.equal(model(tokens)[:, 3:], model(tokens[:, 3:]))


def test_open_vocabulary_kn_declares_prior_and_keeps_classic_baseline():
    classic = KneserNey(5, order=2).fit(DOCS)
    model = OpenVocabKneserNey(5, order=2, continuation_alpha=.1).fit(DOCS)
    expected = (torch.tensor([1, 1, 2, 1, 0], dtype=torch.float64) + .1) / 5.5
    assert torch.allclose(model.base_probs, expected)
    assert classic.base_probs[4] == 0
    for history in itertools.product(range(5), repeat=2):
        probabilities = model.probabilities(history)
        assert bool((probabilities > 0).all())
        assert probabilities.sum().item() == pytest.approx(1, abs=1e-12)
    restored = OpenVocabKneserNey(5, order=2, continuation_alpha=.1)
    restored.load_state_dict(model.state_dict())
    assert torch.equal(model(torch.tensor([[0, 4]])), restored(torch.tensor([[0, 4]])))


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf")])
def test_open_vocabulary_kn_requires_valid_explicit_prior(alpha):
    with pytest.raises(ValueError, match="continuation_alpha"):
        OpenVocabKneserNey(5, continuation_alpha=alpha)


@pytest.mark.parametrize("model", [Unigram(4), Bigram(4), KneserNey(4)])
def test_fit_rejects_invalid_boundaries_and_empty_corpus(model):
    with pytest.raises(ValueError): model.fit([])
    with pytest.raises(ValueError): model.fit([[1, 0]])
    with pytest.raises(ValueError): model.fit([[4]])
