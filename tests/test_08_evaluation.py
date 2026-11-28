"""Full coverage and answer-independent context allocation for evaluation."""
import pytest
import math
import torch
from drm.part08_evaluation import document_windows, choice_inputs, rank_choices
from drm.part08_evaluation import score_windows, evaluation_prefix


class Tokens:
    eot_token = 0
    def encode_ordinary(self, text):
        return [ord(c) for c in text]


def test_every_document_target_scored_once():
    tokenizer = Tokens()
    for text in ['', 'a', 'abcd', 'abcdefghijklmno']:
        windows = document_windows(text, tokenizer, context=4)
        scored = []
        for inputs, labels, first in windows:
            assert len(inputs) == len(labels) <= 4
            scored.extend(labels[first:])
        assert scored == tokenizer.encode_ordinary(text) + [0]


def test_choices_share_context_and_do_not_score_prompt():
    encoded = choice_inputs('abcdefghijkl', [' x', ' yz'], Tokens(), limit=8)
    assert encoded[0][0][:encoded[0][2]] == encoded[1][0][:encoded[1][2]]
    for (inputs, labels, first), choice in zip(encoded, [' x', ' yz']):
        assert labels[first:] == Tokens().encode_ordinary(choice)
        assert len(inputs) <= 8
    with pytest.raises(ValueError):
        choice_inputs('a', [' ' + 'x' * 20] * 4, Tokens(), limit=8)


def test_raw_and_character_normalized_accuracy():
    raw, normalized = rank_choices([-2., -3., -4., -5.], [' a', ' bbbbb', ' cc', ' d'])
    assert raw == 0 and normalized == 1


def test_fp64_loss_counts_selected_tokens_only_with_padding():
    class Uniform(torch.nn.Module):
        def forward(self, x):
            return torch.zeros((*x.shape, 50257), dtype=torch.float32, device=x.device)
    rows = [([1, 2, 3, 4], [2, 3, 4, 5], 2), ([7, 8], [8, 9], 0)]
    values = score_windows(Uniform(), rows, device='cpu', batch=2)
    assert values == pytest.approx([-2 * math.log(50257)] * 2, abs=1e-12)


def test_evaluation_restart_preserves_truncated_tail_and_rejects_corruption(tmp_path):
    path = tmp_path/'rows.jsonl'
    path.write_bytes(b'{"index":0}\n{"inde')
    assert evaluation_prefix(path) == [{'index': 0}]
    assert path.read_bytes() == b'{"index":0}\n'
    assert next(tmp_path.glob('rows.jsonl.uncommitted-*')).read_bytes() == b'{"inde'
    path.write_bytes(b'{"index":2}\n')
    with pytest.raises(ValueError, match='ordering'):
        evaluation_prefix(path)
