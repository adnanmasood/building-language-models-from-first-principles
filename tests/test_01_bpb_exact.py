import math
import pytest
import torch
from drm.models import BaseLM
from drm.eval.bpb import evaluate_bpb
from drm.tokenizers.chars import CharTokenizer

pytestmark = pytest.mark.unit

class Uniform(BaseLM):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
    def forward(self, tokens, kv_cache=None):
        return torch.zeros(*tokens.shape, self.vocab, dtype=torch.float64)

def test_raw_bytes_eot_and_window_coverage():
    tokenizer = CharTokenizer('aé')
    documents = ['aéaéa', 'éa']
    expected_nll = sum(len(d) + 1 for d in documents) * math.log(tokenizer.vocab_size)
    expected_bytes = sum(len(d.encode('utf-8')) for d in documents)
    full = evaluate_bpb(Uniform(tokenizer.vocab_size), tokenizer, documents)
    strided = evaluate_bpb(Uniform(tokenizer.vocab_size), tokenizer, documents, context_length=3, stride=1)
    assert full['bpb'] == pytest.approx(expected_nll / (math.log(2) * expected_bytes), abs=1e-12)
    assert strided['bpb'] == pytest.approx(full['bpb'], abs=1e-12)
    assert strided['targets_scored'] == 9
    assert strided['bytes_scored'] == 10

