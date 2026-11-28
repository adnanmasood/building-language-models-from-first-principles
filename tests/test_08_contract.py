"""Acceptance tests for the Part 8 scientific contract and data semantics."""
import copy
import json
import numpy as np
import pytest
import torch
from drm.data.shard import write_shards
from drm.models.gpt import GPTConfig
from drm.data.pack import document_attention_mask
from drm.part08 import (canonical_config, Part08GPT, FixedStream, attention_layout,
                       optimizer_for, lr_for, HORIZON, STOP_UPDATE, TARGETS_PER_UPDATE,
                       clean_hellaswag, hellaswag_fields, overlap_matches)


def small_config():
    return GPTConfig(32, context_length=8, d_model=16, n_layers=2, n_heads=2,
                     activation='gelu_new', use_sdpa=True)


def test_canonical_parameter_and_budget_contract():
    with torch.device('meta'):
        model = Part08GPT(canonical_config())
    assert sum(p.numel() for p in model.parameters()) == 125_226_240
    assert model.token_embedding.weight is model.lm_head.weight
    assert (HORIZON, STOP_UPDATE, TARGETS_PER_UPDATE) == (19109, 3815, 131072)
    assert HORIZON * TARGETS_PER_UPDATE == 2_504_654_848
    assert STOP_UPDATE * TARGETS_PER_UPDATE == 500_039_680
    assert lr_for(0) == pytest.approx(.000006)
    assert lr_for(99) == pytest.approx(.0006)
    assert lr_for(HORIZON - 1) == pytest.approx(.00006)
    assert lr_for(STOP_UPDATE - 1) > .0005


def test_document_isolation_and_reference_parity():
    torch.manual_seed(4)
    model = Part08GPT(small_config(), backend='sdpa').double().eval()
    ids = torch.tensor([[0, 3, 4, 0, 6, 7, 8, 9], [2, 4, 0, 5, 6, 0, 4, 3]])
    layout = attention_layout(ids, 0, 'cpu', 'sdpa')
    reference = model(ids, attn_mask=document_attention_mask(ids, 0))
    actual = model(ids, attn_mask=layout)
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
    changed = ids.clone()
    changed[0, 1:3] = torch.tensor([16, 17])
    isolated = model(changed, attn_mask=attention_layout(changed, 0, 'cpu', 'sdpa'))
    torch.testing.assert_close(actual[0, 3:], isolated[0, 3:], atol=0, rtol=0)
    changed[0, 7] = 20
    future = model(changed, attn_mask=attention_layout(changed, 0, 'cpu', 'sdpa'))
    torch.testing.assert_close(isolated[0, :7], future[0, :7], atol=0, rtol=0)


def test_varlen_layout_matches_dense_mask():
    x = torch.tensor([[0, 3, 0, 4], [6, 0, 7, 8]])
    layout = attention_layout(x, 0, 'cpu', 'varlen')
    assert layout.cu.tolist() == [0, 2, 4, 5, 8]
    dense = document_attention_mask(x, 0)
    for i in range(2):
        for q in range(4):
            for k in range(4):
                segment = lambda n: int(torch.searchsorted(layout.cu[1:], torch.tensor(n), right=True))
                assert bool(dense[i, 0, q, k]) == (q >= k and segment(i * 4 + q) == segment(i * 4 + k))


def test_stream_no_repeat_and_microbatch_independent_order(tmp_path):
    manifest = write_shards([[3, 4], [5, 6, 7], [8, 9, 10, 11, 12]], tmp_path,
                             vocab_size=32, eot_id=0, shard_tokens=4)
    stream = FixedStream(manifest)
    x1, y1 = stream.next_batch(2, 3)
    state = stream.state_dict()
    x2, y2 = stream.next_batch(1, 3)
    restored = FixedStream(manifest)
    restored.load_state_dict(state)
    xx, yy = restored.next_batch(1, 3)
    assert torch.equal(x2, xx) and torch.equal(y2, yy)
    whole = FixedStream(manifest)
    xb, yb = whole.next_batch(3, 3)
    assert torch.equal(torch.cat([x1, x2]), xb)
    assert torch.equal(torch.cat([y1, y2]), yb)
    assert xb.tolist() == [[0, 3, 4], [0, 5, 6], [7, 0, 8]]
    assert yb.tolist() == [[3, 4, 0], [5, 6, 7], [0, 8, 9]]
    with pytest.raises(ValueError, match='exhaust'):
        stream.next_batch(10, 3)
    assert stream.cursor == 9
    bad = dict(state, cursor=-1)
    with pytest.raises(ValueError):
        stream.load_state_dict(bad)


def test_decay_unique_matrix_parameters_only():
    model = Part08GPT(small_config())
    opt = optimizer_for(model, fused=False)
    seen = set()
    for group in opt.param_groups:
        for param in group['params']:
            assert id(param) not in seen
            seen.add(id(param))
            assert group['weight_decay'] == (.1 if param.ndim >= 2 else 0.)
            assert param.dtype == torch.float32
    assert len(seen) == len(list(model.parameters()))


def test_screening_matches_inherited_13gram_hashes():
    from drm.eval.contamination import ngram_hashes
    texts = [' '.join(str(i) for i in range(30)), 'a short text']
    grams = set().union(*(ngram_hashes(t) for t in texts))
    for candidate in [texts[0], 'prefix ' + texts[0] + ' suffix', texts[0].upper(), 'no overlap here']:
        assert overlap_matches(candidate, grams) == len(ngram_hashes(candidate) & grams)


def test_hellaswag_all_choices_same_prefix_and_preprocessing():
    row = {'activity_label': 'Cooking', 'ctx_a': 'Someone cooks.', 'ctx_b': 'then',
           'endings': ['food cooks', 'food burns', 'food falls', 'food cools'], 'label': '2'}
    ctx, choices, label = hellaswag_fields(row)
    assert ctx == 'Cooking: Someone cooks. Then'
    assert choices == [' food cooks', ' food burns', ' food falls', ' food cools']
    assert label == 2
    # Match the benchmark's documented preprocessing, including one whitespace pass.
    assert clean_hellaswag(' Item [title] hi [noise] there ') == 'Item. hi there'
