import numpy as np
import pytest
import torch
from drm.data.token_documents import (write_token_documents, TokenDocumentStore,
                                      AccountedDocumentSampler, exact_target_batches)
from drm.tokenizers import CharTokenizer, BPETrainer


@pytest.mark.parametrize('kind', ['character', 'bpe'])
def test_exact_budget_bytes_and_resume(tmp_path, kind):
    texts = ['a', 'é🙂', 'a longer story about a cat']
    tokenizer = (CharTokenizer.from_texts(texts, byte_fallback=True) if kind == 'character'
                 else BPETrainer(270).train(texts))
    destination = tmp_path / 'store'
    manifest = write_token_documents(texts, tokenizer, destination, source={'fixture': True})
    store = TokenDocumentStore(destination)
    assert manifest['raw_bytes'] == sum(len(t.encode()) for t in texts)
    for index, text in enumerate(texts):
        assert tokenizer.decode(store[index]) == text
    sampler = AccountedDocumentSampler(store, 42)
    batches, record = exact_target_batches(sampler, 101, 3, 8)
    assert sum((y != -100).sum().item() for _, y in batches) == 101
    assert sum(row[3] for row in record['sampled_windows']) == 101
    expected_bytes = sum(int(store.byte_lengths[y[y != -100].numpy()].sum()) for _, y in batches)
    assert record['content_target_bytes'] == expected_bytes
    assert record['executed_positions'] > 101
    state = sampler.state_dict()
    next_a, ledger_a = exact_target_batches(sampler, 17, 3, 8)
    restored = AccountedDocumentSampler(store, 999)
    restored.load_state_dict(state)
    next_b, ledger_b = exact_target_batches(restored, 17, 3, 8)
    assert ledger_a == ledger_b
    assert all(torch.equal(xa, xb) and torch.equal(ya, yb)
               for (xa, ya), (xb, yb) in zip(next_a, next_b))
    with pytest.raises(FileExistsError):
        write_token_documents(texts, tokenizer, destination, source={})
    with (destination / 'ids.bin').open('r+b') as f:
        f.write(b'\xff\xff')
    with pytest.raises(ValueError, match='corrupt'):
        TokenDocumentStore(destination)


def test_eot_scores_but_adds_no_bytes(tmp_path):
    tokenizer = CharTokenizer.from_texts(['é'], byte_fallback=True)
    write_token_documents(['é'], tokenizer, tmp_path / 's', source={})
    sampler = AccountedDocumentSampler(TokenDocumentStore(tmp_path / 's'), 42)
    batches, ledger = exact_target_batches(sampler, 2, 1, 8)
    assert batches[0][1][0, 1].item() == tokenizer.eot_id
    assert ledger['content_target_bytes'] == 2
    assert ledger['valid_targets'] == 2


def test_incomplete_store_is_not_published(tmp_path):
    tokenizer = CharTokenizer.from_texts(['a'], byte_fallback=True)
    with pytest.raises(ValueError, match='empty'):
        write_token_documents(['a', ''], tokenizer, tmp_path / 'store', source={})
    assert not (tmp_path / 'store').exists()
    write_token_documents(['a'], tokenizer, tmp_path / 'store', source={})
    assert len(TokenDocumentStore(tmp_path / 'store')) == 1


def test_optimizer_resume_matches_uninterrupted_and_preserves_tail(tmp_path):
    from drm.models.gpt import GPT, GPTConfig
    from drm.train.target_budget import train_target_budget, TargetBudgetConfig
    from drm.train.checkpoint import load_checkpoint
    texts = ['a', 'é🙂', 'a little cat found a red ball']
    tokenizer = CharTokenizer.from_texts(texts, byte_fallback=True)
    write_token_documents(texts, tokenizer, tmp_path / 'data', source={})
    store = TokenDocumentStore(tmp_path / 'data')
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, context_length=8, d_model=8,
                    n_layers=1, n_heads=2, d_ff=16, dropout=.1)
    budget = TargetBudgetConfig(device='cpu', precision='fp32', targets=53,
                 targets_per_update=16, microbatch_size=3, warmup_steps=1,
                 checkpoint_every=1, milestone_targets=32)
    def make():
        torch.manual_seed(42)
        return GPT(cfg)
    full = make()
    full_result = train_target_budget(full, store, budget, tmp_path / 'full', experiment={'test': 1})
    partial = make()
    first = train_target_budget(partial, store, budget, tmp_path / 'resumed', experiment={'test': 1}, stop_after=2)
    with (tmp_path / 'resumed/updates.jsonl').open('ab') as stream:
        stream.write(b'uncommitted interrupted update\n')
    resumed = make()
    second = train_target_budget(resumed, store, budget, tmp_path / 'resumed', experiment={'test': 1}, resume=first['checkpoint'])
    assert full_result['targets_seen'] == second['targets_seen'] == 53
    assert second['step'] == 4
    assert second['content_target_bytes'] == full_result['content_target_bytes']
    assert all(torch.equal(value, resumed.state_dict()[key]) for key, value in full.state_dict().items())
    assert len(list((tmp_path / 'resumed').glob('updates.jsonl.uncommitted-*'))) == 1
    full_state, resumed_state = load_checkpoint(full_result['checkpoint']), load_checkpoint(second['checkpoint'])
    for key, values in full_state['optimizer']['state'].items():
        for name, value in values.items():
            assert torch.equal(value, resumed_state['optimizer']['state'][key][name])
    assert full_state['data_state'] == resumed_state['data_state']
    assert len(list((tmp_path / 'resumed/checkpoints').glob('rolling-*'))) == 2


def test_parameter_budget_and_eval_coverage():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('part07_experiments', Path(__file__).parents[1] / 'tools/part07_experiments.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from drm.models.gpt import GPT
    for vocab, context, expected in [(337, 256, 29984512), (337, 1024, 29984128), (8192, 256, 29939072)]:
        config = module.configuration(vocab, context)
        assert sum(p.numel() for p in GPT(config).parameters()) == expected
    tokenizer = CharTokenizer.from_texts(['abcdefghij', 'é'], byte_fallback=True)
    windows = module.evaluation_windows(tokenizer, ['abcdefghij', 'é'], 4)
    assert sum(len(labels) - first for _, labels, first in windows) == 13
