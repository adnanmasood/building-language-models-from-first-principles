import os
import pytest
import torch
from drm.models.base import Sampler
from drm.models.gpt import GPT, GPTConfig
from drm.models.load_gpt2 import from_hf_gpt2


@pytest.mark.unit
@pytest.mark.parametrize("position,n_kv_heads,use_sdpa", [("learned", 4, False), ("rope", 2, False), ("rope", 1, True)])
def test_cached_logits_equal_full_recomputation(position, n_kv_heads, use_sdpa):
    torch.manual_seed(11)
    model = GPT(GPTConfig(vocab_size=23, context_length=160, d_model=32, n_heads=4,
        n_layers=2, position=position, n_kv_heads=n_kv_heads, use_sdpa=use_sdpa)).eval()
    tokens = torch.randint(23, (2, 140))
    with torch.no_grad():
        expected = model(tokens)
        cache = model.new_cache()
        chunks = [model(tokens[:, :12], cache)]
        for i in range(12, 140):
            chunks.append(model(tokens[:, i:i + 1], cache))
        actual = torch.cat(chunks, dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    assert all(c["k"].shape == (2, n_kv_heads, 140, 8) for c in cache)


@pytest.mark.unit
def test_cache_offset_multi_token_chunks_and_greedy_generation():
    torch.manual_seed(5)
    model = GPT(GPTConfig(vocab_size=17, context_length=32, d_model=16, n_heads=2, n_layers=2)).eval()
    tokens = torch.randint(17, (1, 12))
    cache = model.new_cache()
    with torch.no_grad():
        first, second = model(tokens[:, :5], cache), model(tokens[:, 5:], cache)
        torch.testing.assert_close(torch.cat((first, second), 1), model(tokens), atol=1e-5, rtol=0)
    prompt = [1, 3, 4]
    assert model.generate(prompt, 12, Sampler(temperature=0)) == model.generate_cached(prompt, 12, Sampler(temperature=0))
    with pytest.raises(ValueError, match="context"):
        model.generate_cached(prompt, 100)


@pytest.mark.parametrize('fault', ['missing_v', 'dtype', 'shape', 'length', 'overflow'])
def test_cache_errors_do_not_partially_advance_layers(fault):
    model = GPT(GPTConfig(vocab_size=17, context_length=8, d_model=16, n_heads=2, n_layers=2)).eval()
    tokens = torch.tensor([[1, 2, 3]])
    cache = model.new_cache()
    with torch.no_grad():
        model(tokens, cache)
    if fault == 'missing_v':
        del cache[1]['v']
    elif fault == 'dtype':
        cache[1] = {key: value.double() for key, value in cache[1].items()}
    elif fault == 'shape':
        cache[1]['v'] = cache[1]['v'][:, :, :, :-1]
    elif fault == 'length':
        cache[1] = {key: value[:, :, :-1] for key, value in cache[1].items()}
    before = cache[0]['k'].clone()
    with torch.no_grad(), pytest.raises(ValueError):
        model(tokens.repeat(1, 2) if fault == 'overflow' else tokens[:, :1], cache)
    assert torch.equal(cache[0]['k'], before)


@pytest.mark.fidelity
def test_gpt2_published_checkpoint_parity():
    path = os.environ.get("DRM_GPT2_CHECKPOINT")
    if not path:
        pytest.skip("set DRM_GPT2_CHECKPOINT to an acquired local GPT-2 124M checkpoint")
    transformers = pytest.importorskip("transformers")
    reference = transformers.GPT2LMHeadModel.from_pretrained(path, local_files_only=True,
                                                           attn_implementation="eager").eval()
    ours = from_hf_gpt2(reference)
    tokens = torch.tensor([[15496, 995, 0, 198, 464, 2068, 7586]])
    with torch.no_grad():
        expected, actual = reference(tokens).logits, ours(tokens)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


@pytest.mark.fidelity
def test_published_gpt2_cache_precision_audit():
    path = os.environ.get("DRM_GPT2_CHECKPOINT")
    if not path:
        pytest.skip("set DRM_GPT2_CHECKPOINT for the published-weight cache precision audit")
    transformers = pytest.importorskip("transformers")
    reference = transformers.GPT2LMHeadModel.from_pretrained(path, local_files_only=True,
                                                           attn_implementation="eager").eval()
    ours = from_hf_gpt2(reference)
    generator = torch.Generator().manual_seed(52)
    tokens = torch.randint(0, reference.config.vocab_size, (1, 32), generator=generator)
    with torch.no_grad():
        for dtype in (torch.float32, torch.float64):
            ours.to(dtype); reference.to(dtype)
            full = ours(tokens)
            cache = ours.new_cache(); our_chunks = [ours(tokens[:, :8], cache)]
            result = reference(tokens[:, :8], use_cache=True)
            reference_chunks, reference_cache = [result.logits], result.past_key_values
            for index in range(8, 32):
                our_chunks.append(ours(tokens[:, index:index + 1], cache))
                result = reference(tokens[:, index:index + 1], past_key_values=reference_cache, use_cache=True)
                reference_chunks.append(result.logits); reference_cache = result.past_key_values
            cached, reference_cached = torch.cat(our_chunks, 1), torch.cat(reference_chunks, 1)
            torch.testing.assert_close(cached, reference_cached, atol=1e-4 if dtype == torch.float32 else 1e-10, rtol=0)
            if dtype == torch.float64:
                torch.testing.assert_close(cached, full, atol=1e-10, rtol=0)


@pytest.mark.fidelity
def test_gpt2_random_reference_architecture_parity_offline():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(123)
    config = transformers.GPT2Config(vocab_size=37, n_positions=32, n_embd=24,
        n_layer=2, n_head=3, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
        bos_token_id=0, eos_token_id=0)
    config._attn_implementation = "eager"
    reference = transformers.GPT2LMHeadModel(config).eval()
    ours = from_hf_gpt2(reference)
    tokens = torch.randint(37, (2, 11))
    with torch.no_grad():
        expected, actual = reference(tokens).logits, ours(tokens)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
