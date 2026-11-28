import math
import pytest
import torch
from torch import nn
from drm.models.gpt import GPT, GPTConfig
from drm.infer import decode_generated, decode_completion
from drm.infer.quantize import Int8Linear, quantize_int8, storage_bytes, nvfp4_capability, quantize_nvfp4
from drm.infer.decode_bench import benchmark_decode
from drm.infer.release import save_release, load_release
from drm.eval.distinct_n import distinct_n
from drm.eval.closing_rate import closing_rate, evaluate_closing_rate
from drm.eval.spelling import character_count, evaluate_spelling
from drm.eval.contamination import audit_contamination, ngram_hashes
from drm.eval.memorization import common_prefix_length, evaluate_memorization
from drm.eval.harness import CausalEvaluator
from drm.tokenizers.chars import CharTokenizer
from drm.tokenizers.bpe import BPETokenizer

pytestmark = pytest.mark.unit


def test_int8_linear_known_quantization_and_zero_row():
    layer = nn.Linear(4, 2)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[127., -64., 0., 32.], [0., 0., 0., 0.]]))
        layer.bias.copy_(torch.tensor([3., 2.]))
    quantized = Int8Linear.from_linear(layer)
    x = torch.tensor([[1., 2., 3., 4.]])
    assert torch.equal(quantized(x), torch.tensor([[130., 2.]]))
    assert torch.isfinite(quantized.scale).all()
    assert quantized.weight_int8.dtype == torch.int8


def test_int8_model_preserves_shared_head_and_has_finite_bounded_error():
    torch.manual_seed(9)
    original = GPT(GPTConfig(vocab_size=23, d_model=32, n_layers=2, n_heads=4, context_length=16)).eval()
    compressed, report = quantize_int8(original)
    assert compressed is not original and isinstance(original.blocks[0].attn.q_proj, nn.Linear)
    assert compressed.lm_head.weight is compressed.token_embedding.weight
    assert report["storage_bytes_after"] < report["storage_bytes_before"]
    assert not report["accelerated_int8_kernel"]
    x = torch.tensor([[1, 3, 4, 5, 2, 9]])
    with torch.no_grad():
        error = (compressed(x) - original(x)).abs().max().item()
    assert error < 0.02
    assert storage_bytes(compressed) == report["storage_bytes_after"]


def test_nvfp4_guard_does_not_claim_unverified_execution():
    status = nvfp4_capability()
    assert not status["available"]
    assert status["status"] in {"unsupported_device", "unverified_backend"}
    with pytest.raises(RuntimeError, match="verified NVFP4"):
        quantize_nvfp4(nn.Linear(3, 2))


def test_decode_benchmark_preserves_output_and_records_observations():
    torch.manual_seed(11)
    model = GPT(GPTConfig(vocab_size=17, context_length=16, d_model=16, n_heads=2, n_layers=1))
    cached = benchmark_decode(model, [1, 2, 3], new_tokens=5, repeats=1, warmup=0, use_cache=True)
    uncached = benchmark_decode(model, [1, 2, 3], new_tokens=5, repeats=1, warmup=0, use_cache=False)
    assert cached["runs"][0]["generated_ids"] == uncached["runs"][0]["generated_ids"]
    assert cached["runs"][0]["kv_cache_bytes"] > 0 and uncached["runs"][0]["kv_cache_bytes"] == 0
    assert cached["runs"][0]["total_seconds"] > 0 and model.training
    assert cached["illustrative_weight_streaming_bound_tokens_s"] is None


def test_distinct_n_does_not_form_cross_sample_ngrams():
    result = distinct_n(["a b a", "b a"], 2)
    assert result["unique_ngrams"] == 2 and result["total_ngrams"] == 3
    assert result["distinct_n"] == pytest.approx(2 / 3)
    assert distinct_n(["a", "b"], 2)["distinct_n"] is None


def test_delimiters_escape_nesting_and_span():
    assert closing_rate('(x [y]) "[quoted]"')["closing_rate"] == 1
    result = closing_rate("([)]")
    assert result["opened"] == 2 and result["closed_within_span"] == 1
    assert result["unmatched_closers"] == 1 and result["unclosed"] == 1
    assert closing_rate(r'\"literal\"')["opened"] == 0
    assert closing_rate('"abcdef"', max_span=3)["closed_late"] == 1
    assert closing_rate("don't count apostrophes")["opened"] == 0
    assert evaluate_closing_rate(["(yes)", "(no"])["closing_rate"] == 0.5


def test_contamination_exact_vs_normalized_overlap_and_boundaries():
    report = audit_contamination(["One, TWO three four", "a b", "c d", "unique"],
                                 {"near": "one two three four", "boundary": "a b c d", "exact": "unique"}, n=3)
    rows = {x["evaluation_id"]: x for x in report["records"]}
    assert rows["near"]["overlap_fraction"] == 1 and rows["near"]["exact_document_matches"] == 0
    assert rows["boundary"]["matching_ngrams"] == 0
    assert rows["exact"]["exact_document_matches"] == 1 and rows["exact"]["overlap_fraction"] is None
    assert ngram_hashes("ONE two THREE", 3) == ngram_hashes("one, two; three!", 3)


class TextTokenizer:
    eot_id = 0
    def encode(self, text): return list(text.encode())
    def decode(self, ids): return bytes(x for x in ids if x).decode()


def test_spelling_expected_answers_and_recorded_parsing():
    assert character_count("strawberry", "r") == 3
    class CountModel:
        context_length = 512
        def generate(self, ids, max_new_tokens, sampler): return ids + TextTokenizer().encode(" 3\n")
    report = evaluate_spelling(CountModel(), TextTokenizer(), [{"word": "strawberry", "character": "r"}])
    assert report["accuracy"] == 1 and report["records"][0]["output"] == " 3\n"


@pytest.mark.parametrize("answer, prediction", [("-3", -3), ("3.5", None), ("3e2", None), ("\x003", None)])
def test_spelling_does_not_accept_partial_numbers_or_answers_after_eot(answer, prediction):
    class Answer:
        context_length = 512
        def generate(self, ids, max_new_tokens, sampler): return ids + TextTokenizer().encode(answer)
    report = evaluate_spelling(Answer(), TextTokenizer(), [{"word": "strawberry", "character": "r"}])
    assert report["records"][0]["prediction"] == prediction
    assert report["accuracy"] == 0


def test_memorization_records_actual_suffix_comparison():
    assert common_prefix_length("abc", "abz") == 2
    class Replay:
        context_length = 32
        def generate(self, ids, max_new_tokens, sampler): return ids + TextTokenizer().encode("defghi")
    report = evaluate_memorization(Replay(), TextTokenizer(), ["abcdefghi", "xxxabcabc"],
                                   count=2, prefix_chars=3, continuation_chars=3, max_new_tokens=6)
    assert report["verbatim_rate"] == 0.5 and report["probes"] == 2
    assert report["mean_common_prefix_chars"] == 1.5


def test_generated_partial_utf8_is_displayed_without_altering_roundtrip():
    tokenizer = BPETokenizer()
    assert decode_generated(tokenizer, [0xE2]) == "\ufffd"
    text = "مرحبا 🙂"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert decode_completion(tokenizer, tokenizer.encode("before") + [tokenizer.eot_id] + tokenizer.encode("after")) == "before"


def test_harness_likelihood_counts_every_target_once_and_resets_documents():
    tokenizer = CharTokenizer("abcd ")
    class Uniform(nn.Module):
        context_length = 4
        def __init__(self):
            super().__init__(); self.anchor = nn.Parameter(torch.zeros(())); self.shapes = []
        def forward(self, tokens):
            self.shapes.append(tokens.shape[1])
            return torch.zeros(*tokens.shape, tokenizer.vocab_size) + self.anchor
    model = Uniform(); scorer = CausalEvaluator(model, tokenizer)
    scores = scorer.loglikelihood([("abc ", "d"), ("", "abcdabcdab")])
    assert scores[0][0] == pytest.approx(-2 * math.log(tokenizer.vocab_size), abs=1e-6)
    assert scores[1][0] == pytest.approx(-10 * math.log(tokenizer.vocab_size), abs=1e-6)
    assert not scores[0][1] and max(model.shapes) <= 4 and model.training
    rolling = scorer.loglikelihood_rolling(["abcdabcdab", "ab", ""])
    assert rolling == pytest.approx([-10 * math.log(6), -2 * math.log(6), 0], abs=1e-6)


def test_harness_generation_stops_and_rejects_sampling():
    tokenizer = CharTokenizer("ab!")
    class Alternating(nn.Module):
        context_length = 8
        def __init__(self): super().__init__(); self.anchor = nn.Parameter(torch.zeros(()))
        def forward(self, tokens):
            values = torch.full((*tokens.shape, tokenizer.vocab_size), -10.) + self.anchor
            next_id = tokenizer.encode("b")[0] if tokens[0,-1] == tokenizer.encode("a")[0] else tokenizer.encode("!")[0]
            values[..., next_id] = 10
            return values
    scorer = CausalEvaluator(Alternating(), tokenizer)
    assert scorer.generate_until([("a", {"until": "!", "max_gen_toks": 5})]) == ["b"]
    with pytest.raises(ValueError, match="greedy"):
        scorer.generate_until([("a", {"do_sample": True})])


def test_native_release_roundtrip_and_checksum_enforcement(tmp_path):
    torch.manual_seed(4)
    tokenizer = CharTokenizer("abcde ")
    model = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, d_model=16, n_heads=2,
                          n_layers=2, context_length=16, position="rope", norm="rmsnorm",
                          activation="swiglu", n_kv_heads=1)).eval()
    directory = tmp_path / "release"
    manifest = save_release(model, tokenizer, directory, model_name="drm-unit-modern")
    loaded, restored_tokenizer, restored_manifest = load_release(directory)
    tokens = torch.tensor([[0] + tokenizer.encode("ab c")])
    with torch.no_grad():
        assert torch.equal(model(tokens), loaded(tokens))
    assert restored_tokenizer.encode("abc") == tokenizer.encode("abc")
    assert restored_manifest == manifest
    assert loaded.lm_head.weight is loaded.token_embedding.weight
    with pytest.raises(FileExistsError):
        save_release(model, tokenizer, directory, model_name="must-not-overwrite")
    with (directory / "tokenizer.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        load_release(directory)
