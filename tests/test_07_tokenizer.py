import pytest
from drm.tokenizers import CharTokenizer, BPETokenizer, BPETrainer

MIXED = "Hello world! العربية اردو 中文 😀\nprint('hello') <|endoftext|>"

@pytest.mark.unit
def test_lossless_custom_bpe_and_persistence(tmp_path):
    tokenizer = BPETrainer(300).train([MIXED] * 3)
    assert tokenizer.decode(tokenizer.encode(MIXED)) == MIXED
    assert tokenizer.decode(tokenizer.encode('Unseen 日本語 🚀')) == 'Unseen 日本語 🚀'
    path = tmp_path / 'bpe.json'
    tokenizer.save(path)
    assert BPETokenizer.load(path).encode(MIXED) == tokenizer.encode(MIXED)

@pytest.mark.unit
def test_character_fallback_is_explicit_and_lossless():
    tokenizer = CharTokenizer('abc', byte_fallback=True)
    assert tokenizer.decode(tokenizer.encode(MIXED)) == MIXED
    with pytest.raises(ValueError, match='unseen'):
        CharTokenizer('abc').encode('z')

@pytest.mark.fidelity
def test_gpt2_public_vocabulary_parity():
    import os
    if os.environ.get('DRM_RUN_TOKENIZER_FIDELITY') != '1':
        pytest.skip('set DRM_RUN_TOKENIZER_FIDELITY=1 after caching published GPT-2 vocabulary')
    import tiktoken
    tokenizer = BPETokenizer.from_gpt2()
    reference = tiktoken.get_encoding('gpt2')
    for text in [MIXED, ' leading spaces\n\n and tabs\t', "can't won't I've", '12345🙂', '']:
        assert tokenizer.encode(text) == reference.encode_ordinary(text)
