"""Small independently checked Part 7 examples; no invented training results."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch
import regex
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from drm.tokenizers.bpe import BPETrainer, merge_pair, GPT2_PATTERN
from drm.models.gpt import GPT, GPTConfig
from drm.models.attention import causal_mask


def main():
    texts = ['banana banana bandana']
    pieces = [list(piece.encode()) for text in texts for piece in regex.findall(GPT2_PATTERN, text)]
    trainer = BPETrainer(265)
    learned = trainer.train(texts)
    trace = []
    vocab = {i: bytes([i]) for i in range(256)}
    for left, right, new in learned.merges:
        frequencies = Counter(pair for word in pieces for pair in zip(word, word[1:]))
        winner = min(frequencies, key=lambda pair: (-frequencies[pair], pair))
        assert winner == (left, right)
        before = [list(w) for w in pieces]
        pieces = [list(merge_pair(w, winner, new)) for w in pieces]
        vocab[new] = vocab[left] + vocab[right]
        trace.append({'pair': list(winner), 'count': frequencies[winner], 'new_id': new,
                      'new_bytes_hex': vocab[new].hex(), 'new_display': repr(vocab[new]),
                      'before_ids': before, 'after_ids': pieces})
    fixtures = []
    for text in ['café🙂', 'cafe\u0301', '<|endoftext|>', ' hello', 'hello', 'aaaaa']:
        ids = learned.encode(text)
        assert learned.decode(ids) == text
        fixtures.append({'text': text, 'unicode_codepoints': [f'U+{ord(c):04X}' for c in text],
                         'utf8_bytes': list(text.encode()), 'codepoint_count': len(text),
                         'utf8_byte_count': len(text.encode()), 'custom_toy_ids': ids,
                         'regex_pieces': regex.findall(GPT2_PATTERN, text)})
    torch.manual_seed(7)
    cfg = GPTConfig(vocab_size=23, context_length=16, d_model=16, n_layers=2, n_heads=4)
    model = GPT(cfg).double().eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    cache = model.new_cache()
    with torch.no_grad():
        first = model(ids[:, :3], cache)
        prefill_shapes = [{k: list(v.shape) for k, v in layer.items()} for layer in cache]
        second = model(ids[:, 3:], cache)
        cached = torch.cat([first, second], dim=1)
        full = model(ids)
        error = (cached - full).abs().max().item()
    assert error < 1e-10
    result = {'status': 'complete', 'toy_corpus': texts, 'toy_target_vocab': 265,
              'toy_actual_vocab': learned.vocab_size, 'toy_eot_id': learned.eot_id,
              'bpe_trace': trace, 'unicode_fixtures': fixtures,
              'overlap_fixture': {'ids': [97]*5, 'count_aa': 4, 'merged_ids': list(merge_pair([97]*5, (97,97), 256))},
              'cache': {'config': cfg.to_dict(), 'tokens': ids.tolist(),
                        'prefill_shapes': prefill_shapes,
                        'after_chunk_shapes': [{k: list(v.shape) for k,v in layer.items()} for layer in cache],
                        'chunk_mask_offset3_q2_k5': causal_mask(2,5,offset=3).int().tolist(),
                        'fp64_max_abs': error}}
    output = ROOT / 'results/part07/full-study/fixtures.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
