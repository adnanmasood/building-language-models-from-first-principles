"""Current-source GPT-2/tokenizer numerical evidence from an offline checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from drm.models.load_gpt2 import from_hf_gpt2
from drm.models.base import Sampler
from drm.tokenizers import BPETokenizer
from drm.data.token_documents import file_hash


def main():
    from transformers import GPT2LMHeadModel
    import transformers
    import tiktoken
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    reference = GPT2LMHeadModel.from_pretrained(args.checkpoint, local_files_only=True,
                                              attn_implementation='eager').eval()
    model = from_hf_gpt2(reference).eval()
    ours, tokenizer = BPETokenizer.from_gpt2(), tiktoken.get_encoding('gpt2')
    fixtures = ['café🙂', 'cafe\u0301', 'مرحبا بالعالم', 'اردو زبان', '你好世界',
                'hello', ' hello', '  hello', '\n\nhello\tworld', '<|endoftext|>',
                "don't he'll they've", '1234567890', 'a\u200db', '👩🏽\u200d💻', '🙂🙃🙂',
                'def f(x):\n    return x + 1\n', 'A\x00B', '中文，标点。', '𝄞', '']
    docs = [json.loads(line)['text'] for line in (ROOT / 'data/tinystories/train.jsonl').read_text().splitlines()[:1000]]
    mismatch = roundtrip = 0
    for text in docs + fixtures:
        ids = ours.encode(text)
        mismatch += ids != tokenizer.encode_ordinary(text)
        roundtrip += ours.decode(ids) != text
    assert mismatch == roundtrip == 0
    result = {'status': 'running', 'protocol': 'part07-published-fidelity-v1',
              'torch': torch.__version__, 'transformers': transformers.__version__, 'tiktoken': tiktoken.__version__,
              'parameters': sum(p.numel() for p in model.parameters()),
              'checkpoint_revision': args.checkpoint.name,
              'weights_sha256': file_hash(args.checkpoint / 'model.safetensors'),
              'config_sha256': file_hash(args.checkpoint / 'config.json'),
              'source_sha256': {str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'src/drm').rglob('*.py'))},
              'tokenizer': {'documents': len(docs), 'unicode_fixtures': fixtures, 'id_mismatches': mismatch,
                            'roundtrip_failures': roundtrip, 'vocab_size': ours.vocab_size, 'eot_id': ours.eot_id},
              'cases': [], 'greedy_generation': []}
    cases = [torch.tensor([tokenizer.encode_ordinary(text)]) for text in
             ['Hello world! The quick brown fox jumps over the lazy dog.',
              'Once upon a time, a little girl found a red ball in the garden.',
              'café🙂 اردو 你好\nThe next token depends on the prefix.']]
    with torch.no_grad():
        for index, prompt in enumerate(cases):
            our_ids = model.generate_cached(prompt[0].tolist(), 32, Sampler(temperature=0))
            reference_ids = prompt[0].tolist()
            past, current = None, prompt
            for _ in range(32):
                output = reference(current, past_key_values=past, use_cache=True)
                past = output.past_key_values
                current = output.logits[:, -1].argmax(-1, keepdim=True)
                reference_ids.append(current.item())
            assert our_ids == reference_ids
            result['greedy_generation'].append({'fixture':index, 'generated_tokens':32,
                    'identical_ids':True, 'our_ids':our_ids, 'reference_ids':reference_ids})
    for dtype in [torch.float32, torch.float64]:
        model.to(dtype)
        reference.to(dtype)
        for index, tokens in enumerate(cases):
            with torch.no_grad():
                full, ref_full = model(tokens), reference(tokens).logits
                cache, chunk_size = model.new_cache(), 5
                chunks, refs, ref_cache = [], [], None
                for offset in range(0, tokens.shape[1], chunk_size):
                    chunk = tokens[:, offset:offset+chunk_size]
                    chunks.append(model(chunk, cache))
                    output = reference(chunk, past_key_values=ref_cache, use_cache=True)
                    refs.append(output.logits)
                    ref_cache = output.past_key_values
                cached, ref_cached = torch.cat(chunks, 1), torch.cat(refs, 1)
                full_error = (full - ref_full).abs().max().item()
                cached_error = (cached - ref_cached).abs().max().item()
                cache_full_error = (cached - full).abs().max().item()
                tolerance = 1e-4 if dtype == torch.float32 else 1e-10
                assert full_error < tolerance and cached_error < tolerance
                if dtype == torch.float64:
                    assert cache_full_error < 1e-10
                result['cases'].append({'fixture':index, 'dtype':str(dtype), 'token_ids':tokens.tolist(),
                    'chunk_size':chunk_size, 'full_vs_reference_max_abs':full_error,
                    'cached_vs_reference_cached_max_abs':cached_error,
                    'cached_vs_full_max_abs':cache_full_error, 'reference_atol':tolerance,
                    'reference_rtol':0, 'passed':True})
    result['status'] = 'complete'
    path = ROOT / 'results/part07/full-study/published-fidelity.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'source_sha256'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
