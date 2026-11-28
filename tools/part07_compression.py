"""Measure frozen tokenizers on aligned FLORES text and separate tiny fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from drm.tokenizers import CharTokenizer, BPETokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(texts, tokenizer):
    counts, byte_counts, codepoints, payload_sizes = [], [], [], []
    for text in texts:
        ids = tokenizer.encode(text)
        if tokenizer.eot_id in ids or tokenizer.decode(ids) != text:
            raise ValueError('ordinary text failed exact lossless tokenization')
        payload = [tokenizer.id_to_bytes[i] if isinstance(tokenizer, CharTokenizer)
                   else tokenizer.vocab[i] for i in ids]
        if b''.join(payload) != text.encode('utf-8'):
            raise ValueError('token payloads differ from original UTF-8')
        counts.append(len(ids))
        byte_counts.append(len(text.encode('utf-8')))
        codepoints.append(len(text))
        payload_sizes.extend(map(len, payload))
    tokens, raw_bytes, cp = sum(counts), sum(byte_counts), sum(codepoints)
    return {'sentences': len(texts), 'ordinary_tokens': tokens,
            'raw_utf8_bytes': raw_bytes, 'unicode_codepoints': cp,
            'bytes_per_token': raw_bytes / tokens,
            'tokens_per_codepoint': tokens / cp,
            'tokens_per_sentence_mean': tokens / len(texts),
            'tokens_per_sentence_quantiles_p10_p50_p90': np.quantile(counts, [.1,.5,.9]).tolist(),
            'token_payload_byte_quantiles_p10_p50_p90': np.quantile(payload_sizes, [.1,.5,.9]).tolist(),
            'sentence_token_counts': counts, 'sentence_byte_counts': byte_counts,
            'roundtrip_failures': 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--char-tokenizer', required=True, type=Path)
    p.add_argument('--bpe-tokenizer', required=True, type=Path)
    p.add_argument('--languages', type=Path, default=ROOT / 'data/part07-language-audit')
    p.add_argument('--output', type=Path, default=ROOT / 'results/part07/full-study/compression.json')
    args = p.parse_args()
    manifest = json.loads((args.languages / 'manifest.json').read_text())
    char = CharTokenizer.load(args.char_tokenizer)
    bpe = BPETokenizer.load(args.bpe_tokenizer)
    reference = BPETokenizer.from_gpt2()
    tokenizers = {'frozen_character': char, 'trained_bpe': bpe, 'published_gpt2': reference}
    output = {'protocol': 'part07-aligned-compression-v1', 'status': 'complete',
              'corpus': manifest, 'framing': 'ordinary tokens only; no EOT; no file line separators',
              'aggregation': 'ratio of corpus totals; sentence quantiles separately',
              'interpretation': 'descriptive compression audit, not language understanding or universal fairness',
              'tokenizers': {name: {'vocab_size': tok.vocab_size, 'eot_id': tok.eot_id}
                             for name,tok in tokenizers.items()}, 'languages': {}, 'separate_fixtures': []}
    output['tokenizers']['frozen_character']['file_sha256'] = sha(args.char_tokenizer)
    output['tokenizers']['trained_bpe']['file_sha256'] = sha(args.bpe_tokenizer)
    for language, info in manifest['languages'].items():
        path = args.languages / f'{language}.dev'
        if sha(path) != info['file_sha256']:
            raise ValueError('language source hash changed')
        texts = path.read_text().splitlines()
        if len(texts) != 997 or sum(len(t.encode('utf-8')) for t in texts) != info['source_bytes_excluding_line_separators']:
            raise ValueError('aligned source counts differ')
        output['languages'][language] = {name: measure(texts, tok) for name,tok in tokenizers.items()}
    for name,text in [('emoji', '🙂🙃🙂 👩🏽\u200d💻'), ('code', 'def square(x):\n    return x * x\n'),
                      ('composed', 'café'), ('decomposed', 'cafe\u0301')]:
        output['separate_fixtures'].append({'name': name, 'text': text,
            'metrics': {key: measure([text], tok) for key,tok in tokenizers.items()}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({language: {name: {k: v for k,v in row.items()
                                      if k in ('ordinary_tokens','raw_utf8_bytes','bytes_per_token','tokens_per_codepoint')}
                                  for name,row in values.items()}
                      for language,values in output['languages'].items()}, indent=2))


if __name__ == '__main__':
    main()
