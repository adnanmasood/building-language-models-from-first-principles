"""Final 500M checkpoint versus pinned published GPT-2; no checkpoint selection."""
import gc
import json
from pathlib import Path
import time
import pyarrow.parquet as pq
import tiktoken
import torch
from safetensors.torch import load_file
from drm.data.shard import file_sha256
from drm.models.gpt import GPT, GPTConfig
from drm.models.load_gpt2 import load_gpt2_state_dict
from drm.models.base import Sampler
from drm.part08 import canonical_config, hellaswag_fields
from drm.part08_evaluation import evaluate_bpb, choice_inputs, score_windows, rank_choices, evaluation_prefix
from drm.train.checkpoint import load_checkpoint
from drm.train.target_budget import atomic_json
from part08_experiments import ROOT, settings, append, lineage

PROMPTS = [
    'The purpose of a scientific experiment is',
    'In a small village near the sea,',
    'A computer program can be described as',
    'The water cycle begins when',
    'When people disagree, a useful first step is',
    'Once upon a time, a little rabbit',
    'The history of mathematics includes',
    'To prepare a simple meal,',
    'One limitation of this explanation is',
    'The difference between evidence and opinion is',
]


def generation_panel(model, tokenizer):
    panel = []
    for prompt in PROMPTS:
        ids = tokenizer.encode_ordinary(prompt)
        row = {'prompt': prompt, 'prompt_token_ids': ids}
        for mode, temperature in [('greedy', 0.), ('sampled', .8)]:
            generated = model.generate_cached(ids, 64, Sampler(temperature=temperature, top_p=.95, seed=42))[len(ids):]
            raw = tokenizer.decode_bytes(generated)
            try:
                text, invalid = raw.decode('utf-8'), False
            except UnicodeDecodeError:
                text, invalid = raw.decode('utf-8', errors='replace'), True
            row[mode] = {'token_ids': generated, 'text': text, 'utf8_hex': raw.hex(), 'invalid_utf8': invalid,
                         'seed': 42, 'temperature': temperature, 'top_p': .95, 'generated_tokens': 64}
        panel.append(row)
    return panel


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = settings()
    training = ROOT/'training'
    campaign = json.loads((training/'campaign.json').read_text())
    assert campaign['status'] == 'article_milestone_complete' and campaign['targets'] == 500039680
    assert campaign['identity'] == identity and not campaign['full_campaign_complete']
    receipt = campaign['checkpoint']
    checkpoint = training/receipt['file']
    assert file_sha256(checkpoint) == receipt['sha256']
    state = load_checkpoint(checkpoint)
    assert state['targets'] == 500039680 and state['step'] == 3815 and state['scheduler']['horizon'] == 19109
    tokenizer = tiktoken.get_encoding('gpt2')
    hs_file = Path('data/references/hellaswag/data/validation-00000-of-00001.parquet')
    cases = pq.read_table(hs_file).to_pylist()
    assert len(cases) == 10042
    output = {'status': 'running', 'source_files': lineage(), 'training_identity': identity,
        'hellaswag_sha256': file_sha256(hs_file), 'hellaswag_rows': 10042, 'cases': [],
        'hellaswag_settings': {'shots': 0, 'context_limit': 1024, 'tokenizer': 'published GPT-2',
            'forward_precision': 'float32', 'loss_precision': 'float64',
            'prompt_truncation': 'same suffix for all four choices, reserve longest choice without using answer',
            'accuracy_normalization': 'cleaned ending Unicode character count, excluding added separator',
            'continuation': 'score entire ending, no terminal EOT; no EOT prefix on nonempty context'}}
    destination = ROOT/'evaluation'
    destination.mkdir(exist_ok=True)
    for name in ['part08-500m', 'published-gpt2']:
        start = time.perf_counter()
        if name == 'part08-500m':
            model = GPT(GPTConfig(**state['model_config']))
            model.load_state_dict(state['model'])
            digest = receipt['sha256']
        else:
            path = Path('data/references/gpt2/model.safetensors')
            digest = file_sha256(path)
            assert digest == '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
            model = load_gpt2_state_dict(load_file(path), canonical_config(1024))
        model.cuda().eval().float()
        folder = destination/name
        folder.mkdir(exist_ok=True)
        expected = {'checkpoint_sha256': digest, 'source_files': output['source_files'],
                    'hellaswag_sha256': output['hellaswag_sha256'], 'settings': output['hellaswag_settings']}
        if (folder/'identity.json').exists():
            assert json.loads((folder/'identity.json').read_text()) == expected
        else:
            atomic_json(folder/'identity.json', expected)
        if (folder/'heldout.json').exists():
            heldout = json.loads((folder/'heldout.json').read_text())
        else:
            heldout = {}
            for corpus in ['fineweb','tinystories']:
                texts = [json.loads(s)['text'] for s in Path(f'data/heldout/{corpus}/documents.jsonl').open()]
                heldout[corpus] = evaluate_bpb(model, texts, tokenizer, context=1024)
                heldout[corpus]['source_sha256'] = file_sha256(f'data/heldout/{corpus}/documents.jsonl')
                print(json.dumps({'model': name, 'corpus': corpus, **heldout[corpus]}), flush=True)
            atomic_json(folder/'heldout.json', heldout)
        ledger = folder/'hellaswag-rows.jsonl'
        previous = evaluation_prefix(ledger)
        assert len(previous) <= len(cases)
        assert all(row['label'] == int(cases[row['index']]['label']) for row in previous)
        scores = list(previous)
        for i in range(len(previous), len(cases)):
            context, endings, label = hellaswag_fields(cases[i])
            windows = choice_inputs(context, endings, tokenizer)
            values = score_windows(model, windows, batch=2)
            raw, normalized = rank_choices(values, endings)
            row = {'index': i, 'log_likelihoods': values, 'label': label,
                   'prediction': raw, 'normalized_prediction': normalized,
                   'correct': raw == label, 'normalized_correct': normalized == label,
                   'input_lengths': [len(x) for x, _, _ in windows],
                   'continuation_lengths': [len(y)-first for _, y, first in windows],
                   'ending_character_lengths': [len(s.removeprefix(' ')) for s in endings]}
            append(ledger, row)
            scores.append(row)
            if (i+1) % 100 == 0:
                print(json.dumps({'model': name, 'hellaswag_completed': i+1, 'total': len(cases),
                                  'elapsed_seconds': time.perf_counter()-start}), flush=True)
        assert len(scores) == 10042
        samples = generation_panel(model, tokenizer)
        atomic_json(folder/'samples.json', samples)
        row = {'model': name, 'checkpoint_sha256': digest, 'parameters': sum(p.numel() for p in model.parameters()),
               'model_context': model.context_length, 'common_evaluation_context': 1024, 'heldout': heldout,
               'hellaswag': {'count': len(scores), 'accuracy': sum(r['correct'] for r in scores)/len(scores),
                            'normalized_accuracy': sum(r['normalized_correct'] for r in scores)/len(scores),
                            'per_example_sha256': file_sha256(ledger)},
               'samples_sha256': file_sha256(folder/'samples.json'), 'elapsed_seconds_this_launch': time.perf_counter()-start}
        atomic_json(folder/'summary.json', row)
        output['cases'].append(row)
        atomic_json(destination/'evaluation.json', output)
        print(json.dumps(row), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    output['status'] = 'complete'
    atomic_json(destination/'evaluation.json', output)


if __name__ == '__main__':
    main()
