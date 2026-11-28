"""CLI checks exercise real checkpoint conversion, model execution, and BPB."""
import json
import hashlib
import math
import pytest
import torch
from drm.cli import main
from drm.infer.release import load_release, save_release
from drm.models.gpt import GPT, GPTConfig
from drm.tokenizers.chars import CharTokenizer
from drm.tokenizers.bpe import BPETokenizer
from drm.train.checkpoint import save_checkpoint, capture_rng_state

pytestmark = pytest.mark.unit


def make_checkpoint(tmp_path):
    tokenizer = CharTokenizer('ab é')
    tokenizer_path = tmp_path / 'tokenizer.json'
    tokenizer.save(tokenizer_path)
    model = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, d_model=8,
                          n_layers=1, n_heads=2, context_length=8)).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    checkpoint = tmp_path / 'checkpoint.pt'
    save_checkpoint(checkpoint, {'schema_version': 1, 'model': model.state_dict(),
        'model_class': 'drm.models.gpt.GPT', 'model_config': model.config.to_dict(),
        'optimizer': {}, 'rng': capture_rng_state(), 'data_state': {}, 'step': 0,
        'config': {}, 'scheduler': {}, 'tokens_seen': 0})
    return model, tokenizer, checkpoint, tokenizer_path


def export_args(checkpoint, tokenizer, destination):
    return ['export', '--checkpoint', str(checkpoint), '--tokenizer', str(tokenizer),
            '--output', str(destination), '--name', 'local-uniform-fixture']


def test_cli_checkpoint_release_sample_and_exact_bpb(tmp_path, capsys):
    original, tokenizer, checkpoint, tokenizer_path = make_checkpoint(tmp_path)
    release = tmp_path / 'release'
    assert main(export_args(checkpoint, tokenizer_path, release) + ['--trust-local-checkpoint']) == 0
    exported = json.loads(capsys.readouterr().out)
    assert not exported['manifest']['metadata']['verified_tokenizer_identity']
    loaded, _, _ = load_release(release)
    tokens = torch.tensor([[0, 1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(original(tokens), loaded(tokens))
    assert main(['sample', '--release', str(release), '--prompt', 'ab',
                 '--temperature', '0', '--max-new-tokens', '3']) == 0
    sampled = json.loads(capsys.readouterr().out)
    assert sampled['stopped_at_eot'] and sampled['completion'] == ''
    assert sampled['generated_tokens_including_eot'] == 1
    assert sampled['sampling']['temperature'] == 0 and not sampled['invalid_utf8_replaced']
    corpus = tmp_path / 'heldout.jsonl'
    corpus.write_text('\n'.join(json.dumps({'text': text}) for text in ['ab', 'é']) + '\n')
    result_path = tmp_path / 'bpb.json'
    assert main(['evaluate', '--release', str(release), '--input', str(corpus),
                 '--output', str(result_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    # Uniform logits: five content/EOT targets, four raw UTF-8 bytes, vocabulary 5.
    assert result['bpb'] == pytest.approx(5 * math.log2(tokenizer.vocab_size) / 4, abs=1e-10)
    assert result['targets_scored'] == 5 and result['bytes_scored'] == 4
    assert result['scope'] == 'full_supplied_file' and result['documents_scored'] == 2
    assert json.loads(result_path.read_text()) == result
    assert main(['evaluate', '--release', str(release), '--input', str(corpus), '--limit', '1']) == 0
    subset = json.loads(capsys.readouterr().out)
    assert subset['scope'] == 'subset_check' and subset['documents_scored'] == 1
    assert subset['evaluated_documents_sha256'] != result['evaluated_documents_sha256']


def test_cli_refuses_pickle_without_trust_and_mismatched_tokenizer_provenance(tmp_path, capsys):
    _, _, checkpoint, tokenizer_path = make_checkpoint(tmp_path)
    release = tmp_path / 'release'
    with pytest.raises(SystemExit) as error:
        main(export_args(tmp_path / 'does-not-exist.pt', tokenizer_path, release))
    assert error.value.code == 2
    assert '--trust-local-checkpoint' in capsys.readouterr().err
    assert not release.exists()
    (tmp_path / 'provenance.json').write_text(json.dumps({'tokenizer_sha256': '0' * 64}))
    with pytest.raises(SystemExit):
        main(export_args(checkpoint, tokenizer_path, release) + ['--trust-local-checkpoint'])
    assert 'differs from checkpoint provenance' in capsys.readouterr().err
    assert not release.exists()
    (tmp_path / 'provenance.json').write_text(json.dumps({
        'tokenizer_sha256': hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()}))
    assert main(export_args(checkpoint, tokenizer_path, release) + ['--trust-local-checkpoint']) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified['manifest']['metadata']['verified_tokenizer_identity']


def test_cli_invalid_utf8_requires_explicit_replacement(tmp_path, capsys):
    tokenizer = BPETokenizer()
    model = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, d_model=8,
                          n_layers=1, n_heads=2, context_length=8, tie_embeddings=False)).eval()
    with torch.no_grad():
        for parameter in model.parameters(): parameter.zero_()
        model.final_norm.bias[0] = 1
        model.lm_head.weight[0xE2, 0] = 1
    release = tmp_path / 'bytes-release'
    save_release(model, tokenizer, release, model_name='partial-utf8-fixture')
    arguments = ['sample', '--release', str(release), '--prompt', 'a',
                 '--temperature', '0', '--max-new-tokens', '1']
    with pytest.raises(SystemExit): main(arguments)
    assert '--replace-invalid-utf8' in capsys.readouterr().err
    assert main(arguments + ['--replace-invalid-utf8']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['completion'] == '\ufffd' and result['completion_ids'] == [0xE2]
    assert result['invalid_utf8_replaced'] and result['replacement_requested']
    arguments[-1] = '3'
    assert main(arguments + ['--replace-invalid-utf8', '--kv-cache']) == 0
    cached = json.loads(capsys.readouterr().out)
    assert cached['completion_ids'] == [0xE2] * 3
    assert cached['generated_tokens_including_eot'] == 3
    assert cached['context_policy'] == 'fixed window with KV cache'


def test_cli_refuses_unsupported_architecture(tmp_path, capsys):
    _, _, checkpoint, tokenizer_path = make_checkpoint(tmp_path)
    state = torch.load(checkpoint, weights_only=False)
    state['model_class'] = 'external.unknown.Model'
    save_checkpoint(checkpoint, state)
    with pytest.raises(SystemExit):
        main(export_args(checkpoint, tokenizer_path, tmp_path / 'release') + ['--trust-local-checkpoint'])
    assert 'supported model_class' in capsys.readouterr().err
