"""Resume evidence, effective-batch equivalence, and pre-update finite guards."""
import copy
import json
import random
import numpy as np
import pytest
import torch
from drm.data.shard import write_shards
from drm.part08 import Part08GPT, FixedStream, optimizer_for
from drm.models.gpt import GPTConfig
from drm.part08_training import Engine, save_progress, restore_progress, tensor_comparison
from drm.train.schedule import schedule_spec


def setup(tmp_path, micro=2, schedule=None):
    path = tmp_path / 'data'
    if not (path / 'manifest.json').exists():
        manifest = write_shards([list(range(1, 20))] * 12, path, vocab_size=32, eot_id=0, shard_tokens=51)
    else:
        manifest = path / 'manifest.json'
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    model = Part08GPT(GPTConfig(32, context_length=8, d_model=16, n_layers=2, n_heads=2,
                               d_ff=32, activation='gelu_new', use_sdpa=True)).double()
    return Engine(model, optimizer_for(model), FixedStream(manifest), microbatch=micro,
                  effective_batch=4, precision='fp64', backend='sdpa', device='cpu', schedule=schedule)


def test_effective_batch_gradient_equivalence(tmp_path):
    a, b = setup(tmp_path, 1), setup(tmp_path, 4)
    ar, br = a.update(0), b.update(0)
    assert ar['valid_targets'] == br['valid_targets'] == 32
    assert a.stream.cursor == b.stream.cursor == 32
    assert ar['loss'] == pytest.approx(br['loss'], abs=1e-13)
    for left, right in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('schedule', [None, schedule_spec(schedule='cosine', learning_rate=.0006,
                         total_steps=15, warmup_steps=3)])
def test_resume_restores_model_optimizer_schedule_rng_and_cursor(tmp_path, schedule):
    a = setup(tmp_path, schedule=schedule)
    a.update(0)
    folder = tmp_path / 'run'
    folder.mkdir()
    ledger = folder / 'updates.jsonl'
    ledger.write_text(json.dumps({'step': 1}) + '\n')
    receipt = save_progress(a, folder, step=1, identity={'source': 'test'}, milestone=False)
    latest = (folder / 'latest.json').read_bytes()
    a.update(1)
    # Simulate publication of a newer checkpoint before its latest-pointer
    # commit; restart must keep this evidence and replay from the committed one.
    orphan = save_progress(a, folder, step=2, identity={'source': 'test'}, milestone=False)
    (folder / 'latest.json').write_bytes(latest)
    expected_rng = torch.rand(3)
    with ledger.open('a') as f:
        f.write('{"uncommitted":true}\n')
    b = setup(tmp_path, schedule=schedule)
    step = restore_progress(b, folder, identity={'source': 'test'})
    assert step == 1
    assert ledger.read_text() == json.dumps({'step': 1}) + '\n'
    assert len(list(folder.glob('updates.uncommitted-*.jsonl'))) == 1
    assert not (folder / orphan['file']).exists()
    assert len(list((folder / 'checkpoints').glob('rolling-step00002.pt.uncommitted-*'))) == 1
    b.update(step)
    assert tensor_comparison(a.model.state_dict(), b.model.state_dict(), atol=0, rtol=0)['passed']
    assert tensor_comparison(a.optimizer.state_dict(), b.optimizer.state_dict(), atol=0, rtol=0)['passed']
    assert torch.equal(expected_rng, torch.rand(3))
    assert a.stream.state_dict() == b.stream.state_dict()
    if schedule is not None:
        assert b.optimizer.param_groups[0]['lr'] == pytest.approx(.0004)
        with pytest.raises(ValueError, match='schedule'):
            restore_progress(setup(tmp_path), folder, identity={'source': 'test'})
    with pytest.raises(ValueError, match='identity'):
        restore_progress(b, folder, identity={'source': 'other'})
    ledger.write_text('bad committed prefix\n')
    with pytest.raises(ValueError, match='ledger'):
        restore_progress(b, folder, identity={'source': 'test'})


def test_nonfinite_loss_never_updates_parameters(tmp_path):
    engine = setup(tmp_path)
    original = copy.deepcopy(engine.model.state_dict())
    engine.loss_function = lambda logits, labels: logits.sum() * float('nan')
    with pytest.raises(FloatingPointError):
        engine.update(0)
    assert tensor_comparison(original, engine.model.state_dict(), atol=0, rtol=0)['passed']
    assert not engine.optimizer.state


def test_checksum_rejects_changed_checkpoint(tmp_path):
    engine = setup(tmp_path)
    engine.update(0)
    folder = tmp_path / 'run'
    folder.mkdir()
    (folder / 'updates.jsonl').write_text('{}\n')
    receipt = save_progress(engine, folder, step=1, identity={}, milestone=False)
    with (folder / receipt['file']).open('r+b') as f:
        f.write(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        restore_progress(engine, folder, identity={})
