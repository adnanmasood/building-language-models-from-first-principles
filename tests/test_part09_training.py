"""Budget and lineage regression tests for the separate Part 9 study."""
from dataclasses import replace
import hashlib
import json

import pytest

from drm import part09_training as study
from drm.part08 import HORIZON, TARGETS_PER_UPDATE, lr_for
from drm.train.schedule import scheduled_lr


def test_approved_budget_uses_exact_counts_and_preserves_anchor_schedule():
    ladder = study.ladder_plan()
    assert [rung.stop_updates for rung in ladder] == [61, 111, 188, 279, 474, 763]
    assert [rung.warmup_updates for rung in ladder] == [8, 15, 25, 37, 63, 100]
    assert [rung.horizon_updates for rung in ladder] == [1513, 2767, 4690, 6973, 11870, HORIZON]
    assert sum(rung.target_count for rung in ladder[:-1]) == 145_883_136
    anchor = ladder[-1]
    assert anchor.params_total == 125_226_240
    assert anchor.target_count == 100_007_936
    assert all(rung.warmup_updates < rung.stop_updates < rung.horizon_updates for rung in ladder)
    assert all(scheduled_lr(step, anchor.schedule()) == lr_for(step) for step in range(anchor.stop_updates + 1))
    with pytest.raises(ValueError, match='only the six'):
        study.model_config('drm-gpt3m-350m')


def test_update_ledger_rejects_missing_or_mismatched_targets_and_schedule():
    rung = study.ladder_plan()[0]
    row = {'step': 1, 'valid_targets': TARGETS_PER_UPDATE,
           'committed_candidate_targets': TARGETS_PER_UPDATE,
           'learning_rate': scheduled_lr(0, rung.schedule()), 'finite_checks_passed': True,
           'loss': 10.9, 'gradient_norm_before_clip': 2.1, 'update_seconds': 1.0}
    assert study.verify_update_rows([row], rung, 1)['last_loss'] == 10.9
    with pytest.raises(ValueError, match='number of ledger updates'):
        study.verify_update_rows([], rung, 1)
    with pytest.raises(ValueError, match='ledger at update 1'):
        study.verify_update_rows([dict(row, committed_candidate_targets=TARGETS_PER_UPDATE - 1)], rung, 1)
    with pytest.raises(ValueError, match='ledger at update 1'):
        study.verify_update_rows([row], replace(rung, warmup_updates=100), 1)


def test_anchor_rejects_altered_checkpoint_before_deserialization(tmp_path, monkeypatch):
    root = tmp_path / 'results/part08/training'
    checkpoint = root / study.ANCHOR_RECEIPT['file']
    checkpoint.parent.mkdir(parents=True)
    identity = b'{"test":true}\n'
    (root / 'identity.json').write_bytes(identity)
    monkeypatch.setattr(study, 'ANCHOR_IDENTITY_SHA256', hashlib.sha256(identity).hexdigest())
    checkpoint.with_suffix('.json').write_text(json.dumps(study.ANCHOR_RECEIPT))
    checkpoint.write_bytes(b'invalid')
    monkeypatch.setattr(study, 'load_checkpoint', lambda path: pytest.fail('loaded an unverified checkpoint'))
    with pytest.raises(ValueError, match='checkpoint differs'):
        study.verify_anchor(tmp_path)
