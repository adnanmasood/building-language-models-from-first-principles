"""Budget and checkpoint contract for the Part 9 short-budget ladder."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path

from .data.shard import file_sha256
from .models.gpt3_configs import LADDER_SPECS, get_config, parameter_counts
from .part08 import EOT, HORIZON, TARGETS_PER_UPDATE, canonical_config, lr_for
from .train.checkpoint import load_checkpoint
from .train.schedule import schedule_spec, scheduled_lr


STUDY_ID = 'part09-proportional-short-study-v1'
ANCHOR_NAME = 'drm-gpt-125m'
ANCHOR_PARAMETERS = 125_226_240
ANCHOR_UPDATES = 763
ANCHOR_WARMUP = 100
SEED = 42
EFFECTIVE_BATCH = 64
FINEWEB_HELDOUT_SHA256 = '9b1678f1a4d209ddba92dbd7cc9ea317b48fe2e4fbf6a41f4798b21ef2355ff1'
TRAIN_MANIFEST_SHA256 = '9527781ece330bea792cae73affb4fbbcd7afccde73fc8fff7d03c6f0ba63218'
ANCHOR_IDENTITY_SHA256 = 'a94bddac139cb861c9a39b0cc0b46a770100b02cd35c4e9af1b7a659af09b194'
ANCHOR_RECEIPT = {
    'step': ANCHOR_UPDATES,
    'targets': ANCHOR_UPDATES * TARGETS_PER_UPDATE,
    'file': 'checkpoints/milestone-step00763.pt',
    'bytes': 1_502_976_667,
    'sha256': 'bc68e452d00b5f8b4952a04174fbe5f0cf36ecb979e3a95b6ab58046f07b0165',
    'milestone': True,
    'ledger_sha256': '800c7e771c3d94640bbdef40be0d52c0ca2e40257115d9d4ec53167777f3a47e',
    'ledger_bytes': 429_630,
}
BACKEND = {
    'backend': 'flex', 'microbatch': 16, 'fused': True,
    'compiled_mlp': True, 'aggregate_scalars': True,
}


def ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class Rung:
    name: str
    params_total: int
    params_nonembed: int
    stop_updates: int
    warmup_updates: int
    horizon_updates: int

    @property
    def target_count(self) -> int:
        return self.stop_updates * TARGETS_PER_UPDATE

    def schedule(self) -> dict:
        return schedule_spec(schedule='cosine', learning_rate=.0006,
                             total_steps=self.horizon_updates,
                             warmup_steps=self.warmup_updates, min_lr_ratio=.1)

    def as_record(self) -> dict:
        return dict(asdict(self), target_count=self.target_count,
                    targets_per_parameter=self.target_count / self.params_total)


def model_config(name: str):
    if name not in LADDER_SPECS:
        raise ValueError('the short study accepts only the six ladder architectures')
    if name == ANCHOR_NAME:
        return canonical_config()
    config = get_config(name)
    return replace(config, d_ff=4 * config.d_model)


def ladder_plan() -> list[Rung]:
    ladder = []
    for name in LADDER_SPECS:
        counts = parameter_counts(model_config(name))
        total = counts['params_total']
        ladder.append(Rung(
            name, **counts,
            stop_updates=ceil_div(ANCHOR_UPDATES * total, ANCHOR_PARAMETERS),
            warmup_updates=ceil_div(ANCHOR_WARMUP * total, ANCHOR_PARAMETERS),
            horizon_updates=ceil_div(20 * total, TARGETS_PER_UPDATE),
        ))
    return ladder


def verify_update_rows(rows: list[dict], rung: Rung, steps: int) -> dict:
    """Validate target accounting and the schedule before accepting run timings."""
    if len(rows) != steps or not 0 <= steps <= rung.stop_updates:
        raise ValueError('unexpected number of ledger updates')
    schedule = rung.schedule()
    elapsed = 0.
    for step, row in enumerate(rows, 1):
        if (row['step'] != step or row['valid_targets'] != TARGETS_PER_UPDATE
                or row['committed_candidate_targets'] != step * TARGETS_PER_UPDATE
                or row['learning_rate'] != scheduled_lr(step - 1, schedule)
                or row['finite_checks_passed'] is not True
                or not all(math.isfinite(row[key]) for key in ('loss', 'gradient_norm_before_clip', 'update_seconds'))
                or row['update_seconds'] <= 0):
            raise ValueError(f'invalid {rung.name} ledger at update {step}')
        elapsed += row['update_seconds']
    return {'active_update_seconds': elapsed, 'first_loss': rows[0]['loss'] if rows else None,
            'last_loss': rows[-1]['loss'] if rows else None}


def verify_anchor(anchor_root: Path) -> tuple[Path, dict, dict, dict]:
    """Recheck the retained Part 8 milestone against independently archived pins."""
    training_root = anchor_root / 'results/part08/training'
    identity_path = training_root / 'identity.json'
    if file_sha256(identity_path) != ANCHOR_IDENTITY_SHA256:
        raise ValueError('Part 8 training identity does not match its verified export')
    identity = json.loads(identity_path.read_text())
    path = training_root / ANCHOR_RECEIPT['file']
    receipt = json.loads(path.with_suffix('.json').read_text())
    if any(receipt.get(key) != value for key, value in ANCHOR_RECEIPT.items()):
        raise ValueError('Part 8 milestone receipt differs from the verified inventory')
    if path.stat().st_size != receipt['bytes'] or file_sha256(path) != receipt['sha256']:
        raise ValueError('Part 8 milestone checkpoint differs from the verified inventory')
    with (training_root / 'updates.jsonl').open('rb') as stream:
        ledger = stream.read(receipt['ledger_bytes'])
    if len(ledger) != receipt['ledger_bytes'] or hashlib.sha256(ledger).hexdigest() != receipt['ledger_sha256']:
        raise ValueError('Part 8 milestone ledger prefix hash differs from the verified inventory')
    rung = ladder_plan()[-1]
    timing = verify_update_rows([json.loads(line) for line in ledger.splitlines()], rung, ANCHOR_UPDATES)

    # torch checkpoints contain trusted local Python state. Hash comparison
    # above is deliberately prior to deserialization.
    state = load_checkpoint(path)
    scheduler = {'horizon': HORIZON, 'next_update_lr': lr_for(ANCHOR_UPDATES),
                 'completed_updates': ANCHOR_UPDATES}
    stream_state = {'manifest_sha256': TRAIN_MANIFEST_SHA256,
                    'cursor': receipt['targets'], 'epochs': 0}
    if (state['config'] != identity or state['model_config'] != canonical_config().to_dict()
            or state['scheduler'] != scheduler or state['data_state'] != stream_state
            or state['targets'] != receipt['targets'] or state['step'] != ANCHOR_UPDATES
            or state['ledger_sha256'] != receipt['ledger_sha256']
            or state['ledger_bytes'] != receipt['ledger_bytes']):
        raise ValueError('Part 8 milestone state cannot serve as the Part 9 anchor')
    if identity['seed'] != SEED or identity['selected'] != BACKEND:
        raise ValueError('Part 8 anchor settings differ from the short-study contract')
    return path, receipt, identity, timing


def verify_input_pins(train_manifest: Path, heldout: Path) -> dict:
    if file_sha256(train_manifest) != TRAIN_MANIFEST_SHA256:
        raise ValueError('training manifest must match the audited Part 8 data')
    if file_sha256(heldout) != FINEWEB_HELDOUT_SHA256:
        raise ValueError('validation documents must match the frozen FineWeb bytes')
    manifest = json.loads(train_manifest.read_text())
    if (manifest['eot_id'] != EOT or manifest['vocab_size'] != 50257
            or manifest['tokens'] - 1 < ladder_plan()[-1].target_count):
        raise ValueError('training corpus cannot supply the fixed GPT-2 token prefix')
    return manifest
