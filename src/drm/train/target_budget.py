"""Exactly-budgeted document training with auditable, replayable checkpoints."""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
from torch.nn import functional as F
from .checkpoint import capture_rng_state, restore_rng_state, save_checkpoint, load_checkpoint
from .precision import autocast_context
from .schedule import schedule_spec, scheduled_lr
from ..data.token_documents import AccountedDocumentSampler, exact_target_batches
from ..data.pack import document_attention_mask


@dataclass(frozen=True)
class TargetBudgetConfig:
    seed: int = 42
    device: str = 'cuda'
    precision: str = 'bf16'
    targets: int = 600_000_000
    targets_per_update: int = 32768
    microbatch_size: int = 16
    learning_rate: float = 3e-4
    warmup_steps: int = 500
    min_lr_ratio: float = .1
    checkpoint_every: int = 100
    milestone_targets: int = 100_000_000


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def optimizer_for(model, learning_rate):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (decay if parameter.ndim >= 2 and not name.endswith('bias') else no_decay).append(parameter)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': .01},
                              {'params': no_decay, 'weight_decay': 0.}],
                             lr=learning_rate, betas=(.9, .999), eps=1e-8,
                             foreach=False, fused=False)


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def restore_ledger(path, offset, expected_hash):
    """Verify the committed prefix, preserve any uncommitted tail, then rewind."""
    digest = hashlib.sha256()
    if not path.exists():
        if offset:
            raise ValueError('checkpoint ledger is missing')
        path.touch()
    with path.open('rb') as stream:
        remaining = offset
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError('checkpoint ledger prefix is incomplete')
            digest.update(chunk)
            remaining -= len(chunk)
        if digest.hexdigest() != expected_hash:
            raise ValueError('checkpoint ledger prefix hash differs')
        tail = stream.read()
    if tail:
        archive = path.with_name(path.name + '.uncommitted-' + uuid.uuid4().hex)
        archive.write_bytes(tail)
        with path.open('r+b') as stream:
            stream.truncate(offset)
    return digest


def train_target_budget(model, store, config, run_dir, *, experiment, stop_after=None, resume=None):
    """The caller seeds model initialization; this function seeds training RNGs.

    A checkpoint commits model/optimizer/RNG/sampler and a verified ledger prefix.
    Replayed updates can have different timings, but identical samples and weights
    under the same deterministic device/runtime and source.
    """
    if min(config.targets, config.targets_per_update, config.microbatch_size,
           config.checkpoint_every, config.milestone_targets) <= 0:
        raise ValueError('budget, batch and checkpoint intervals must be positive')
    if stop_after is not None and stop_after < 0:
        raise ValueError('stop_after must be nonnegative')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = run_dir / 'updates.jsonl'
    checkpoints = run_dir / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    device = torch.device(config.device)
    autocast_context(device, config.precision)
    total_steps = math.ceil(config.targets / config.targets_per_update)
    schedule = schedule_spec(schedule='cosine', learning_rate=config.learning_rate,
                             total_steps=total_steps, warmup_steps=config.warmup_steps,
                             min_lr_ratio=config.min_lr_ratio)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model.to(device).train()
    optimizer = optimizer_for(model, config.learning_rate)
    sampler = AccountedDocumentSampler(store, config.seed)
    step = targets = content_bytes = executed = 0
    train_seconds = 0.
    ledger_offset = 0
    ledger_digest = hashlib.sha256()
    last_checkpoint = None
    if resume is not None:
        state = load_checkpoint(resume, map_location=device)
        if state['config'] != asdict(config) or state['model_config'] != model.config.to_dict():
            raise ValueError('resume configuration differs')
        if state['experiment'] != experiment:
            raise ValueError('resume experiment/source lineage differs')
        if state['scheduler'] != dict(schedule, next_step=state['step']):
            raise ValueError('resume schedule differs')
        sampler.load_state_dict(state['data_state'])
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, targets = state['step'], state['targets_seen']
        content_bytes, executed = state['content_target_bytes'], state['executed_positions']
        train_seconds = state['train_seconds']
        ledger_offset = state['ledger_offset']
        ledger_digest = restore_ledger(ledger_path, ledger_offset, state['ledger_sha256'])
        restore_rng_state(state['rng'])
        last_checkpoint = Path(resume)
    elif any(checkpoints.iterdir()) or (ledger_path.exists() and ledger_path.stat().st_size):
        raise FileExistsError('existing run must be resumed explicitly')
    final_step = min(total_steps, stop_after) if stop_after is not None else total_steps
    if final_step < step:
        raise ValueError('stop_after precedes checkpoint')
    atomic_json(run_dir / 'configuration.json', {'training': asdict(config),
                'model': model.config.to_dict(), 'schedule': schedule, 'experiment': experiment,
                'optimizer': {'type': 'AdamW', 'betas': [.9, .999], 'eps': 1e-8,
                              'weight_decay_matrices': .01, 'foreach': False, 'fused': False,
                              'gradient_clip_norm': 1.},
                'parameters': sum(p.numel() for p in model.parameters())})
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with ledger_path.open('ab') as ledger:
            while step < final_step:
                sync(device)
                started = time.perf_counter()
                count = min(config.targets_per_update, config.targets - targets)
                batches, accounting = exact_target_batches(sampler, count, config.microbatch_size,
                                                            model.context_length)
                rate = scheduled_lr(step, schedule)
                for group in optimizer.param_groups:
                    group['lr'] = rate
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.
                for x, y in batches:
                    x, y = x.to(device), y.to(device)
                    with autocast_context(device, config.precision):
                        logits = model(x, attn_mask=document_attention_mask(x, store.eot_id))
                        summed = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                                 ignore_index=-100, reduction='sum')
                        loss = summed / count
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite training loss')
                    loss.backward()
                    loss_sum += summed.detach().item()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                sync(device)
                elapsed = time.perf_counter() - started
                before = targets
                targets += count
                content_bytes += accounting['content_target_bytes']
                executed += accounting['executed_positions']
                train_seconds += elapsed
                step += 1
                row = dict(accounting, step=step, total_targets=targets, total_content_bytes=content_bytes,
                           total_executed_positions=executed, learning_rate=rate,
                           loss_nats_per_target=loss_sum / count, grad_norm_before_clip=float(norm),
                           update_seconds=elapsed, valid_targets_per_second=count / elapsed)
                raw = (json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode()
                ledger.write(raw)
                ledger.flush()
                ledger_digest.update(raw)
                ledger_offset += len(raw)
                crossed = targets // config.milestone_targets > before // config.milestone_targets
                if step % config.checkpoint_every == 0 or crossed or step == final_step:
                    os.fsync(ledger.fileno())
                    label = f'milestone-{targets // config.milestone_targets * config.milestone_targets}' if crossed else 'rolling'
                    last_checkpoint = checkpoints / f'{label}-step{step:06d}.pt'
                    save_checkpoint(last_checkpoint, {
                        'schema_version': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'model_config': model.config.to_dict(), 'config': asdict(config), 'experiment': experiment,
                        'scheduler': dict(schedule, next_step=step), 'rng': capture_rng_state(),
                        'data_state': sampler.state_dict(), 'step': step, 'targets_seen': targets,
                        'content_target_bytes': content_bytes, 'executed_positions': executed,
                        'train_seconds': train_seconds, 'ledger_offset': ledger_offset,
                        'ledger_sha256': ledger_digest.hexdigest()})
                    # Only this run's explicitly disposable rolling checkpoints.
                    for old in sorted(checkpoints.glob('rolling-step*.pt'))[:-2]:
                        old.unlink()
                    atomic_json(run_dir / 'latest.json', {'checkpoint': last_checkpoint.name, 'step': step,
                                'targets': targets, 'ledger_sha256': ledger_digest.hexdigest()})
                if step <= 4 or step % 100 == 0 or crossed or step == final_step:
                    print(f'UPDATE seed={config.seed} step={step}/{total_steps} targets={targets} '
                          f'loss={loss_sum/count:.6f} valid_tok_s={count/elapsed:.1f}', flush=True)
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
    result = {'status': 'complete' if targets == config.targets else 'interrupted_at_requested_step',
              'step': step, 'targets_seen': targets, 'content_target_bytes': content_bytes,
              'executed_positions': executed, 'training_update_seconds': train_seconds,
              'checkpoint': str(last_checkpoint), 'ledger_sha256': ledger_digest.hexdigest(),
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    atomic_json(run_dir / 'status.json', result)
    return result
