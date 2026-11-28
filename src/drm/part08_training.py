"""One exact effective update and crash-safe canonical, uncompiled checkpoints."""
from __future__ import annotations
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
from drm.data.shard import file_sha256
from drm.part08 import attention_layout, lr_for, HORIZON
from drm.train.checkpoint import capture_rng_state, restore_rng_state, save_checkpoint, load_checkpoint
from drm.train.schedule import scheduled_lr
from drm.train.target_budget import atomic_json


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sync(device: str) -> None:
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def compile_numerical(model: torch.nn.Module, *, mlp: bool, backend: str) -> None:
    # Compiling bound methods leaves state_dict names canonical. Variable-length
    # document layouts remain outside the stable MLP numerical graphs.
    for block in model.blocks:
        if backend == 'flex':
            block.attn.forward = torch.compile(block.attn.forward, dynamic=False)
        if mlp:
            block.mlp.forward = torch.compile(block.mlp.forward, dynamic=False)


class Engine:
    def __init__(self, model, optimizer, stream, *, microbatch: int, effective_batch: int = 64,
                 precision: str = 'bf16', backend: str = 'varlen', device: str = 'cuda',
                 aggregate_scalars: bool = True, schedule: dict | None = None):
        if effective_batch % microbatch:
            raise ValueError('microbatch must exactly divide the effective batch')
        self.model, self.optimizer, self.stream = model, optimizer, stream
        self.microbatch, self.effective_batch = microbatch, effective_batch
        self.precision, self.backend, self.device = precision, backend, device
        self.aggregate_scalars = aggregate_scalars
        self.schedule = dict(schedule) if schedule is not None else None
        self.loss_function = lambda logits, labels: F.cross_entropy(
            logits.flatten(0, 1).float() if precision != 'fp64' else logits.flatten(0, 1), labels.flatten())

    def learning_rate(self, index: int) -> float:
        return lr_for(index) if self.schedule is None else scheduled_lr(index, self.schedule)

    def scheduler_state(self, step: int) -> dict:
        horizon = HORIZON if self.schedule is None else self.schedule['total_steps']
        return {'horizon': horizon, 'next_update_lr': self.learning_rate(step), 'completed_updates': step}

    def update(self, index: int) -> dict:
        sync(self.device)
        began = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        learning_rate = self.learning_rate(index)
        for group in self.optimizer.param_groups:
            group['lr'] = learning_rate
        accumulation = self.effective_batch // self.microbatch
        total = torch.zeros((), dtype=torch.float64 if self.precision == 'fp64' else torch.float32,
                            device=self.device)
        cpu_data_seconds, events = 0., []
        for _ in range(accumulation):
            data_start = time.perf_counter()
            x, y = self.stream.next_batch(self.microbatch, self.model.context_length)
            layout = attention_layout(x, self.stream.eot_id, self.device, self.backend)
            x, y = x.to(self.device), y.to(self.device)
            cpu_data_seconds += time.perf_counter() - data_start
            if str(self.device).startswith('cuda'):
                pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                pair[0].record()
            with torch.autocast(device_type=str(self.device).split(':')[0], dtype=torch.bfloat16,
                                enabled=self.precision == 'bf16'):
                logits = self.model(x, attn_mask=layout)
                loss = self.loss_function(logits, y) / accumulation
            if not self.aggregate_scalars and not math.isfinite(loss.detach().item()):
                raise FloatingPointError('nonfinite microbatch loss; optimizer not updated')
            total += loss.detach()
            loss.backward()
            if str(self.device).startswith('cuda'):
                pair[1].record()
                events.append(pair)
            del logits, loss
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=True)
        # One transfer per effective update; both checks precede optimizer.step.
        loss_value, norm_value = torch.stack((total, norm.to(total.dtype))).detach().cpu().tolist()
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            raise FloatingPointError('nonfinite effective loss or gradient norm; optimizer not updated')
        opt_start = time.perf_counter()
        self.optimizer.step()
        sync(self.device)
        elapsed = time.perf_counter() - began
        targets = self.effective_batch * self.model.context_length
        return {'step': index + 1, 'valid_targets': targets, 'committed_candidate_targets': self.stream.cursor,
                'loss': loss_value, 'gradient_norm_before_clip': norm_value, 'finite_checks_passed': True,
                'learning_rate': learning_rate, 'update_seconds': elapsed,
                'valid_targets_per_second': targets / elapsed, 'cpu_data_preparation_seconds': cpu_data_seconds,
                'forward_backward_cuda_seconds': sum(a.elapsed_time(b) for a, b in events) / 1000,
                'optimizer_and_final_sync_seconds': time.perf_counter() - opt_start,
                'microbatch': self.microbatch, 'accumulation': accumulation, 'effective_batch': self.effective_batch}


def save_progress(engine: Engine, folder: Path, *, step: int, identity: dict, milestone: bool) -> dict:
    folder = Path(folder)
    began = time.perf_counter()
    sync(engine.device)
    ledger = folder / 'updates.jsonl'
    with ledger.open('rb') as f:
        os.fsync(f.fileno())
    payload = {'schema_version': 1, 'model': engine.model.state_dict(),
        'model_config': engine.model.config.to_dict(), 'optimizer': engine.optimizer.state_dict(),
        'rng': capture_rng_state(), 'data_state': engine.stream.state_dict(), 'step': step,
        'config': identity, 'scheduler': engine.scheduler_state(step),
        'targets': engine.stream.cursor, 'ledger_bytes': ledger.stat().st_size,
        'ledger_sha256': file_sha256(ledger)}
    name = f'checkpoints/{"milestone" if milestone else "rolling"}-step{step:05d}.pt'
    path = folder / name
    if path.exists():
        raise FileExistsError('immutable checkpoint already exists')
    save_checkpoint(path, payload)
    receipt = {'step': step, 'targets': engine.stream.cursor, 'file': name,
               'bytes': path.stat().st_size, 'sha256': file_sha256(path), 'milestone': milestone,
               'ledger_sha256': payload['ledger_sha256'], 'ledger_bytes': payload['ledger_bytes']}
    atomic_json(path.with_suffix('.json'), receipt)
    atomic_json(folder / 'latest.json', receipt)
    for directory in [path.parent, folder]:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        os.fsync(fd)
        os.close(fd)
    receipt['checkpoint_seconds'] = time.perf_counter() - began
    with (folder / 'checkpoint-events.jsonl').open('a') as f:
        f.write(json.dumps(receipt, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())
    # Preserve milestones and the last two rolling checkpoints. Receipts remain.
    rolling = sorted((folder / 'checkpoints').glob('rolling-step*.pt'))
    for old in rolling[:-2]:
        old.unlink()
    return receipt


def restore_progress(engine: Engine, folder: Path, *, identity: dict) -> int:
    folder = Path(folder)
    latest = json.loads((folder / 'latest.json').read_text())
    path = folder / latest['file']
    if path.stat().st_size != latest['bytes'] or file_sha256(path) != latest['sha256']:
        raise ValueError('checkpoint checksum mismatch')
    state = load_checkpoint(path)
    if state['config'] != identity or state['model_config'] != engine.model.config.to_dict():
        raise ValueError('checkpoint source/data/config identity mismatch')
    if state['scheduler'] != engine.scheduler_state(state['step']):
        raise ValueError('schedule mismatch')
    if state['targets'] != state['step'] * engine.effective_batch * engine.model.context_length:
        raise ValueError('checkpoint target count mismatch')
    ledger = folder / 'updates.jsonl'
    content = ledger.read_bytes()
    prefix, tail = content[:state['ledger_bytes']], content[state['ledger_bytes']:]
    if len(prefix) != state['ledger_bytes'] or hashlib.sha256(prefix).hexdigest() != state['ledger_sha256']:
        raise ValueError('committed ledger prefix differs')
    if tail:
        (folder / f'updates.uncommitted-{uuid.uuid4().hex}.jsonl').write_bytes(tail)
        with ledger.open('r+b') as f:
            f.truncate(len(prefix))
            f.flush()
            os.fsync(f.fileno())
    # A crash between checkpoint publication and latest-pointer publication may
    # leave a later uncommitted file. Preserve it before deterministic replay.
    for candidate in (folder / 'checkpoints').glob('*-step*.pt'):
        if int(candidate.stem.rsplit('step', 1)[1]) > state['step']:
            marker = '.uncommitted-' + uuid.uuid4().hex
            candidate.rename(candidate.with_name(candidate.name + marker))
            meta = candidate.with_suffix('.json')
            if meta.exists():
                meta.rename(meta.with_name(meta.name + marker))
    engine.model.load_state_dict(state['model'])
    engine.optimizer.load_state_dict(state['optimizer'])
    engine.stream.load_state_dict(state['data_state'])
    restore_rng_state(state['rng'])
    return state['step']


def tensor_comparison(left, right, *, atol: float, rtol: float) -> dict:
    result = {'passed': True, 'max_abs': 0., 'tensors': 0, 'atol': atol, 'rtol': rtol}
    def visit(a, b):
        if isinstance(a, torch.Tensor):
            result['tensors'] += 1
            if a.shape != b.shape or a.dtype != b.dtype:
                result['passed'] = False
                return
            if a.numel():
                delta = (a.detach().cpu().double() - b.detach().cpu().double()).abs()
                result['max_abs'] = max(result['max_abs'], delta.max().item())
            result['passed'] &= torch.allclose(a.cpu(), b.cpu(), atol=atol, rtol=rtol, equal_nan=False)
        elif isinstance(a, np.ndarray):
            result['passed'] &= np.array_equal(a, b)
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                result['passed'] = False
            else:
                for key in a:
                    visit(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            if len(a) != len(b):
                result['passed'] = False
            else:
                for aa, bb in zip(a, b):
                    visit(aa, bb)
        else:
            result['passed'] &= a == b
    visit(left, right)
    return result
