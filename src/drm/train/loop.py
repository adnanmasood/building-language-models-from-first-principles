"""One reusable trainer for small documents and memory-mapped corpus shards.

Seed model construction before calling this function when starting from random
weights. TrainConfig.seed governs training RNGs and sampling, not an already
constructed model's initial weights. Steps means the complete schedule horizon;
``stop_after`` interrupts that horizon without changing the schedule.
"""
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from .checkpoint import capture_rng_state, restore_rng_state, save_checkpoint, load_checkpoint
from .precision import autocast_context, precision_report
from .schedule import schedule_spec, scheduled_lr
from .throughput import StepTimer, memory_stats
from ..data.pack import document_attention_mask
from ..data.shard import ShardDataset


@dataclass
class TrainConfig:
    seed: int = 42
    device: str = "cpu"
    steps: int = 100
    batch_size: int = 8
    context_length: int = 64
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    precision: str = "fp32"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    schedule: str = "cosine"
    wsd_decay_steps: int | None = None
    wsd_decay_fraction: float | None = None
    gradient_accumulation: int = 1
    checkpoint_every: int = 100
    eot_id: int = 0
    log_every: int = 1
    deterministic: bool = True

    def validate(self):
        if min(self.steps, self.batch_size, self.context_length, self.gradient_accumulation, self.log_every) < 1:
            raise ValueError("positive training sizes and log interval required")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip <= 0 or self.checkpoint_every < 0:
            raise ValueError("invalid optimizer/checkpoint settings")
        self.schedule_spec()
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("only validated fp32 and bf16 training is supported")

    def schedule_spec(self):
        return schedule_spec(schedule=self.schedule, learning_rate=self.learning_rate,
                             total_steps=self.steps, warmup_steps=self.warmup_steps,
                             min_lr_ratio=self.min_lr_ratio, wsd_decay_steps=self.wsd_decay_steps,
                             wsd_decay_fraction=self.wsd_decay_fraction)


class DocumentSampler:
    def __init__(self, documents, *, seed: int, eot_id: int):
        self.documents = []
        self.eot_id = eot_id
        digest = hashlib.sha256()
        for doc in documents:
            ids = np.asarray(doc, dtype=np.int64)
            if ids.ndim != 1 or (ids < 0).any() or (ids == eot_id).any():
                raise ValueError("documents must contain ordinary nonnegative token IDs, without EOT")
            sequence = np.concatenate(([eot_id], ids, [eot_id]))
            self.documents.append(sequence)
            digest.update(len(ids).to_bytes(8, "little"))
            digest.update(ids.astype("<i8").tobytes())
        if not self.documents:
            raise ValueError("no training documents")
        self.fingerprint = digest.hexdigest()
        self.rng = np.random.default_rng(seed)
        self.samples = 0

    def next_batch(self, batch_size: int, context_length: int):
        x = np.full((batch_size, context_length), self.eot_id, dtype=np.int64)
        y = np.full((batch_size, context_length), -100, dtype=np.int64)
        for row in range(batch_size):
            doc = self.documents[int(self.rng.integers(len(self.documents)))]
            # Uniform document sampling is intentional and recorded. Windows are
            # sampled among all valid starts, so short stories remain represented.
            start = int(self.rng.integers(max(1, len(doc) - context_length)))
            window = doc[start:start + context_length + 1]
            length = len(window) - 1
            x[row, :length], y[row, :length] = window[:-1], window[1:]
            self.samples += 1
        return torch.from_numpy(x), torch.from_numpy(y)

    def state_dict(self):
        return {"documents_sha256": self.fingerprint, "rng": self.rng.bit_generator.state,
                "samples": self.samples, "sampling": "uniform document, uniform full-window start; pad short documents"}

    def load_state_dict(self, state):
        if state["documents_sha256"] != self.fingerprint:
            raise ValueError("checkpoint belongs to different training documents")
        self.rng.bit_generator.state = state["rng"]
        self.samples = state["samples"]


def _optimizer(model, config):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 and not name.endswith("bias") else no_decay).append(parameter)
    if not decay and not no_decay:
        raise ValueError("model has no trainable parameters")
    return torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=config.learning_rate)


def _write_history(path, history):
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for row in history:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _train(model, data, config, run_dir, resume, stop_after, on_train_start=None, checkpoint_metadata=None):
    config.validate()
    schedule = config.schedule_spec()
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    # Validate mixed precision before allocating model/optimizer state.
    autocast_context(device, config.precision)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    if resume is None and metrics_path.exists() and metrics_path.stat().st_size:
        raise FileExistsError("run already has metrics; resume or choose a new run directory")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    model.to(device).train()
    optimizer = _optimizer(model, config)
    step, tokens_seen, history = 0, 0, []
    if resume is not None:
        state = load_checkpoint(resume, map_location=device)
        old_config, new_config = state["config"], asdict(config)
        # Schema-1 checkpoints written before explicit schedule selection had
        # exactly these implicit cosine defaults. No other missing field migrates.
        legacy_defaults = {"schedule": "cosine", "wsd_decay_steps": None, "wsd_decay_fraction": None}
        for name in new_config:
            previous = old_config.get(name, legacy_defaults.get(name))
            if name not in old_config and name not in legacy_defaults:
                raise ValueError(f"resume checkpoint is missing training field {name}")
            if name not in {"checkpoint_every", "log_every"} and previous != new_config[name]:
                raise ValueError(f"resume changes {name}; exact continuation requires the original config")
        saved_schedule = state["scheduler"]
        if saved_schedule.get("type") != schedule["type"] or saved_schedule.get("next_step") != state["step"]:
            raise ValueError("resume scheduler identity or next-step cursor is inconsistent")
        if any(saved_schedule[key] != value for key, value in schedule.items() if key in saved_schedule):
            raise ValueError("resume scheduler metadata differs from its declared training configuration")
        if checkpoint_metadata is not None and state.get("experiment") != checkpoint_metadata:
            raise ValueError("resume checkpoint experiment lineage differs from this campaign")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        data.load_state_dict(state["data_state"])
        step, tokens_seen = state["step"], state["tokens_seen"]
        history = state.get("history", [])
        restore_rng_state(state["rng"])
    _write_history(metrics_path, history)
    (run_dir / "train_config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True) + "\n")
    (run_dir / "precision.json").write_text(json.dumps(precision_report(str(device)), indent=2) + "\n")
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    final_step = config.steps if stop_after is None else min(stop_after, config.steps)
    if final_step < step:
        raise ValueError("stop_after precedes the restored checkpoint")
    supports_mask = "attn_mask" in inspect.signature(model.forward).parameters
    checkpoint_path = run_dir / "checkpoint.pt"

    def checkpoint(target):
        model_config = getattr(model, "config", None)
        if hasattr(model_config, "to_dict"): model_config = model_config.to_dict()
        return save_checkpoint(target, {"schema_version": 1, "model": model.state_dict(),
                "model_class": f"{type(model).__module__}.{type(model).__name__}", "model_config": model_config,
                "optimizer": optimizer.state_dict(), "scheduler": dict(schedule, next_step=step),
                "rng": capture_rng_state(), "data_state": data.state_dict(), "step": step,
                "tokens_seen": tokens_seen, "config": asdict(config), "history": history,
                "experiment": dict(checkpoint_metadata) if checkpoint_metadata is not None else None})

    torch.use_deterministic_algorithms(config.deterministic)
    try:
        with metrics_path.open("a") as metrics:
            while step < final_step:
                timer = StepTimer(device)
                timer.start()
                lr = scheduled_lr(step, schedule)
                for group in optimizer.param_groups: group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                batches = [data.next_batch(config.batch_size, config.context_length)
                           for _ in range(config.gradient_accumulation)]
                valid_tokens = sum(int((y != -100).sum()) for _, y in batches)
                loss_sum = 0.0
                for x, y in batches:
                    x, y = x.to(device), y.to(device)
                    with autocast_context(device, config.precision):
                        kwargs = {"attn_mask": document_attention_mask(x, config.eot_id)} if supports_mask else {}
                        logits = model(x, **kwargs)
                        summed = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                                 reduction="sum", ignore_index=-100)
                        loss = summed / valid_tokens
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"nonfinite loss at step {step + 1}")
                    loss.backward()
                    loss_sum += float(summed.detach())
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
                # First forward/backward, device allocation, data validation and
                # finite-gradient checks have passed. Seal an optional forecast
                # immediately before the first parameter update.
                if step == 0 and on_train_start is not None:
                    on_train_start()
                    on_train_start = None
                optimizer.step()
                step += 1
                tokens_seen += valid_tokens
                elapsed = timer.finish()
                row = {"step": step, "loss": loss_sum / valid_tokens, "lr": lr,
                       "tokens": valid_tokens, "tokens_seen": tokens_seen, "time_s": elapsed,
                       "tokens_per_second": valid_tokens / elapsed, "grad_norm_before_clip": float(grad_norm),
                       "clipped": bool(grad_norm > config.grad_clip), **memory_stats(device)}
                history.append(row)
                metrics.write(json.dumps(row, sort_keys=True) + "\n")
                metrics.flush()
                if step % config.log_every == 0:
                    print(f"step={step}/{config.steps} loss={row['loss']:.6f} tokens/s={row['tokens_per_second']:.1f}", flush=True)
                if config.checkpoint_every and step % config.checkpoint_every == 0:
                    checkpoint(checkpoint_path)
            checkpoint(checkpoint_path)
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
    return {"history": history, "checkpoint": str(checkpoint_path), "step": step,
            "tokens_seen": tokens_seen, "completed": step == config.steps, "data_state": data.state_dict(),
            "scheduler": dict(schedule, next_step=step)}


def train_model(model, documents: list[list[int]], config: TrainConfig, run_dir,
                resume=None, stop_after=None, *, on_train_start=None, checkpoint_metadata=None) -> dict:
    data = DocumentSampler(documents, seed=config.seed, eot_id=config.eot_id)
    return _train(model, data, config, run_dir, resume, stop_after, on_train_start, checkpoint_metadata)


def train_shards(model, manifest, config: TrainConfig, run_dir, resume=None, stop_after=None,
                 *, on_train_start=None, checkpoint_metadata=None) -> dict:
    data = ShardDataset(manifest)
    if data.manifest["split"] != "train":
        raise ValueError("refusing to train from a validation/test manifest")
    if data.eot_id != config.eot_id:
        raise ValueError("training and shard EOT IDs differ")
    return _train(model, data, config, run_dir, resume, stop_after, on_train_start, checkpoint_metadata)
