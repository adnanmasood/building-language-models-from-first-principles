"""Pure schedules: the step index alone is sufficient to resume them."""
import math


def cosine_lr(step: int, *, learning_rate: float, total_steps: int,
              warmup_steps: int = 0, min_lr_ratio: float = 0.1) -> float:
    if total_steps < 1 or not 0 <= warmup_steps < total_steps or not 0 <= min_lr_ratio <= 1:
        raise ValueError("invalid schedule horizon, warmup, or minimum ratio")
    if step < 0 or learning_rate <= 0:
        raise ValueError("nonnegative step and positive learning rate required")
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return learning_rate * (min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def warmup_stable_decay_lr(step: int, *, learning_rate: float, total_steps: int,
                          warmup_steps: int = 0, decay_steps: int = 1,
                          min_lr_ratio: float = 0.1) -> float:
    """Separate experimental WSD schedule; never silently bundled with QK-Norm."""
    if not 0 <= warmup_steps < total_steps or not 1 <= decay_steps <= total_steps - warmup_steps:
        raise ValueError("invalid WSD phase lengths")
    if learning_rate <= 0 or step < 0 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("invalid learning rate, step, or minimum ratio")
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    decay_start = total_steps - decay_steps
    if step < decay_start:
        return learning_rate
    progress = min(1.0, (step - decay_start + 1) / decay_steps)
    return learning_rate * (1 - (1 - min_lr_ratio) * progress)


def schedule_spec(*, schedule: str, learning_rate: float, total_steps: int,
                  warmup_steps: int = 0, min_lr_ratio: float = 0.1,
                  wsd_decay_steps: int | None = None,
                  wsd_decay_fraction: float | None = None) -> dict:
    """Resolve declared WSD phases once; fractions round up to whole updates.

    Update indices are zero based. Warmup uses (step+1)/warmup_steps. WSD
    holds the peak through its stable phase, then linearly decays over the
    declared final updates; its final update reaches the minimum ratio.
    """
    if not all(isinstance(value, int) and not isinstance(value, bool)
               for value in (total_steps, warmup_steps)):
        raise ValueError('schedule horizon and warmup must be integer update counts')
    if not math.isfinite(learning_rate) or not math.isfinite(min_lr_ratio):
        raise ValueError('schedule rates must be finite')
    cosine_lr(0, learning_rate=learning_rate, total_steps=total_steps,
              warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
    base = {'schedule': schedule, 'total_steps': total_steps, 'warmup_steps': warmup_steps,
            'learning_rate': learning_rate, 'min_lr_ratio': min_lr_ratio}
    if schedule == 'cosine':
        if wsd_decay_steps is not None or wsd_decay_fraction is not None:
            raise ValueError('WSD phase controls must be absent for a cosine schedule')
        return dict(base, type='warmup_cosine', stable_steps=0,
                    decay_steps=total_steps - warmup_steps, decay_shape='cosine')
    if schedule != 'wsd':
        raise ValueError('schedule must be cosine or wsd')
    if (wsd_decay_steps is None) == (wsd_decay_fraction is None):
        raise ValueError('WSD requires exactly one of wsd_decay_steps or wsd_decay_fraction')
    if wsd_decay_fraction is not None:
        if not math.isfinite(wsd_decay_fraction) or not 0 < wsd_decay_fraction < 1:
            raise ValueError('WSD decay fraction must be finite and strictly between zero and one')
        decay_steps = math.ceil(total_steps * wsd_decay_fraction)
    else:
        decay_steps = wsd_decay_steps
        if not isinstance(decay_steps, int) or isinstance(decay_steps, bool):
            raise ValueError('WSD decay steps must be an integer')
    warmup_stable_decay_lr(0, learning_rate=learning_rate, total_steps=total_steps,
                          warmup_steps=warmup_steps, decay_steps=decay_steps,
                          min_lr_ratio=min_lr_ratio)
    stable_steps = total_steps - warmup_steps - decay_steps
    if stable_steps < 1:
        raise ValueError('WSD requires at least one stable update after warmup and before decay')
    return dict(base, type='warmup_stable_decay', stable_steps=stable_steps,
                decay_steps=decay_steps, decay_shape='linear',
                declared_decay_steps=wsd_decay_steps, declared_decay_fraction=wsd_decay_fraction,
                fractional_rounding='ceil(total_steps * fraction)')


def scheduled_lr(step: int, spec: dict) -> float:
    options = {key: spec[key] for key in ('learning_rate', 'total_steps', 'warmup_steps', 'min_lr_ratio')}
    if spec['schedule'] == 'cosine':
        return cosine_lr(step, **options)
    if spec['schedule'] == 'wsd':
        return warmup_stable_decay_lr(step, decay_steps=spec['decay_steps'], **options)
    raise ValueError('unknown resolved schedule')
