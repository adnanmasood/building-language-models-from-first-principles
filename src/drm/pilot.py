"""Short training pilot. Throughput and memory come from this actual workload."""
import time
import torch
from .models.gpt import GPT, GPTConfig
from .models.gpt3_configs import get_config
from .provenance import RunRecord
from .experiment import seed_all, save_episode_result


def run_pilot(config, root):
    tier, device = config.get('tier', 'smoke'), config.get('device', 'cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing to relabel CPU results as a GPU pilot')
    seed_all(config.get('seed', 42))
    torch.set_num_threads(config.get('cpu_threads', 2))
    record = RunRecord(root, 0, tier, config)
    model_name = config.get('model', 'smoke')
    if model_name == 'smoke':
        architecture = GPTConfig(vocab_size=128, context_length=64, d_model=32, n_layers=2, n_heads=2)
    else:
        architecture = get_config(model_name)
    model = GPT(architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batch = config.get('batch_size', 2)
    length = min(config.get('context_length', architecture.context_length), architecture.context_length)
    x = torch.randint(0, architecture.vocab_size, (batch, length), device=device)
    y = torch.randint(0, architecture.vocab_size, (batch, length), device=device)
    precision = config.get('precision', 'fp32')
    if precision not in ('fp32', 'bf16'):
        raise ValueError('pilot supports verified fp32/bf16 paths; FP8 needs a separately validated backend')
    if precision == 'bf16' and device.startswith('cuda') and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is unsupported by this CUDA device')
    device_type = torch.device(device).type
    def iteration():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
            loss = model.loss(x, y)
        loss.backward()
        optimizer.step()
        return float(loss.detach())
    def sync():
        if device_type == 'cuda':
            torch.cuda.synchronize()
    for _ in range(config.get('warmup_steps', 3)):
        iteration()
    sync()
    if device_type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for _ in range(config.get('steps', 10)):
        start = time.perf_counter()
        losses.append(iteration())
        sync()
        times.append(time.perf_counter() - start)
    total = sum(times)
    params = model.num_params()
    tokens_per_second = batch * length * len(times) / total
    metrics = {'workload': 'random-token forward/backward/AdamW feasibility pilot',
               'quality_benchmark': False, 'model': model_name, 'params_total': params,
               'params_nonembed': model.num_params(False), 'batch_size': batch, 'context_length': length,
               'device': device, 'precision': precision, 'step_seconds': times,
               'losses': losses, 'tokens_per_second': tokens_per_second,
               'estimated_training_tflops': 6 * params * tokens_per_second / 1e12,
               'flop_estimate_assumptions': '6*N_total per token approximation; excludes quadratic attention overhead',
               'mfu': None, 'mfu_reason': 'no verified device-and-precision peak denominator supplied',
               'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device_type == 'cuda' else None,
               'power_watts': None, 'power_reason': 'not measured by this pilot; do not infer energy'}
    return save_episode_result(record, metrics, 'Part 0 hardware feasibility pilot')
