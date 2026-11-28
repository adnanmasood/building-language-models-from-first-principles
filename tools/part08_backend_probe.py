"""Full-shape BF16 baseline and small dispatch/parity diagnostics, not training."""
import gc
import argparse
import json
from pathlib import Path
import time
import traceback
import torch
from torch.nn import functional as F
from drm.part08 import Part08GPT, canonical_config, attention_layout, optimizer_for, EOT
from drm.train.target_budget import atomic_json
from drm.data.shard import file_sha256

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=Path('results/part08/backend-probe-v2'))
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=False)
results = {'device': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
           'torch': torch.__version__, 'dtype': 'BF16 autocast / FP32 state', 'cases': [],
           'source_files': {str(p): file_sha256(p) for base in ['src','tools','tests']
                            for p in sorted(Path(base).rglob('*.py'))}}
for backend in ['sdpa', 'varlen', 'flex']:
    torch.manual_seed(42)
    row = {'backend': backend, 'batch': 4, 'context': 2048}
    try:
        model = Part08GPT(canonical_config(), backend=backend).cuda().train()
        if backend == 'flex':
            # FlexAttention needs compilation to dispatch its generated fused kernel.
            for block in model.blocks:
                block.attn.forward = torch.compile(block.attn.forward, dynamic=False)
        optimizer = optimizer_for(model)
        g = torch.Generator().manual_seed(123)
        x = torch.randint(0, EOT, (4, 2048), generator=g)
        x[:, [0, 777, 1533]] = EOT
        y = torch.randint(0, EOT, (4, 2048), generator=g).cuda()
        layout = attention_layout(x, EOT, 'cuda', backend)
        x = x.cuda()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        began = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x, attn_mask=layout)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        assert torch.isfinite(loss)
        optimizer.step()
        torch.cuda.synchronize()
        row.update(first_microstep_seconds=time.perf_counter()-began, loss=float(loss), grad_norm=float(norm),
                   allocated_peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved())
        optimizer.zero_grad(set_to_none=True)
        del logits, loss
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(x, attn_mask=layout)
                loss = F.cross_entropy(out.flatten(0, 1), y.flatten())
            loss.backward()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(root / f'{backend}-trace.json'))
        names = sorted({event.name for event in prof.events() if any(s in event.name.lower() for s in
                        ['attention', 'flash', 'fmha', 'cudnn', 'triton'])})
        row.update(status='passed', observed_attention_events=names)
        # Dense-masked BF16 comparison uses identical weights and three documents.
        model.eval()
        small = x[:1, :128].clone()
        small[:, [40, 91]] = EOT
        cpu_ids = small.cpu()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            reference = model(small, attn_mask=attention_layout(cpu_ids, EOT, 'cuda', 'sdpa')).float()
            actual = model(small, attn_mask=attention_layout(cpu_ids, EOT, 'cuda', backend)).float()
        diff = (reference - actual).abs()
        row.update(bf16_max_abs_logit_difference=float(diff.max()), bf16_rms_logit_difference=float(diff.square().mean().sqrt()),
                   parity_tolerance={'max_abs': .15, 'rms': .025})
        assert diff.max() < .15 and diff.square().mean().sqrt() < .025
        changed = small.clone()
        changed[0, 1:20] = (changed[0, 1:20] + 7) % EOT
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            isolated = model(changed, attn_mask=attention_layout(changed.cpu(), EOT, 'cuda', backend)).float()
        isolation_difference = float((actual[:, 40:] - isolated[:, 40:]).abs().max())
        changed[0, -1] = (changed[0, -1] + 9) % EOT
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            causal = model(changed, attn_mask=attention_layout(changed.cpu(), EOT, 'cuda', backend)).float()
        future_difference = float((isolated[:, :-1] - causal[:, :-1]).abs().max())
        row.update(document_isolation_max_abs=isolation_difference, future_leakage_max_abs=future_difference)
        assert isolation_difference == 0 and future_difference == 0
    except Exception as error:
        row.update(status='failed', error=repr(error), traceback=traceback.format_exc())
    results['cases'].append(row)
    atomic_json(root / 'probe.json', results)
    print(json.dumps(row), flush=True)
    for name in ['model', 'optimizer', 'logits', 'out', 'loss', 'reference', 'actual', 'diff', 'isolated', 'causal']:
        globals().pop(name, None)
    gc.collect()
    torch.cuda.empty_cache()
