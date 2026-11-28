import time
import torch
# 1. Verify Part 8 short-case, pilot, ETA, and overlap arithmetic
targets_per_update = 64 * 2048
short_update_sec = 4.2900633485
short_rate = targets_per_update / short_update_sec
assert abs(short_rate - 30552.4626) < 1e-3
pilot_updates = 205
pilot_targets = pilot_updates * targets_per_update
pilot_sec = 903.591184955003
pilot_rate = pilot_targets / pilot_sec
assert pilot_targets == 26869760
assert abs(pilot_rate - 29736.63360974251) < 1e-6
milestone_targets = 500039680
eta_sec = milestone_targets / pilot_rate
hours = int(eta_sec // 3600)
minutes = int((eta_sec % 3600) // 60)
seconds = eta_sec % 60
assert (hours, minutes) == (4, 40) and abs(seconds - 15.61156) < 1e-3
overlap_sum = 638.7112053381861 + 876.5560728759766
assert overlap_sum > pilot_sec
print(f"short rate: {short_rate:.2f} targets/s")
print(f"pilot rate: {pilot_rate:.2f} targets/s, ETA: {hours}h {minutes}m {seconds:.1f}s")
print(f"diagnostic sum ({overlap_sum:.2f}s) exceeds wall time ({pilot_sec:.2f}s)")
# 2. Live synchronization check (demonstrates asynchrony when CUDA is available)
device = "cuda" if torch.cuda.is_available() else "cpu"
a = torch.randn(1024, 1024, device=device)
b = torch.randn(1024, 1024, device=device)
_ = a @ b
if device == "cuda":
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    unsynced_sec = time.perf_counter() - t0
    torch.cuda.synchronize()
    synced_sec = time.perf_counter() - t0
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    c = a @ b
    end_ev.record()
    torch.cuda.synchronize()
    event_sec = start_ev.elapsed_time(end_ev) / 1000.0
    print(f"CUDA unsynced={unsynced_sec*1e3:.3f}ms synced={synced_sec*1e3:.3f}ms event={event_sec*1e3:.3f}ms")
else:
    t0 = time.perf_counter()
    c = a @ b
    cpu_sec = time.perf_counter() - t0
    print(f"CPU synchronous matmul: {cpu_sec*1e3:.3f}ms (no asynchronous GPU queue)")
