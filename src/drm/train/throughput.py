"""Wall-clock and memory telemetry, with explicit FLOP-estimate assumptions."""
import platform
import resource
import time
import torch


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


class StepTimer:
    def __init__(self, device="cpu"):
        self.device = device
        self.started = None

    def start(self):
        synchronize(self.device)
        self.started = time.perf_counter()

    def finish(self):
        if self.started is None:
            raise RuntimeError("timer has not started")
        synchronize(self.device)
        return time.perf_counter() - self.started


def memory_stats(device="cpu") -> dict:
    device = torch.device(device)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes; Linux reports KiB.
    result = {"process_peak_rss_bytes": int(rss if platform.system() == "Darwin" else rss * 1024)}
    if device.type == "cuda":
        result.update(cuda_allocated_bytes=torch.cuda.memory_allocated(device),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    return result


def approximate_training_flops_per_token(nonembedding_parameters: int) -> int:
    """6N approximation, excluding attention-score work and other overheads."""
    if nonembedding_parameters < 0:
        raise ValueError("parameter count must be nonnegative")
    return 6 * nonembedding_parameters


def model_flops_utilization(tokens_per_second: float, flops_per_token: float,
                            device_peak_tflops: float) -> float:
    if device_peak_tflops <= 0 or tokens_per_second < 0 or flops_per_token < 0:
        raise ValueError("positive hardware denominator and nonnegative measurements required")
    return tokens_per_second * flops_per_token / (device_peak_tflops * 1e12)
