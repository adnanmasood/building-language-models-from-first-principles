"""Synchronised batch-one greedy decoding measurements, separating prefill."""
import statistics
import time
import torch
from .quantize import storage_bytes


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def benchmark_decode(model, prompt_ids: list[int], *, new_tokens: int = 32,
                     warmup: int = 1, repeats: int = 3, use_cache: bool = True,
                     bandwidth_gb_s: float | None = None) -> dict:
    if not prompt_ids or new_tokens < 2 or warmup < 0 or repeats < 1:
        raise ValueError("nonempty prompt, >=2 new tokens, >=1 repeats, and nonnegative warmup required")
    limit = getattr(model, "context_length", None)
    if limit is not None and len(prompt_ids) + new_tokens - 1 > limit:
        raise ValueError("benchmark must fit one context window so cached and uncached work remain comparable")
    if use_cache and not hasattr(model, "new_cache"):
        raise ValueError("model does not provide the KV-cache contract")
    if bandwidth_gb_s is not None and bandwidth_gb_s <= 0:
        raise ValueError("bandwidth must be positive")
    device = next(model.parameters(), next(model.buffers(), torch.empty(0))).device
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    measurements = []
    try:
        for iteration in range(warmup + repeats):
            cache = model.new_cache() if use_cache else None
            tokens = prompt.clone()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _synchronize(device)
            start = time.perf_counter()
            logits = model(tokens, cache) if use_cache else model(tokens)
            tokens = torch.cat((tokens, logits[:, -1].argmax(-1, keepdim=True)), 1)
            _synchronize(device)
            prefill_end = time.perf_counter()
            for _ in range(new_tokens - 1):
                logits = model(tokens[:, -1:], cache) if use_cache else model(tokens)
                tokens = torch.cat((tokens, logits[:, -1].argmax(-1, keepdim=True)), 1)
            _synchronize(device)
            end = time.perf_counter()
            if iteration >= warmup:
                cache_bytes = 0 if cache is None else sum(v.numel() * v.element_size() for layer in cache for v in layer.values())
                measurements.append({"prefill_seconds": prefill_end - start,
                    "decode_seconds": end - prefill_end, "total_seconds": end - start,
                    "decode_tokens_per_second": (new_tokens - 1) / (end - prefill_end),
                    "end_to_end_tokens_per_second": new_tokens / (end - start),
                    "kv_cache_bytes": cache_bytes,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                    "generated_ids": tokens[0, len(prompt_ids):].tolist()})
    finally:
        model.train(was_training)
    weight_bytes = storage_bytes(model)
    return {"protocol": "batch-one greedy; synchronized; prefill includes first-token selection; decode counts remaining steps; no context sliding",
            "device": str(device), "use_cache": use_cache, "prompt_tokens": len(prompt_ids),
            "new_tokens": new_tokens, "decode_forward_steps": new_tokens - 1, "warmup": warmup,
            "repeats": repeats, "model_storage_bytes": weight_bytes,
            "median_prefill_seconds": statistics.median(x["prefill_seconds"] for x in measurements),
            "median_decode_tokens_per_second": statistics.median(x["decode_tokens_per_second"] for x in measurements),
            "median_end_to_end_tokens_per_second": statistics.median(x["end_to_end_tokens_per_second"] for x in measurements),
            "illustrative_weight_streaming_bound_tokens_s": None if bandwidth_gb_s is None else bandwidth_gb_s * 1e9 / weight_bytes,
            "bound_assumptions": "one read of stored weights per generated token; excludes KV traffic, temporary dequantization, kernels, and launch overhead; not a universal performance ceiling",
            "runs": measurements}
