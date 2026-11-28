"""Explicit precision capability checks; unsupported modes cannot pass silently."""
from contextlib import nullcontext
import torch


def precision_report(device: str = "cpu") -> dict:
    dev = torch.device(device)
    cuda = dev.type == "cuda" and torch.cuda.is_available()
    bf16 = dev.type == "cpu" or (cuda and torch.cuda.is_bf16_supported())
    return {"device": str(dev), "fp32": True, "bf16": bool(bf16),
            "fp8": False,
            "fp8_reason": "No validated FP8 training backend is integrated; hardware support alone is insufficient.",
            "nvfp4": False,
            "nvfp4_reason": "NVFP4 requires a separately validated inference backend."}


def autocast_context(device: str | torch.device, precision: str):
    dev = torch.device(device)
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16":
        raise ValueError(f"unsupported training precision {precision!r}; supported modes are fp32 and bf16")
    if not precision_report(str(dev))["bf16"]:
        raise RuntimeError(f"BF16 training is unavailable on {dev}")
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
