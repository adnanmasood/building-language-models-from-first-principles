"""Educational symmetric INT8 weight storage, not an accelerated INT8 kernel.

Weights dequantize for each forward call. Memory traffic, temporary allocation,
latency, and quality must be measured; smaller stored weights imply no speedup.
"""
import copy
import importlib.util
from collections import Counter
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def storage_bytes(module: nn.Module) -> int:
    """Count unique underlying tensor storages, respecting tied parameters."""
    seen, total = set(), 0
    for tensor in [*module.parameters(), *module.buffers()]:
        if tensor.device.type == "meta":
            raise ValueError("meta tensors have no measured storage")
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


class Int8Linear(nn.Module):
    def __init__(self, weight_int8: Tensor, scale: Tensor, bias: Tensor | None = None):
        super().__init__()
        if weight_int8.dtype != torch.int8 or scale.shape != (weight_int8.shape[0], 1):
            raise ValueError("require INT8 [out,in] weights and [out,1] scales")
        self.in_features, self.out_features = weight_int8.shape[1], weight_int8.shape[0]
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, source: nn.Linear):
        weight = source.weight.detach().float()
        maximum = weight.abs().amax(dim=1, keepdim=True)
        scale = torch.where(maximum > 0, maximum / 127.0, torch.ones_like(maximum))
        quantized = (weight / scale).round().clamp(-127, 127).to(torch.int8)
        return cls(quantized, scale, None if source.bias is None else source.bias.detach().clone())

    def forward(self, x: Tensor) -> Tensor:
        weight = (self.weight_int8.float() * self.scale).to(x.dtype)
        return F.linear(x, weight, None if self.bias is None else self.bias.to(x.dtype))


def quantize_int8(model: nn.Module, *, inplace: bool = False,
                  skip_names: tuple[str, ...] = ("lm_head",)) -> tuple[nn.Module, dict]:
    quantized = model if inplace else copy.deepcopy(model)
    before = storage_bytes(quantized)
    occurrences = Counter(id(p) for _, p in quantized.named_parameters(remove_duplicate=False))
    converted, skipped = [], []
    def visit(parent, prefix=""):
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if full_name in skip_names or occurrences[id(child.weight)] > 1:
                    skipped.append(full_name)
                    continue
                setattr(parent, name, Int8Linear.from_linear(child))
                converted.append(full_name)
            else:
                visit(child, full_name)
    visit(quantized)
    quantized.eval()
    for parameter in quantized.parameters():
        parameter.requires_grad_(False)
    return quantized, {"method": "per-output-row symmetric INT8 linear-weight storage",
                       "execution": "dequantize to input dtype per call; floating-point F.linear",
                       "accelerated_int8_kernel": False, "converted_layers": converted,
                       "skipped_shared_or_requested_layers": skipped,
                       "storage_bytes_before": before, "storage_bytes_after": storage_bytes(quantized)}


def nvfp4_capability() -> dict:
    cuda = torch.cuda.is_available()
    capability = list(torch.cuda.get_device_capability()) if cuda else None
    return {"available": False, "status": "unverified_backend" if cuda else "unsupported_device",
            "cuda_available": cuda, "device_capability": capability,
            "torch_packed_fp4_dtype_present": hasattr(torch, "float4_e2m1fn_x2"),
            "modelopt_installed": importlib.util.find_spec("modelopt") is not None,
            "reason": "No verified NVFP4 execution backend is configured; dtype or package presence alone does not prove support."}


def quantize_nvfp4(model: nn.Module):
    capability = nvfp4_capability()
    raise RuntimeError(capability["reason"] + " This package does not simulate NVFP4 and label it native execution.")
