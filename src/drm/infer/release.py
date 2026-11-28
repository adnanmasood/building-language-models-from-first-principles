"""Native DRM model packages with checksummed configuration, weights, and tokenizer.

These packages do not misrepresent custom architectures as Hugging Face GPT-2.
The state dictionary is loaded with weights_only=True and a fixed model class.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from drm.models.gpt import GPT, GPTConfig
from drm.tokenizers.chars import CharTokenizer
from drm.tokenizers.bpe import BPETokenizer
from drm.tokenizers.tiktoken_gpt2 import TiktokenGPT2
from drm.provenance import write_json
from .quantize import Int8Linear


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def save_release(model: GPT, tokenizer, directory, *, model_name: str,
                 metadata: dict | None = None) -> dict:
    if not isinstance(model, GPT) or any(isinstance(x, Int8Linear) for x in model.modules()):
        raise ValueError("native release currently supports unquantized GPT-config models")
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("tokenizer vocabulary does not match model")
    if not 0 <= tokenizer.eot_id < tokenizer.vocab_size:
        raise ValueError("tokenizer EOT is outside vocabulary")
    dtype_set = {str(p.dtype) for p in model.parameters() if p.is_floating_point()}
    if len(dtype_set) != 1:
        raise ValueError("release requires one declared parameter dtype; convert mixed storage explicitly first")
    dtype = dtype_set.pop()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", asdict(model.config))
    tokenizer.save(directory / "tokenizer.json")
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, directory / "weights.pt")
    manifest = {"format": "drm-release-v1", "model_name": model_name,
                "architecture": "drm.models.gpt.GPT", "parameter_dtype": dtype,
                "params_total": model.num_params(), "params_nonembed": model.num_params(False),
                "eot_id": tokenizer.eot_id, "metadata": metadata or {},
                "files": {name: _sha256(directory / name) for name in ("config.json", "tokenizer.json", "weights.pt")}}
    # Written last: its existence identifies a fully assembled package.
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_release(directory, *, device="cpu") -> tuple[GPT, object, dict]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != "drm-release-v1" or manifest.get("architecture") != "drm.models.gpt.GPT":
        raise ValueError("unsupported native release format or architecture")
    required = {"config.json", "tokenizer.json", "weights.pt"}
    if set(manifest.get("files", {})) != required:
        raise ValueError("release manifest must contain exactly the required files")
    for name in required:
        if _sha256(directory / name) != manifest["files"][name]:
            raise ValueError(f"release checksum mismatch: {name}")
    config = GPTConfig(**json.loads((directory / "config.json").read_text()))
    dtype_map = {"torch.float32": torch.float32, "torch.float64": torch.float64,
                 "torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16}
    if manifest.get("parameter_dtype") not in dtype_map:
        raise ValueError("unsupported parameter dtype")
    tokenizer_type = json.loads((directory / "tokenizer.json").read_text()).get("type")
    if tokenizer_type == "character":
        tokenizer = CharTokenizer.load(directory / "tokenizer.json")
    elif tokenizer_type == "byte-bpe":
        tokenizer = BPETokenizer.load(directory / "tokenizer.json")
    elif tokenizer_type == "tiktoken-gpt2":
        tokenizer = TiktokenGPT2.load(directory / "tokenizer.json")
    else:
        raise ValueError("unsupported tokenizer type")
    if tokenizer.vocab_size != config.vocab_size or tokenizer.eot_id != manifest["eot_id"]:
        raise ValueError("release tokenizer/config disagree")
    model = GPT(config).to(dtype=dtype_map[manifest["parameter_dtype"]])
    model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    if model.num_params() != manifest["params_total"] or model.num_params(False) != manifest["params_nonembed"]:
        raise ValueError("release parameter counts disagree")
    return model, tokenizer, manifest
