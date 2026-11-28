"""Verbatim completion probes, preserving prompts, targets, and actual samples."""
import random
from drm.models.base import Sampler
from drm.infer import decode_completion
from .contamination import document_hash


def common_prefix_length(a: str, b: str) -> int:
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def evaluate_memorization(model, tokenizer, documents: list[str], *, count: int = 1000,
                         prefix_chars: int = 100, continuation_chars: int = 100,
                         max_new_tokens: int = 256, seed: int = 42) -> dict:
    if min(count, prefix_chars, continuation_chars, max_new_tokens) < 1:
        raise ValueError("all budgets must be positive")
    eligible = [(i, text) for i, text in enumerate(documents) if len(text) >= prefix_chars + continuation_chars]
    if not eligible:
        raise ValueError("no documents long enough for the requested prefix and continuation")
    selected = random.Random(seed).sample(eligible, min(count, len(eligible)))
    records = []
    for index, text in selected:
        prefix, target = text[:prefix_chars], text[prefix_chars:prefix_chars + continuation_chars]
        ids = [tokenizer.eot_id] + tokenizer.encode(prefix)
        context = getattr(model, "context_length", None)
        if context is not None and len(ids) > context:
            raise ValueError("memorization prefix exceeds model context; shorten the declared prefix")
        output_ids = model.generate(ids, max_new_tokens, Sampler(temperature=0))
        generated = decode_completion(tokenizer, output_ids[len(ids):])
        records.append({"document_index": index, "document_sha256": document_hash(text),
                        "prefix": prefix, "target": target, "generated": generated,
                        "common_prefix_chars": common_prefix_length(target, generated),
                        "verbatim": generated.startswith(target),
                        "generation_shorter_than_target": len(generated) < continuation_chars})
    return {"protocol": "document-prefix probe; Unicode character budgets; exact raw-string comparison; greedy decoding; stop at EOT; left-crop full context",
            "seed": seed, "requested_count": count, "eligible_documents": len(eligible),
            "probes": len(records), "prefix_chars": prefix_chars, "continuation_chars": continuation_chars,
            "max_new_tokens": max_new_tokens,
            "verbatim_rate": sum(x["verbatim"] for x in records) / len(records),
            "mean_common_prefix_chars": sum(x["common_prefix_chars"] for x in records) / len(records),
            "records": records}
