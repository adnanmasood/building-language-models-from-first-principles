"""Reproduce published-weight parity and a precision-controlled KV-cache audit.

Run from the repository root: python tools/check_published_parity.py
Reference artifacts must already be acquired; this script never downloads them.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, BertForMaskedLM, GPT2LMHeadModel
from drm.models.load_bert import from_hf_bert
from drm.models.load_gpt2 import from_hf_gpt2
from drm.provenance import RunRecord, write_json


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def cache_comparison(ours, reference):
    generator = torch.Generator().manual_seed(52)
    tokens = torch.randint(0, reference.config.vocab_size, (1, 32), generator=generator)
    records = []
    for dtype in (torch.float32, torch.float64):
        ours.to(dtype); reference.to(dtype)
        our_full, hf_full = ours(tokens), reference(tokens).logits
        cache = ours.new_cache()
        our_chunks = [ours(tokens[:, :8], cache)]
        output = reference(tokens[:, :8], use_cache=True)
        hf_chunks, hf_cache = [output.logits], output.past_key_values
        for index in range(8, 32):
            our_chunks.append(ours(tokens[:, index:index + 1], cache))
            output = reference(tokens[:, index:index + 1], past_key_values=hf_cache, use_cache=True)
            hf_chunks.append(output.logits)
            hf_cache = output.past_key_values
        our_cached, hf_cached = torch.cat(our_chunks, 1), torch.cat(hf_chunks, 1)
        record = {"dtype": str(dtype), "sequence_tokens": 32, "prefill_tokens": 8,
                  "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                  "ours_cached_vs_full_max_abs": float((our_cached - our_full).abs().max()),
                  "reference_cached_vs_full_max_abs": float((hf_cached - hf_full).abs().max()),
                  "ours_vs_reference_cached_max_abs": float((our_cached - hf_cached).abs().max()),
                  "ours_vs_reference_full_max_abs": float((our_full - hf_full).abs().max()),
                  "ours_cached_full_greedy_equal": bool(torch.equal(our_cached.argmax(-1), our_full.argmax(-1)))}
        record["passed"] = record["ours_vs_reference_cached_max_abs"] <= (1e-4 if dtype == torch.float32 else 1e-10)
        if dtype == torch.float64:
            record["passed"] = record["passed"] and record["ours_cached_vs_full_max_abs"] <= 1e-10
        records.append(record)
    return {"protocol": "same token sequence; matching cached paths in fp32; algebraic cache/full equivalence in float64",
            "fp32_cached_cross_implementation_tolerance": 1e-4,
            "float64_cached_full_tolerance": 1e-10,
            "interpretation": "fp32 matrix shape changes alter reduction rounding in both implementations; the universal fp32 absolute 1e-5 claim is not supported by this published checkpoint",
            "records": records, "passed": all(row["passed"] for row in records)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/cache/reference-checkpoints.json"))
    parser.add_argument("--output", type=Path, default=Path("results/fidelity/published-model-parity.json"))
    args = parser.parse_args()
    root = Path.cwd()
    refs = json.loads(args.manifest.read_text())
    torch.set_num_threads(1); torch.manual_seed(42)
    run = RunRecord(root, 7, "fidelity", {"parts": [6, 7], "protocol": "published-logit parity plus reference-controlled cache precision audit",
                                         "seed": 42, "cache_seed": 52, "logit_tolerance": 1e-4})
    records = []
    for ref in refs:
        checkpoint = Path(ref["path"])
        is_bert = "bert" in ref["repo"]
        constructor = BertForMaskedLM if is_bert else GPT2LMHeadModel
        reference = constructor.from_pretrained(checkpoint, local_files_only=True, attn_implementation="eager").eval()
        ours = (from_hf_bert if is_bert else from_hf_gpt2)(reference)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        texts = ["The purpose of an experiment is to " + ("[MASK]" if is_bert else "test") + " a claim.",
                 "Attention uses queries, keys, and values.", "def add(a, b):\n    return a + b\n"]
        cases = []
        with torch.inference_mode():
            for text in texts:
                batch = tokenizer(text, return_tensors="pt")
                expected = reference(**batch).logits
                options = {key: value for key, value in batch.items() if key != "input_ids"} if is_bert else {}
                actual = ours(batch["input_ids"], **options)
                cases.append({"input": text, "shape": list(actual.shape),
                              "max_abs_logit_error": float((actual - expected).abs().max())})
        error = max(case["max_abs_logit_error"] for case in cases)
        cache = None if is_bert else cache_comparison(ours, reference)
        records.append({"repo": ref["repo"], "revision": ref["revision"],
                        "weight_file_sha256": {path.name: file_hash(path) for path in checkpoint.iterdir()
                                               if path.suffix in {".bin", ".safetensors"}},
                        "reference_attention": "eager", "reference_logit_dtype": "float32",
                        "logit_tolerance": 1e-4, "max_abs_logit_error": error,
                        "scope": "masked-LM logits; NSP and pooler excluded" if is_bert else "causal next-token logits",
                        "cases": cases, "cache_precision_audit": cache,
                        "passed": error <= 1e-4 and (cache is None or cache["passed"])})
        del ours, reference, tokenizer
        gc.collect()
    metrics = run.finish({"models": records, "all_passed": all(x["passed"] for x in records),
                          "supersedes_protocol": "universal fp32 cached/full absolute1e-5 claim",
                          "earlier_diagnostic_run": "ep07_fidelity_20261117T021517Z_86d39c"})
    write_json(args.output, metrics)
    print(json.dumps({"run_id": run.run_id, "all_passed": metrics["all_passed"],
                      "models": [{"repo": x["repo"], "max_abs_logit_error": x["max_abs_logit_error"]} for x in records]}, indent=2))
    if not metrics["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
