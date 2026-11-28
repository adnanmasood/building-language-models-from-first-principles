# Model and evaluation API

These are executable APIs. No benchmark score or generated sample is implied by their existence. Run artifacts distinguish synthetic integration, published-checkpoint fidelity, and trained-model evaluation.

## Models

```python
from drm.models.gpt import GPT, GPTConfig

model = GPT(GPTConfig(vocab_size=257, context_length=128,
                      d_model=64, n_layers=2, n_heads=4))
logits = model(tokens)  # int64 [B,T] -> [B,T,V]
model.eval()
cache = model.new_cache()
prefill_logits = model(tokens, cache)
next_logits = model(next_token, cache)  # positions begin at cached length
```

`model(tokens, attn_mask=mask)` accepts a boolean visibility mask, including packed document boundaries. Cache use is inference only. Cached generation rejects exceeding the fixed context window; ordinary `BaseLM.generate` crops context from the left. Changing either policy changes the experiment.

`drm.models.modern.staircase_configs(base)` supplies cumulative RMSNorm, RoPE, SwiGLU, GQA, and QK-normalization variants. WSD is a separate training-schedule experiment. `drm.models.gpt3_configs.get_config(name)` and `parameter_counts(config)` provide the dense T2048 ladder and exact total/nonembedding parameter counts, including tied-weight accounting.

`drm.models.load_gpt2.load_gpt2(local_checkpoint)` maps the published architecture and weights into this implementation. `drm.models.load_bert.load_bert(local_checkpoint)` returns a separate bidirectional masked-LM implementation with segment embeddings, post-normalization, and the MLM head. The reference tokenizer must be used for published-weight comparisons. A causal-mask toggle does not produce BERT compatibility.

## Published-weight fidelity

```sh
.venv/bin/python tools/check_published_parity.py
```

The local checkpoint paths and pinned revisions come from `data/cache/reference-checkpoints.json`; this command does not download weights. Results include checkpoint file SHA256 values, input cases, numerical errors, dtype, and source/environment provenance in `results/fidelity/published-model-parity.json`.

Published GPT-2 demonstrates why a universal absolute fp32 cache/full threshold of `1e-5` is invalid: changing matrix shapes produces reduction-rounding differences in both implementations. The audit compares matching cached fp32 paths against the reference at `1e-4`, and tests cache/full algebraic equivalence in float64 at `1e-10`. Full-sequence fp32 reference-logit tolerance is `1e-4`. The prior failed diagnostic remains recorded. Small random-model cache tests also retain their stricter fp32 checks.

## Inference and native packages

```python
from drm.infer.decode_bench import benchmark_decode
from drm.infer.quantize import quantize_int8, nvfp4_capability
from drm.infer.release import save_release, load_release

timing = benchmark_decode(model, prompt_ids, new_tokens=32, use_cache=True)
int8_model, storage_report = quantize_int8(model)
save_release(model, tokenizer, "releases/example", model_name="example")
restored, restored_tokenizer, manifest = load_release("releases/example")
```

The decode benchmark synchronizes the device, reports prefill including first-token selection separately from subsequent decoding, and preserves measured outputs. It requires the complete sequence to fit in context. CPU and MPS results make no CUDA performance claim.

INT8 stores per-row quantized linear weights and dequantizes for floating-point execution. It preserves shared embedding/head weights. It is educational weight compression, not an accelerated INT8 kernel. `nvfp4_capability()` reports device/backend evidence; native NVFP4 execution remains unavailable until a backend is actually integrated and verified.

Native packages contain configuration, tokenizer, weights, and a checksum manifest. Existing package directories are not overwritten. Loading verifies checksums and uses a fixed model class with `weights_only=True`. Modern architectures are not labeled as Hugging Face GPT-2 exports. `decode_generated` displays incomplete UTF-8 with replacement characters; `decode_completion` additionally ends at the first EOT token for completion metrics.

## Command-line release, sampling, and evaluation

```sh
drm export --checkpoint results/runs/RUN/models/MODEL/checkpoint.pt \
  --tokenizer results/runs/RUN/models/MODEL/tokenizer.json \
  --output releases/MODEL --name MODEL --trust-local-checkpoint
drm sample --release releases/MODEL --prompt "Once upon a time" \
  --temperature 0.8 --top-p 0.95 --seed 42 --max-new-tokens 128 \
  --replace-invalid-utf8 --output results/sample.json
drm evaluate --release releases/MODEL --metric bpb \
  --input data/tinystories/heldout/documents.jsonl --output results/bpb.json
drm evaluate --release releases/MODEL --metric harness \
  --tasks lambada_openai hellaswag arc_easy piqa winogrande \
  --harness-version 0.4.13 --num-fewshot 0 --limit 10 \
  --output results/harness-subset.json
```

Replace `RUN` and `MODEL` with existing artifact paths. Training checkpoints include optimizer and RNG Python objects and use pickle. `export` requires `--trust-local-checkpoint` before loading: use only checkpoints generated by your trusted local workflow, never untrusted downloaded pickle files. Export accepts declared GPT, ModernGPT, and AttentionOnlyLM configurations, reconstructs the architecture from `model_config`, and strictly checks state keys and shapes. It does not import a model class from an arbitrary checkpoint string.

When a checkpoint or its sibling `provenance.json` records a tokenizer SHA256, export requires an exact match. Older trusted local checkpoints without that fingerprint produce `verified_tokenizer_identity: false`; supplying the matching tokenizer remains the operator's responsibility. Vocabulary size equality alone does not verify token identity. The native package records source checkpoint/tokenizer hashes and preserves weight dtype.

Sampling prefixes EOT, uses the declared sampler and seed, stops at its first generated EOT, and records token IDs and actual generated-token count. Invalid UTF-8 fails unless `--replace-invalid-utf8` is set; JSON then records whether replacement actually occurred. `--kv-cache` selects fixed-window cached generation; the default crops full context from the left. `--prompt-file` accepts a UTF-8 text file instead of `--prompt`.

BPB reads local JSONL documents independently and records actual bytes/targets, whole-input and scored-document fingerprints, context, and stride. `--limit N` explicitly labels a subset. Harness `--limit` accepts an integer or a fraction between zero and one; a limited run is never labeled a full core benchmark. Omit the limit to evaluate full selected tasks. Results from both modes are actually computed; the CLI does not fill missing scores. `--device` and `--threads` control execution for sampling/evaluation. Paths are relative to the command's working directory.

## Harness protocol

```python
from drm.eval.harness import evaluate

results = evaluate(model, tokenizer,
    tasks=["lambada_openai", "hellaswag", "arc_easy", "piqa", "winogrande"],
    num_fewshot=0, seed=42, expected_harness_version="0.4.13",
    output_path="results/example-harness.json")
```

Install the benchmark extra from `uv.lock`. This call lazily imports lm-eval and can download selected task datasets. The direct `LM` adapter evaluates the actual DRM model; it does not reinterpret its architecture. Likelihood uses continuation log-probability sums, moves boundary whitespace into the continuation, and rejects unstable tokenizer boundaries. Rolling likelihood scores content tokens once with an EOT prefix and no EOT target, so it is distinct from the series BPB evaluator. Generation is greedy and stops at EOT or task stop strings.

Results retain task configs/versions, actual samples, installed harness version, task-source fingerprint, tokenizer fingerprint, evaluated-sample fingerprint, seeds, context policy, and sample limit. `limit` marks a subset check. `is_full_core_benchmark` is true only for all five core tasks with no limit. Compare reference models only after rerunning the same protocol.

```sh
.venv/bin/python tools/check_harness_adapter.py
```

This command evaluates two local synthetic examples through the real installed framework and writes `results/fidelity/harness-integration.json`. Its hand-coded model has known answers. It verifies integration and serialization; its accuracy is not a language-model quality result.

## Diagnostic and scaling helpers

| Module | Entry point | Interpretation |
| --- | --- | --- |
| `eval.distinct_n` | `distinct_n(samples, n=2, unit="word")` | Unique/total within-sample n-grams; no cross-sample boundaries. |
| `eval.closing_rate` | `evaluate_closing_rate(samples, max_span=200)` | Delimiter closure within a Unicode-character span; not grammatical correctness. |
| `eval.spelling` | `evaluate_spelling(model, tokenizer, cases)` | Greedy character-count answers; raw continuations and exact parser outcomes retained. |
| `eval.memorization` | `evaluate_memorization(model, tokenizer, documents, ...)` | Document-prefix verbatim continuation probe; not proof of the cause of a match. |
| `eval.contamination` | `audit_contamination(training_documents, evaluation_documents, n=13)` | Exact duplicates plus normalized word n-gram overlap; absence does not establish semantic disjointness. |
| `eval.fewshot` | `evaluate_fewshot(model, tokenizer, examples, demonstrations, ...)` | Disjoint demonstrations; greedy first nonempty-line exact match. |
| `eval.icl_score` | `icl_score(model, documents, positions=(50,500), ...)` | Actual position-specific next-token losses within documents. |
| `eval.scaling` | `fit_scaling`, `leave_one_out`, `bootstrap_scaling` | Actual parameter counts; inadequate data rejected; residual-bootstrap intervals are conditional on the fitted model. |

`write_prediction(path, payload, flagship_start_record=...)` refuses replacing a forecast or forecasting after a recorded start. `record_flagship_start` requires the exact forecast bytes to be committed in Git by default and records the commit and SHA256. These are ordering and provenance checks; they do not turn smoke data into a production forecast.
