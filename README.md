# Building Language Models from First Principles

Runnable code for Parts 0–10 by Adnan Masood, PhD. Every model predicts the next token. Start with a count table, then build embeddings, sequence models, attention, Transformers, tokenizers, training pipelines, and evaluation and release tools.

## Start on CPU

Use Python 3.11 or later. Install with the recorded dependency lock. Cache the public GPT-2 vocabulary once to run the tests without a network connection.

```sh
uv sync --locked --extra dev --extra fidelity
export TIKTOKEN_CACHE_DIR="$PWD/data/cache/tiktoken"
uv run --no-sync python -c "import tiktoken; tiktoken.get_encoding('gpt2')"
uv run --no-sync pytest -q -m "not fidelity" -p no:cacheprovider
uv run --no-sync python tools/run_smoke.py
```

The smoke examples use tiny fixtures to exercise the code paths. Logs and output appear under `results/`. The configurations for each part are under `configs/partNN/`. Hardware-specific runs require the relevant CUDA-enabled PyTorch build and prepared data.

| Part | Implementation or experiment |
| --- | --- |
| 0 | Reproducibility, byte-based evaluation, and hardware probes |
| 1 | Unigram, bigram, and smoothed higher-order counts |
| 2 | Scalar and tensor differentiation, neural bigram |
| 3 | Embeddings and a fixed-window MLP |
| 4 | RNNs, LSTMs, memory and gradients |
| 5 | Causal self-attention |
| 6 | Causal Transformer and BERT comparison |
| 7 | Byte BPE, GPT-2 compatibility and KV caching |
| 8 | Checkpointed 125M-class pretraining |
| 9 | Scaling ladder, induction probe and in-context learning |
| 10 | Matched architecture comparison, evaluation and model packaging |

## Prepared data and replay

Install the `data` and `fidelity` extras to prepare corpus data and run checkpoint-parity tests. Install the `benchmark` extra for the external benchmark harness. The code resolves downloadable data from the pinned upstream revisions. The source tree contains preparation code and hash manifests.

```sh
uv sync --locked --extra dev --extra data --extra fidelity --extra benchmark
uv run --no-sync drm prepare-data tinystories --output data/tinystories --train-documents 2000
uv run --no-sync drm prepare-data names --output data/names
uv run --no-sync drm run --config configs/part03/lesson.yaml
uv run --no-sync python tools/train_part10.py plan
```

Part 7's full study starts with `tools/prepare_part07_data.py` and `tools/part07_experiments.py`. The training entry points `tools/part08_pipeline.py`, `tools/train_part09.py`, and `tools/train_part10.py` use explicit, separately prepared inputs. Run each with `--help` for its arguments. Match the recorded data fingerprints, model settings, and actual token counts before comparing quality metrics. Keep the schedule horizon fixed when resuming a partial run. See [Part 8 replay](REPLAY.md), [Part 9 short study](docs/part09-short-study.md), [Part 10 capstone](docs/part10-capstone.md), and [the evaluation API](docs/model-and-evaluation-api.md).

A portable build records its own source fingerprints in `SOURCE_MANIFEST.json`. Measured run manifests preserve the training-time fingerprints. Resume an existing run only in its matching runtime and source tree.

## Model assets

`configs/release/trained-models.json` lists the source-checkpoint inventory. `configs/release/asset-registry.json` records all 23 weights-only archives exported and reloaded on Spark. The checkout and weight archives are distributed separately. This series uses its own native `drm-release-v1` format. Each model archive contains a configuration, tokenizer or tokenizer reference, weights-only state dictionary, manifest, and model card. The shared Part 8/9 checkpoint appears once. The main model is the Part 8 checkpoint at 500,039,680 targets.

Unzip an archive into a dedicated model directory. Use the `fidelity` extra for GPT-2 tokenization. On an online setup, hydrate the upstream vocabulary once so subsequent runs can use it offline.

```sh
export TIKTOKEN_CACHE_DIR="$PWD/data/cache/tiktoken"
uv run --no-sync python -c "import tiktoken; tiktoken.get_encoding('gpt2')"
uv run --no-sync drm sample --release "$MODEL_DIR" --prompt "Once upon a time" --max-new-tokens 32
uv run --no-sync python tools/release_series_weights.py verify --assets "$ASSET_DIR" \
  --part10-summary configs/release/part10-training.json
```

`$MODEL_DIR` is the directory containing the extracted `manifest.json`. `$ASSET_DIR` contains the weight ZIPs and `registry.json`, supplied with the archives. The verifier checks archive hashes, tokenizer outputs, and fixed-input logits with the weights-only loader. Use trusted local training checkpoints if you need to export from raw training state.

The owner will choose the license for this project's original source and trained weights. Upstream projects retain their own terms. See [upstream notices](UPSTREAM.md).
