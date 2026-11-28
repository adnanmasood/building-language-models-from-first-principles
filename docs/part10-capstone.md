# Part 10 capstone reproduction

Part 10 uses the retained Part 8 125,226,240-parameter checkpoint at 500,039,680 training targets as the primary release example. The six architecture arms are a separate short study with freshly initialized 30M-class decoders.

## Recorded training commands

Use a dedicated project checkout and the verified Part 8 FineWeb-Edu files. Mount the Part 8 source data read-only. Run the Spark commands under the shared GPU lease in the compatible pinned container. `$PART08_ROOT` is the container's mounted Part 8 root.

The measured training source predates the final weights loader. Reconstruct and hash-check the exact training tree from the release checkout before replaying the Spark recipe.

```sh
export TRAIN_SOURCE="$PWD/results/part10-training-source"
python replay/part10/prepare_training_tree.py "$TRAIN_SOURCE"
cd "$TRAIN_SOURCE"
export PYTHONPATH=src
export OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python tools/train_part10.py plan
for stage in preflight pilot train; do
  python tools/capture_terminal.py --part 10 --label "matched-$stage" -- \
    python tools/train_part10.py "$stage" \
    --train-manifest "$PART08_ROOT/data/train-full-horizon/manifest.json" \
    --heldout "$PART08_ROOT/data/heldout/fineweb/documents.jsonl" \
    --output results/part10/capstone-v2 || break
done
```

All arms see the same corpus prefix with document-isolated attention, effective batch of 64 sequences, 2,048 target positions per sequence, seed 42, and 382 complete cosine updates. That is 50,069,504 targets per arm. Warmup is 40 updates. The trainer verifies the dataset manifest and shards, the run identity, the update ledger, and final tensor state. The v2 recipe selects deterministic efficient scaled-dot-product attention. Its pilot checks replay at the actual sequence shape before training. A failing pilot stops the run. For a backend or microbatch change, use a new output folder and repeat the complete pilot before training.

From the release checkout, run the tiny numerical example and the offline tests on CPU.

```sh
python examples/part10/worked_examples.py
OMP_NUM_THREADS=2 python -m pytest -q tests/test_part10_training.py tests/test_10_modern.py
```

## Evaluation and export

Use the release checkout and `lm-eval==0.4.13` for the five-task benchmark. The evaluator freezes dataset revisions, keeps identical queries across checkpoints, times a real pilot, and labels full versus subset scope. `$TRAIN_DIR` points to the completed output in the training tree.

```sh
python tools/evaluate_part10.py --part08-root "$PART08_ROOT" \
  --training-manifest "$TRAIN_DIR/training-manifest.json"
```

Export and reload the original weights by checksum using the model registry and the commands in the GitHub source README. Retain full training and timing logs privately. Use portable command excerpts and state the verified release inventory in the article.
