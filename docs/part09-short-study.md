# Part 9 short study replay

Use an isolated Part 9 workspace with the verified Part 8 runtime and a read-only mount of the sealed Part 8 workspace. Obtain the shared GPU lease for CUDA runs. Keep the data stream, checkpoint, dependency versions, and evaluation files pinned. The 125M anchor is update 763, which scored 100,007,936 targets on a 19,109-update cosine schedule.

From the Part 9 root, use `$PART08_ROOT` for the read-only mount and `$PROJECT_ROOT` for the Part 9 checkout. Set `PYTHONPATH` to `$PROJECT_ROOT/src` and the pinned dependency directory. Use the pinned tokenizer cache, two CPU threads, disabled TF32, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

```bash
set -e
python tools/capture_terminal.py --part 9 --label short-study-tests -- python -m pytest tests/test_part09_training.py tests/test_09_short_study_evaluation.py tests/test_08_training.py tests/test_09_scaling_and_icl.py -q -p no:cacheprovider
for stage in preflight pilot train; do
  python tools/capture_terminal.py --part 9 --label "short-study-$stage" -- python tools/train_part09.py "$stage" --anchor-root "$PART08_ROOT" --train-manifest "$PART08_ROOT/data/train-full-horizon/manifest.json" --heldout "$PART08_ROOT/data/heldout/fineweb/documents.jsonl"
done
```

Preflight verifies the complete stream, checkpoint, and retained ledger prefix. The pilot tests five shapes and checks that a resumed update agrees with an uninterrupted update. Training creates five resumable runs. Every update scores 131,072 targets. The stop, warmup, and horizon are derived from exact total parameter counts. The executable `plan` command prints all six budgets without a GPU.

```bash
python tools/capture_terminal.py --part 9 --label short-study-score -- python tools/evaluate_part09.py score --part08-root "$PART08_ROOT"
python tools/capture_terminal.py --part 9 --label short-study-forecast -- python tools/evaluate_part09.py forecast
```

Score the same two frozen corpora at a 1,024-token evaluation context for each rung. The evaluator also reports paired position losses from eligible contiguous FineWeb documents and paired 0/1/5-shot scores on the same 128 queries. The sealed forecast concerns a hypothetical 355,871,744-parameter model at 284,295,168 scored targets. Training that model and testing its longer-horizon forecast are separate experiments.

```bash
python tools/capture_terminal.py --part 9 --label induction-cpu -- python tools/probe_part09.py --output results/part09/induction.json
```

The local CPU probe trains a separate two-layer attention-only toy model. Keep its repeats, fresh controls, attention scores, head interventions, and calibration/test splits separate from the language-model ladder and HellaSwag panel.
