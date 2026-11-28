# Independent WSD versus cosine experiment

This experiment changes the learning-rate schedule on one fixed architecture. It is separate from the Part 10 architecture staircase. Both arms load the same initial tensor values, use the same training seed, optimizer settings, document/shard sequence, precision, batch shape, context, and full update horizon. Actual token counts and final data cursors must agree. Initial and final weight fingerprints, tokenizer/corpus identities, checkpoints, losses, learning rates, and held-out BPB are recorded.

Run the small original-fixture demonstration explicitly:

```sh
.venv/bin/python tools/capture_terminal.py --part 10 --label wsd-cosine-smoke -- \
  .venv/bin/python -m drm.episodes.schedules --config configs/part10/wsd-smoke.yaml
```

Its 12 updates per arm use 2 warmup updates. WSD then has 7 stable updates and 3 linear-decay updates; cosine decays over the remaining 10 updates. The peak learning rate is 0.001 and the final minimum ratio is 0.1. This demonstrates the experiment and does not establish a production-quality advantage for either schedule.

The explicit Spark configuration selects the actual 125,226,240-parameter dense model and requests one billion tokens **per arm**, using previously prepared FineWeb shards. It uses 4 × 2048 × 16 = 131,072 tokens per update, so the whole-step horizon is 7,630 updates and 1,000,079,360 actual targets per arm. The shared warmup is 100 updates. WSD's declared final 20% resolves to 1,526 linear-decay updates, leaving 6,004 stable updates. No new data preparation or substantial training is triggered by importing this module or running the smoke configuration.

```sh
python -m drm.episodes.schedules --config configs/part10/wsd-spark.yaml
```

Run that command only in the prepared GPU environment after the pilot, corpus checks, and resource review. Production results remain pending until the full experiment actually completes. The runner makes no guaranteed WSD improvement claim, and a single seed does not supply multi-seed uncertainty.

## Schedule convention

`TrainConfig.schedule` defaults to `cosine`. `wsd` requires exactly one of `wsd_decay_steps` or `wsd_decay_fraction`; a fraction resolves with `ceil(total_steps × fraction)`. The experiment configuration keeps those controls under its separate `wsd` mapping. It derives the stable interval as `total_steps − warmup_steps − decay_steps` and requires at least one stable update. Warmup may be zero.

Update indices are zero based internally. Warmup uses `(step + 1) / warmup_steps` times the peak rate. WSD holds the peak in the stable interval, then decreases linearly across the declared final updates, reaching the minimum on the final update. Recorded histories number completed updates from one. The exact resolved phases and decay shape are saved in `train_config.json`, checkpoint scheduler metadata, and experiment metrics. The pure schedule function is determined by the step index and declared full horizon.

The existing pretraining, scaling, and architecture-staircase entry point requires cosine so its metadata cannot silently mislabel a WSD run. Use this independent runner for schedule comparisons.

## Interrupt and resume without changing the horizon

```sh
python -m drm.episodes.schedules --config configs/part10/wsd-smoke.yaml --stop-after 5
python -m drm.episodes.schedules --config configs/part10/wsd-smoke.yaml \
  --resume-run results/runs/RECORDED_INTERRUPTED_RUN
```

`--stop-after` interrupts both arms at the same point; it does not shorten the schedule. `--resume-run` creates a new evidence directory, retains the campaign identity, and restores both checkpoints, including optimizer, RNG, sampler/shard cursor, losses, and update index. Config, architecture, initialization, source, tokenizer, corpus, and experiment-lineage checks reject changed experiments. Resume paths refer only to trusted local training checkpoints, which contain Python pickle objects.

Older schema-1 checkpoints with an implicit cosine schedule may omit only the newly introduced schedule fields. Those missing values are interpreted as the original cosine defaults. All other config and lineage checks remain active; an old cosine checkpoint cannot become a WSD checkpoint.

Completed schedule results go to `results/part10/schedules/latest-TIER.json`; they do not replace the architecture-staircase result. Interrupted results retain an interrupted status and do not replace completed evidence. The figure shows actual training-loss and learning-rate curves plus final or explicitly partial BPB. The terminal capture preserves the executed command and its output.
