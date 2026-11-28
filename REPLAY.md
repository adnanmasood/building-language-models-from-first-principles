# Part 8 replay

Use the immutable NVIDIA PyTorch image and isolated mounts recorded in the
private control scripts and production dependency manifest. Python runs with
`PYTHONPATH=src:environment`, two CPU threads, TF32 disabled and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. All stages run through `tools/capture_terminal.py`.
The GPU launcher obtains the existing shared GPU lease and rejects competing jobs.

1. Acquire the exact public references with `python tools/part08_acquire.py`.
2. Run `python tools/prepare_part08_data.py --workers 6`, then
   `python tools/verify_part08_data.py`. Preparation resumes only verified commits.
3. Run the `tests/test_08_*.py` tests and inherited Part 7 tokenizer, budget and
   GPT-2/cache tests. The optional published tests use the pinned local reference
   and the isolated reference dependency directory.
4. Run `python tools/part08_backend_probe.py`, then
   `python tools/part08_benchmark.py`. Profiles are diagnostic only; the benchmark
   has a four-hour bound and records three post-warmup timing windows per case.
5. Freeze the complete tested source. Run `python tools/part08_provenance.py`,
   `python tools/part08_experiments.py resume-check`, and
   `python tools/part08_experiments.py pilot`. Both gates must pass unchanged.
6. Run `python tools/part08_experiments.py train`. It automatically restores its
   latest verified checkpoint and committed ledger prefix after interruption.
   The article run stops at 3,815 updates / 500,039,680 scored targets while
   retaining the 19,109-update cosine horizon. Never silently restart a failed
   run with changed source, data, objective or budget.
7. Run `python tools/evaluate_part08.py`, then
   `python tools/verify_part08_results.py`, then
   `python tools/export_part08.py --stage final --name final-v1`.

After timing selection and source sealing, `python tools/part08_pipeline.py`
executes steps 5–7 after the dependency manifest has been recorded. Run it under
a single outer watchdog of at most 48 hours. Every scientific stage has a separate
terminal capture. It launches article training before making the early CPU-only
export, never repeats a passed gate, and stops on a failed required stage.

An early export after the pilot uses `--stage early --name early-v1` and excludes
active training results. Export names are immutable. Both exports contain exact
source, compact measurements and separately classified public/private evidence.
Every transfer chunk is at most 8,000 decoded bytes and has its own SHA256; verify
all chunks, the archive and each MANIFEST payload. Corpus and checkpoint files
remain on Spark. This study does not finish the full 20N campaign.
