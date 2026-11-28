"""Run and save the bounded Part 9 synthetic induction experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import torch

from drm.part09_induction import ProbeConfig, run_probe


def publish(path: Path, report: dict) -> None:
    """Expose the complete report once, preserving any prior run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='Two updates for plumbing checks only')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.output.exists():
        parser.error('output exists; use a new path to preserve the earlier run')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    torch.set_num_threads(args.threads)
    config = (ProbeConfig(steps=2, width=16, batch_size=2, eval_every=1, calibration_per_length=2,
                          test_per_length=2, bootstrap_draws=20) if args.smoke else ProbeConfig())
    report = run_probe(config, device=args.device)
    root = Path(__file__).resolve().parents[1]
    sources = ('tools/probe_part09.py', 'src/drm/part09_induction.py', 'src/drm/models/attention_only.py',
               'src/drm/models/attention.py', 'src/drm/models/gpt.py', 'src/drm/models/transformer.py',
               'src/drm/models/positional.py')
    report.update(run_id=f'part09-induction-{uuid4().hex[:12]}',
                  tier='smoke' if args.smoke else 'local_cpu' if args.device == 'cpu' else 'spark',
                  cpu_threads=args.threads, publication_eligible=not args.smoke,
                  source_sha256={source: hashlib.sha256((root / source).read_bytes()).hexdigest() for source in sources})
    publish(args.output, report)
    print(f"Run {report['run_id']} completed on {report['device_type']} ({report['tier']}).")
    for key in ('repeated', 'fresh'):
        row = report['baseline'][key]
        print(f"{key}: {row['targets']} targets, {row['cross_entropy_nats']:.5f} nats, "
              f"top-1 {100 * row['top1_accuracy']:.2f}%")
    for key in ('candidate', 'control'):
        row = report['ablation'][key]
        d = row['deltas']['repeated']
        print(f"Ablate {key} (layer {row['layer']}, head {row['head']}): "
              f"repeated loss delta {d['cross_entropy_delta_nats']:+.5f} nats, "
              f"accuracy delta {100 * d['top1_accuracy_delta']:+.2f} pp")
    print(f"Wall time: {report['timing_seconds']['whole_probe']:.2f} seconds.")


if __name__ == '__main__':
    main()
