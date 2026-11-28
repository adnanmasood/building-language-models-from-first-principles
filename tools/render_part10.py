"""Render the five Part 10 figures from the completed evaluation and release registry."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from drm.data.shard import file_sha256
from drm.eval.harness import CORE_TASKS
from drm.part10_evaluation import MAIN_NAME, MAIN_SHA256, REFERENCE_NAME, same_benchmark_inputs
from drm.viz.theme import COLORS, apply_drm_theme

TEAL, ORANGE = COLORS["teal"], COLORS["warning"]
TASK_NAMES = ("LAMBADA", "HellaSwag", "ARC-Easy", "PIQA", "WinoGrande")
STAGE_NAMES = ("Baseline", "+ RMSNorm", "+ RoPE", "+ SwiGLU", "+ GQA", "+ QK-Norm")
STAGE_IDS = ("base", "rmsnorm", "rope", "swiglu", "gqa", "qknorm")
CORPORA = ("fineweb", "tinystories")
CORPUS_NAMES = ("FineWeb-Edu", "TinyStories")
IDENTITY_KEYS = ("source_sha256", "documents", "source_bytes", "targets", "context", "stride",
                 "forward_precision", "loss_precision", "framing")


def read_json(path):
    return json.loads(path.read_bytes())


def load_inputs(args):
    evaluation = read_json(args.evaluation)
    if (evaluation.get("status") != "complete"
            or [row["name"] for row in evaluation["models"]] != [MAIN_NAME, REFERENCE_NAME]):
        raise ValueError("finished Part 10 main and staircase evaluation is required")
    main, reference = evaluation["models"]
    if main["checkpoint_sha256"] != MAIN_SHA256:
        raise ValueError("expected the original Part 8 checkpoint")
    same_benchmark_inputs(main["benchmark"], reference["benchmark"])
    if evaluation["benchmark_pilot"]["mode"] not in ("full", "subset"):
        raise ValueError("benchmark pilot must choose a supported scope")
    if (evaluation["benchmark_pilot"]["mode"] == "subset") != (evaluation["benchmark_roster"] is not None):
        raise ValueError("pilot scope and scored roster disagree")
    staircase = evaluation["staircase"]
    if ([row["stage"] for row in staircase] != list(STAGE_IDS)
            or any(row["target_count"] != 50_069_504 for row in staircase)):
        raise ValueError("six matched study checkpoints are required")
    historical = read_json(args.part09_summary)
    verification = read_json(args.part09_verification)
    if (historical["status"] != "measured_short_study_complete" or verification["status"] != "passed"
            or not verification["independent_raw_evidence_checks"]
            or historical["evaluation_sha256"] != verification["evaluation_sha256"]
            or historical["training_manifest_sha256"] != verification["training_manifest_sha256"]):
        raise ValueError("input must be the verified Part 9 history")
    previous_evaluation = args.part09_summary.parent / "evaluation/evaluation.json"
    if file_sha256(previous_evaluation) != verification["evaluation_sha256"]:
        raise ValueError("Part 9 scores differ from their verified file receipt")
    measured_history = read_json(previous_evaluation)["models"]
    old_models = historical["models"]
    for row, measured in zip(old_models, measured_history, strict=True):
        if any(row[key] != measured[key] for key in ("name", "params_total", "target_count", "checkpoint_sha256")):
            raise ValueError("Part 9 scoreboard rows differ from their verified checkpoints")
        for corpus in CORPORA:
            if any(row["heldout"][corpus][key] != measured["heldout"][corpus][key] for key in IDENTITY_KEYS):
                raise ValueError("Part 9 scoreboard rows differ from their verified documents")
            if not math.isclose(row["heldout"][corpus]["bpb"], measured["heldout"][corpus]["bpb"], abs_tol=1e-10):
                raise ValueError("Part 9 scoreboard rows differ from their verified scores")
    if len(old_models) != 6 or any(row["target_count"] <= 0 for row in old_models):
        raise ValueError("the six measured earlier size rungs are required")
    for corpus in CORPORA:
        expected = main["heldout"][corpus]
        for row in [main, reference, *old_models, *staircase]:
            actual = row["heldout"][corpus]
            if any(actual[key] != expected[key] for key in IDENTITY_KEYS):
                raise ValueError(f"evaluation protocols differ for {corpus}")
            if not math.isclose(actual["bpb"], actual["nll_nats"] / (math.log(2.) * actual["source_bytes"]),
                                abs_tol=1e-10):
                raise ValueError(f"BPB arithmetic disagrees for {corpus}")
    registry = read_json(args.release_registry)
    if registry["schema_version"] != 1 or len(registry["models"]) != 23:
        raise ValueError("release workflow requires the full 23-entry inventory")
    verified_assets = [row for row in registry["models"] if row["status"] == "verified"]
    if not any(row["source_checkpoint_sha256"] == MAIN_SHA256 for row in verified_assets):
        raise ValueError("the primary asset must have passed export and verification")
    return evaluation, old_models, len(verified_assets)


def headline(fig, title, subtitle):
    fig.text(.04, .92, title, fontsize=24, weight="bold", color=COLORS["ink"])
    fig.text(.04, .855, subtitle, fontsize=11, color="#40525E")
    fig.text(.96, .027, "DRM · PART 10 · @AdnanMasood", ha="right", fontsize=8, family="monospace")


def benchmark_figure(evaluation):
    rows = evaluation["models"]
    values = [[row["benchmark"]["tasks"][name]["metrics"]["acc,none"] * 100 for name in CORE_TASKS]
              for row in rows]
    if any(not math.isfinite(value) or not 0. <= value <= 100. for row in values for value in row):
        raise ValueError("figure needs measured, bounded accuracy")
    examples = [rows[0]["benchmark"]["tasks"][name]["documents"] for name in CORE_TASKS]
    scope = "Full selected splits" if evaluation["benchmark_pilot"]["mode"] == "full" else "Frozen subset"
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    fig.subplots_adjust(top=.78, bottom=.22, left=.09, right=.96)
    headline(fig, "Five ways to score a continuation", f"{scope} · zero-shot harness 0.4.13 · shared query roster")
    x = np.arange(len(TASK_NAMES))
    for i, (data, label, color) in enumerate(zip(values, ["DRM 125M · 500M targets", "Published GPT-2 124M"],
                                                 [TEAL, COLORS["history"]], strict=True)):
        bars = ax.bar(x + ((i - .5) * .33), data, .30, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in data], padding=3, fontsize=9)
    ax.set_xticks(x, [f"{task}\nn={n:,}" for task, n in zip(TASK_NAMES, examples, strict=True)])
    ax.set_ylim(0, max(6., max(max(row) for row in values) * 1.23))
    ax.set_ylabel("Raw accuracy (%)")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    caption = (f"{scope} from the same pinned task definitions and document roster for both checkpoints. "
               "Scores are raw accuracy. How the harness assigns a correct answer differs by task, so read the five pairs separately.")
    alt = "Grouped bar chart of zero-shot accuracy for DRM 125M and published GPT-2 124M. " + " ".join(
        f"{task}, {n:,} items: {ours:.1f}% DRM and {ref:.1f}% GPT-2."
        for task, n, ours, ref in zip(TASK_NAMES, examples, *values, strict=True))
    return fig, caption, alt


def staircase_figure(evaluation):
    rows = evaluation["staircase"]
    fig, (left, right) = plt.subplots(ncols=2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(top=.76, bottom=.24, left=.075, right=.96, wspace=.34)
    headline(fig, "Six steps from a plain decoder", "Fresh weights each time · same 50,069,504 targets and complete schedule")
    x = np.arange(len(rows))
    for corpus, name, marker, color in zip(CORPORA, CORPUS_NAMES, ("o", "s"), (TEAL, ORANGE), strict=True):
        left.plot(x, [row["heldout"][corpus]["bpb"] for row in rows], marker=marker, label=name, color=color)
    left.set_ylabel("Bits per source byte (lower is better)")
    left.legend(frameon=False)
    size = [row["params_total"] / 1e6 for row in rows]
    bars = right.bar(x, size, color=COLORS["history"])
    right.set_ylabel("Total parameters (millions)")
    right.set_ylim(0, max(size) * 1.18)
    right.bar_label(bars, labels=[f"{value:.2f}" for value in size], padding=3, fontsize=8)
    for ax in (left, right):
        ax.set_xticks(x, STAGE_NAMES, rotation=28, ha="right")
        ax.grid(axis="x", visible=False)
    caption = ("Each point is a separately trained 30M-class model. Each upgrade was added on top of the ones to its left. "
               "The left panel compares loss on frozen documents and the right panel shows the actual parameter count.")
    alt = "Six cumulative architecture stages, in order. FineWeb-Edu BPB, TinyStories BPB, and total parameters in millions: " + " ".join(
        f"{stage}: {row['heldout']['fineweb']['bpb']:.3f}, {row['heldout']['tinystories']['bpb']:.3f}, {total:.2f}M."
        for stage, row, total in zip(STAGE_NAMES, rows, size, strict=True))
    return fig, caption, alt


def decoding_figure(evaluation):
    measured = evaluation["models"][0]["decode_quantization"]
    if measured["int8"]["accelerated_int8_kernel"] or measured["nvfp4"]["available"]:
        raise ValueError("decoder chart caption assumes storage-only INT8 and unverified NVFP4")
    labels = ["FP32 · cached", "FP32 · recompute", "INT8 · cached"]
    methods = ["fp32_cached", "fp32_recompute", "int8_cached"]
    speeds = [measured[key]["median_decode_tokens_per_second"] for key in methods]
    memories = [measured["int8"][name] / 1e6 for name in ("storage_bytes_before", "storage_bytes_after")]
    fig, (left, right) = plt.subplots(ncols=2, figsize=(12.4, 5.7), gridspec_kw={"width_ratios": [1.42, 1]})
    fig.subplots_adjust(top=.75, bottom=.18, left=.18, right=.95, wspace=.49)
    headline(fig, "Packing weights changes storage and decoding costs",
             "DRM 125M · batch one · median of five timed repeats · prefill excluded")
    for ax, names, values, prefix, colors in ((left, labels, speeds, "Decode rate (tokens/s)",
                                               [TEAL, COLORS["history"], ORANGE]),
                                              (right, ["FP32", "INT8"], memories, "Model tensor storage (MB)",
                                               [TEAL, ORANGE])):
        bars = ax.barh(names, values, color=colors)
        ax.invert_yaxis()
        ax.set_xlabel(prefix)
        ax.set_xlim(0, max(values) * 1.25)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=4, fontsize=9)
        ax.grid(axis="y", visible=False)
    change = measured["int8_bpb_delta"]
    caption = ("INT8 stores eligible linear weights compactly and converts them to floating point at each use. "
               f"On the same 64 FineWeb-Edu documents it changed BPB by {change:+.4f}. "
               "No native NVFP4 backend was verified.")
    alt = ("Two horizontal bar charts. Median decode rates were "
           + ", ".join(f"{name} {value:.1f} tokens per second" for name, value in zip(labels, speeds, strict=True))
           + f". FP32 occupied {memories[0]:.1f} MB, and INT8 occupied {memories[1]:.1f} MB of tensor storage.")
    return fig, caption, alt


def scoreboard_figure(evaluation, previous):
    main, reference = evaluation["models"]
    stages = evaluation["staircase"]
    lines = [
        *[(f"P9 · {row['params_total']/1e6:.1f}M · {row['target_count']/1e6:.1f}M targets", row, COLORS["history"])
          for row in previous],
        ("P10 · 30M staircase baseline", stages[0], ORANGE),
        ("P10 · 29M staircase final", stages[-1], ORANGE),
        ("P8/P10 · 125M · 500M targets", main, TEAL),
        ("Published GPT-2 124M", reference, "#637E89"),
    ]
    fig, axes = plt.subplots(ncols=2, figsize=(12.4, 6.6), sharey=True)
    fig.subplots_adjust(top=.79, bottom=.14, left=.278, right=.96, wspace=.24)
    headline(fig, "Put each number back into its training history",
             "Bits per UTF-8 byte after scoring identical frozen held-out documents")
    labels = [name for name, _, _ in lines]
    for ax, corpus, name in zip(axes, CORPORA, CORPUS_NAMES, strict=True):
        data = [row["heldout"][corpus]["bpb"] for _, row, _ in lines]
        bars = ax.barh(labels, data, color=[color for _, _, color in lines], height=.62)
        ax.set_title(name, loc="left", weight="bold")
        ax.set_xlabel("Bits per byte")
        ax.set_xlim(0, max(data) * 1.23)
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in data], padding=3, fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    caption = ("All rows share the scoring protocol inside each corpus. The six short Part 9 runs, the two endpoint "
               "ablation models, and the retained 500M-target model differ in training budget. Published GPT-2 has its own training history.")
    alt = "Two horizontal panels show FineWeb-Edu and TinyStories BPB, respectively. " + " ".join(
        f"{name}: {row['heldout']['fineweb']['bpb']:.3f} and {row['heldout']['tinystories']['bpb']:.3f}."
        for name, row, _ in lines)
    return fig, caption, alt


def release_figure(verified_count):
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.subplots_adjust(top=.76, bottom=.13, left=.045, right=.955)
    headline(fig, "From training checkpoint to reloadable weights",
             f"{verified_count} of 23 original checkpoints verified for the local handoff")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = (
        ("Match the receipt", "Verify original hash\nand step count"),
        ("Export learned state", "Weights, tokenizer,\nconfiguration; no optimizer"),
        ("Reload offline", "Check token IDs,\ntied weights and logits"),
        ("Stage the handoff", "Source tree, model\narchives and checksums"),
    )
    starts = [.025, .272, .519, .766]
    for i, (title, detail) in enumerate(steps):
        x = starts[i]
        ax.add_patch(FancyBboxPatch((x, .27), .209, .51, boxstyle="round,pad=.010,rounding_size=.018",
                                    facecolor="white", edgecolor=TEAL, linewidth=1.3))
        ax.text(x + .016, .65, title, fontsize=10.4, weight="bold", color=TEAL)
        ax.text(x + .016, .46, detail, fontsize=9.3, ha="left", va="center")
        if i < len(steps) - 1:
            ax.annotate("", xy=(starts[i + 1] - .006, .525), xytext=(x + .219, .525),
                        arrowprops={"arrowstyle": "->", "color": TEAL})
    ax.text(.025, .081, "Handoff state · Local staging. Upstream license notices retained. Project licensing pending review.",
            fontsize=9, color="#40525E")
    caption = (f"{verified_count} of 23 original model archives passed the release path. The trained state and "
               "configuration can be loaded independently of the optimizer, corpus cache, and private training environment.")
    alt = ("Four steps from a receipt to a checked model archive: verify the exact training checkpoint, "
           "export weights with tokenizer and model config, compare an offline reload, and stage source and archives separately. "
           f"Verified archives: {verified_count} of 23. The handoff is local and licensing awaits review.")
    return fig, caption, alt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--part09-summary", type=Path, required=True)
    parser.add_argument("--part09-verification", type=Path, required=True)
    parser.add_argument("--release-registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluation, history, assets = load_inputs(args)
    apply_drm_theme()
    args.output.mkdir(parents=True, exist_ok=True)
    for figure_id, rendered in (
        ("Figure_01", benchmark_figure(evaluation)),
        ("Figure_02", staircase_figure(evaluation)),
        ("Figure_03", decoding_figure(evaluation)),
        ("Figure_04", scoreboard_figure(evaluation, history)),
        ("Figure_05", release_figure(assets)),
    ):
        fig, caption, alt = rendered
        for extension in ("png", "svg"):
            fig.savefig(args.output / f"{figure_id}.{extension}")
        plt.close(fig)
        metadata = {"id": figure_id, "png": f"{figure_id}.png", "svg": f"{figure_id}.svg",
                    "caption": caption, "alt_text": alt,
                    "evaluation_sha256": file_sha256(args.evaluation),
                    "part09_summary_sha256": file_sha256(args.part09_summary),
                    "release_registry_sha256": file_sha256(args.release_registry)}
        (args.output / f"{figure_id}.metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "rendered", "figures": 5, "verified_release_assets": assets}))


if __name__ == "__main__":
    main()
