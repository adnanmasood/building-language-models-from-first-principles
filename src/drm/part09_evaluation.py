"""Matched evaluation and short-budget forecasting for the Part 9 ladder."""

import math
import random
from collections.abc import Sequence

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .eval.scaling import bootstrap_scaling, fit_scaling, leave_one_out
from .models.gpt3_configs import FLAGSHIP_NAME, get_config, parameter_counts
from .part08 import TARGETS_PER_UPDATE, hellaswag_fields
from .part08_evaluation import choice_inputs, rank_choices, score_windows
from .part09_training import ANCHOR_PARAMETERS, ANCHOR_UPDATES, STUDY_ID, ceil_div


CONTEXT = 1024
MIN_DOCUMENT_TOKENS = 600
EARLY_POSITION = 50
LATE_POSITION = 500
QUERY_COUNT = 128
SHOTS = (0, 1, 5)
SEED = 42


def paired_interval(deltas: Sequence[float], *, draws=2000, seed=SEED) -> list[float]:
    """Percentile interval for a same-document or same-query mean difference."""
    values = np.asarray(deltas, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("paired deltas must be nonempty, finite, and one-dimensional")
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(draws)]
    return np.quantile(means, [.025, .975]).tolist()


@torch.no_grad()
def contiguous_positions(
    model,
    document_ids,
    *,
    eot_id=50256,
    device="cuda",
    batch_size=2,
) -> dict:
    """Score the first 500 positions on one fixed cohort of complete documents."""
    if batch_size < 1 or model.context_length < LATE_POSITION:
        raise ValueError("batch size must be positive and context must cover position 500")
    eligible = []
    for index, ids in enumerate(document_ids):
        if eot_id in ids:
            raise ValueError("provide content tokens without an embedded boundary")
        if len(ids) >= MIN_DOCUMENT_TOKENS:
            eligible.append((index, ids))
    if not eligible:
        raise ValueError("no documents meet the 600-content-token threshold")

    model.eval().float()
    positions = np.zeros(LATE_POSITION, dtype=np.float64)
    strata = {}
    records = []
    for start in range(0, len(eligible), batch_size):
        group = eligible[start:start + batch_size]
        x = torch.tensor([[eot_id, *ids[:LATE_POSITION - 1]] for _, ids in group], device=device)
        y = torch.tensor([ids[:LATE_POSITION] for _, ids in group], device=device)
        logits = model(x)
        losses = []
        for offset in range(0, LATE_POSITION, 128):
            targets = y[:, offset:offset + 128]
            selected = logits[:, offset:offset + 128].double()
            losses.append(cross_entropy(selected.transpose(1, 2), targets, reduction="none"))
        matrix = torch.cat(losses, dim=1).cpu().numpy()
        if not np.isfinite(matrix).all():
            raise FloatingPointError("nonfinite contiguous-document loss")
        for (document_index, ids), row in zip(group, matrix, strict=True):
            early = float(row[EARLY_POSITION - 1])
            late = float(row[LATE_POSITION - 1])
            delta = late - early
            records.append({"document_index": document_index, "content_tokens": len(ids),
                            "position_50_nats": early, "position_500_nats": late,
                            "late_minus_early_nats": delta})
            bucket = "600–999" if len(ids) < 1000 else "1,000–1,999" if len(ids) < 2000 else "2,000+"
            strata.setdefault(bucket, []).append(delta)
            positions += row
        del logits

    deltas = [row["late_minus_early_nats"] for row in records]
    curve = (positions / len(records)).tolist()
    return {
        "minimum_document_content_tokens": MIN_DOCUMENT_TOKENS,
        "documents_scored": len(records),
        "documents_skipped": len(document_ids) - len(records),
        "positions_1_based": [EARLY_POSITION, LATE_POSITION],
        "position_50_mean_nats": curve[EARLY_POSITION - 1],
        "position_500_mean_nats": curve[LATE_POSITION - 1],
        "mean_late_minus_early_nats": float(np.mean(deltas)),
        "paired_document_bootstrap_95_interval_nats": paired_interval(deltas),
        "length_strata": [
            {"content_tokens": bucket, "documents": len(values), "mean_late_minus_early_nats": float(np.mean(values))}
            for bucket, values in sorted(strata.items())
        ],
        "curve_positions_1_based": [1, LATE_POSITION],
        "curve_mean_nats": curve,
        "records": records,
        "interpretation": ("Every position uses the same eligible document cohort and its own true preceding tokens. "
                           "A negative delta describes lower loss later in documents. Position, content, and predictability can covary."),
    }


def select_hellaswag(rows, *, queries=QUERY_COUNT, seed=SEED) -> dict:
    """Freeze a query roster and nested demonstrations before model scoring."""
    demo_count = max(SHOTS)
    if queries < 1 or len(rows) < queries + demo_count:
        raise ValueError("not enough HellaSwag rows for the fixed query and demonstration panel")
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    selected, contexts, sources = [], set(), set()
    for index in order:
        row = rows[index]
        context, endings, label = hellaswag_fields(row)
        if len(endings) != 4 or label not in range(4) or not all(ending.strip() for ending in endings):
            raise ValueError(f"HellaSwag row {index} is missing its four labeled endings")
        source = row.get("source_id") or None
        context_key = " ".join(context.casefold().split())
        if context_key in contexts or source is not None and source in sources:
            continue
        contexts.add(context_key)
        if source is not None:
            sources.add(source)
        selected.append(index)
        if len(selected) == queries + demo_count:
            return {"seed": seed, "query_indices": selected[demo_count:],
                    "demonstration_indices": selected[:demo_count], "shot_counts": list(SHOTS),
                    "selection": "Seeded row shuffle, keeping distinct normalized contexts and available source IDs"}
    raise ValueError("not enough distinct HellaSwag contexts or source IDs")


def hellaswag_windows(rows, panel, tokenizer, *, context_limit=CONTEXT):
    """Make the same four continuations for each query and each nested demo set."""
    demonstrations = [hellaswag_fields(rows[index]) for index in panel["demonstration_indices"]]
    queries = panel["query_indices"]
    if len(set(queries)) != len(queries) or set(queries) & set(panel["demonstration_indices"]):
        raise ValueError("HellaSwag query and demonstration rows must be disjoint and unique")
    if len(set(panel["demonstration_indices"])) != max(SHOTS):
        raise ValueError("the fixed HellaSwag panel needs five unique demonstrations")
    examples = [context + endings[label] for context, endings, label in demonstrations]
    for query_index in queries:
        context, endings, label = hellaswag_fields(rows[query_index])
        for shots in SHOTS:
            prompt = "\n\n".join([*examples[:shots], context])
            prompt_tokens = len(tokenizer.encode_ordinary(prompt))
            continuation_tokens = [len(tokenizer.encode_ordinary(ending)) for ending in endings]
            if prompt_tokens + max(continuation_tokens) - 1 > context_limit:
                raise ValueError(f"HellaSwag row {query_index} with {shots} shots exceeds the intact prompt budget")
            yield query_index, shots, label, endings, choice_inputs(
                prompt, endings, tokenizer, limit=context_limit
            )


def score_hellaswag(model, windows, *, device="cuda") -> dict:
    """Score entire endings only. Demonstration text is conditioning context."""
    rows = []
    for query_index, shots, label, endings, inputs in windows:
        scores = score_windows(model, inputs, device=device, batch=2)
        raw, normalized = rank_choices(scores, endings)
        rows.append({
            "query_index": query_index, "shots": shots, "label": label,
            "log_likelihoods_nats": scores,
            "prediction": raw, "normalized_prediction": normalized,
            "correct": raw == label, "normalized_correct": normalized == label,
            "prompt_tokens": inputs[0][2] + 1,
            "continuation_tokens": [len(labels) - first for _, labels, first in inputs],
            "ending_characters": [len(ending.removeprefix(" ")) for ending in endings],
        })

    conditions = []
    zero_shot = {row["query_index"]: row for row in rows if row["shots"] == 0}
    if not zero_shot:
        raise ValueError("no HellaSwag queries scored")
    for shots in SHOTS:
        selected = [row for row in rows if row["shots"] == shots]
        if len(selected) != len(zero_shot) or set(row["query_index"] for row in selected) != zero_shot.keys():
            raise ValueError("the same HellaSwag query IDs are required at each shot count")
        summary = {"shots": shots, "count": len(selected)}
        for key, label in (("correct", "raw"), ("normalized_correct", "character_normalized")):
            correct = sum(row[key] for row in selected)
            deltas = [int(row[key]) - int(zero_shot[row["query_index"]][key]) for row in selected]
            summary.update({
                f"{label}_correct": correct,
                f"{label}_accuracy": correct / len(selected),
                f"{label}_delta_from_zero_shot": float(np.mean(deltas)),
                f"{label}_paired_95_interval": paired_interval(deltas),
            })
        conditions.append(summary)
    return {"chance_accuracy": .25, "conditions": conditions, "records": rows}


def exploratory_forecast(rows, *, bootstrap_draws=200, seed=SEED) -> dict:
    """Fit one proportional-budget slice and report extrapolation diagnostics."""
    if len(rows) != 6:
        raise ValueError("the exploratory forecast requires all six measured rungs")
    counts = [row["params_total"] for row in rows]
    if counts != sorted(set(counts)):
        raise ValueError("rungs must be ordered by increasing actual parameter count")
    reference = rows[0]["heldout"]["fineweb"]
    source_keys = ("source_sha256", "targets", "source_bytes", "context", "stride")
    for row in rows:
        heldout = row["heldout"]["fineweb"]
        if any(heldout[key] != reference[key] for key in source_keys):
            raise ValueError("the six scaling measurements must share identical held-out inputs and scoring")
    losses = [row["heldout"]["fineweb"]["nll_nats"] / reference["targets"] for row in rows]
    target = parameter_counts(get_config(FLAGSHIP_NAME))["params_total"]
    target_short_updates = ceil_div(ANCHOR_UPDATES * target, ANCHOR_PARAMETERS)
    factor = reference["targets"] / (math.log(2) * reference["source_bytes"])
    artifact = {
        "study_id": STUDY_ID, "tier": "short-study",
        "forecast_protocol": "DRM short-study exploratory forecast v1",
        "publication_eligible": False, "publication_eligible_for_flagship": False,
        "flagship_launched": False,
        "target_model": FLAGSHIP_NAME, "target_params_total": target,
        "target_hypothetical_short_study_updates": target_short_updates,
        "target_hypothetical_short_study_targets": target_short_updates * TARGETS_PER_UPDATE,
        "target_is_unobserved": True, "metric": "FineWeb heldout cross-entropy in nats per target",
        "loss_model": "L(N) = E + A / N**alpha",
        "observations": [
            {"name": row["name"], "params_total": n, "targets": row["target_count"],
             "run_id": row["run_id"], "checkpoint_sha256": row["checkpoint_sha256"],
             "loss_nats_per_target": loss, "bpb": loss * factor}
            for row, n, loss in zip(rows, counts, losses, strict=True)
        ],
        "interpretation": ("Exploratory extrapolation along this proportional short-budget recipe. "
                           "It does not estimate an independent data exponent or imply compute optimality. "
                           "Uncertainty excludes unmeasured training seeds and model misspecification."),
    }
    try:
        fit = fit_scaling(counts, losses)
    except (ValueError, RuntimeError) as error:
        return {**artifact, "status": "fit_unavailable", "diagnostic": str(error)}
    fitted = fit.predict(counts).tolist()
    prediction = float(fit.predict(target))
    artifact.update(status="exploratory_fit", fit=fit.to_dict(), predicted_loss=prediction,
                    predicted_bpb=prediction * factor,
                    fitted_loss_by_rung=fitted,
                    observed_minus_fitted_nats=[actual - estimate for actual, estimate in zip(losses, fitted)],
                    floor_near_zero=fit.E < 1e-8, exponent_near_fit_bound=fit.alpha < .0001 or fit.alpha > 4.9999,
                    largest_rung_loss_exceeds_smallest=losses[-1] > losses[0])
    try:
        artifact["leave_one_out"] = leave_one_out(counts, losses)
        without_largest = float(fit_scaling(counts[:-1], losses[:-1]).predict(target))
        artifact["without_largest_rung"] = {"predicted_loss": without_largest,
                                            "difference_from_all_rungs_nats": without_largest - prediction}
    except (ValueError, RuntimeError) as error:
        artifact["sensitivity_status"] = f"unavailable: {error}"
    try:
        bootstrap = bootstrap_scaling(counts, losses, target, n_boot=bootstrap_draws, seed=seed)
        artifact["bootstrap"] = {key: value for key, value in bootstrap.items()
                                 if key.startswith("bootstrap_") or key in {"confidence", "interval"}}
        artifact["bpb_interval"] = [value * factor for value in bootstrap["interval"]]
    except (ValueError, RuntimeError) as error:
        artifact["bootstrap_status"] = f"unavailable: {error}"
    return artifact
