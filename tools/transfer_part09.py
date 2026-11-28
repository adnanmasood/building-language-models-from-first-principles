"""Export portable Spark evidence and check every transferred byte before extraction."""

import argparse
import base64
import hashlib
import io
import json
import lzma
import math
import os
from pathlib import Path
import re
import shlex
from statistics import fmean
import tarfile
import tempfile

from drm.part09_evaluation import QUERY_COUNT, SHOTS, paired_interval
from drm.part09_training import (
    ANCHOR_RECEIPT, FINEWEB_HELDOUT_SHA256, STUDY_ID, TRAIN_MANIFEST_SHA256,
    ladder_plan, verify_update_rows,
)
from evaluate_part09 import HELLASWAG_SHA256, HOLDOUT_PINS, check_rungs


ARCHIVE_NAME = "evidence.tar.xz"
DEFAULT_STUDY = Path("results/part09/short-study")
DEFAULT_TERMINAL = Path("results/part09/terminal")
MAX_ARCHIVE = 8_000_000
MAX_MEMBER = 8_000_000
MAX_TOTAL = 32_000_000
MAX_MEMBERS = 256
MAX_TAR = MAX_TOTAL + 1536 * MAX_MEMBERS + 10_240
TERMINAL_LABELS = {
    "readiness-v1", "short-study-tests", "short-study-preflight", "short-study-pilot",
    "short-study-train", "short-study-score", "short-study-forecast",
}
PRIVATE = re.compile(
    r"/(?:Users|home|private|tmp|mnt|work|workspace)/[^ \t\r\n\"'<>]+"
    r"|[A-Za-z]:\\Users\\[^ \t\r\n\"'<>]+"
    r"|\bspark-[0-9a-f]{4,}\b"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b",
    re.IGNORECASE,
)
TIMESTAMPS = re.compile(r"\b\d{8}T\d{6}Z\b|\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?")
SECRET = re.compile(r"(?i)\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|Bearer\s+[^\s]+)")
NAMES = [rung.name for rung in ladder_plan()]
EVALUATION = "evaluation/evaluation.json"
FORECAST = "evaluation/exploratory-forecast.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack_json(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def parse_json(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON keys")
        return result

    def nonfinite(value):
        raise ValueError(f"unexpected JSON constant: {value}")

    return json.loads(data, object_pairs_hook=unique, parse_constant=nonfinite)


def exact_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def near(a, b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9)


def check_public(name, raw):
    text = raw.decode("utf-8")
    require(not PRIVATE.search(text) and not SECRET.search(text), f"private path, host, or credential in {name}")
    if name.startswith("terminal/"):
        require(not TIMESTAMPS.search(text), f"machine timestamp in {name}")


def check_budget(rows):
    check_rungs(rows)
    for row in rows:
        require(exact_digest(row["checkpoint_sha256"]), "invalid checkpoint digest")
        require(isinstance(row["run_id"], str) and bool(row["run_id"]), "missing run identity")
    require(rows[-1]["checkpoint_sha256"] == ANCHOR_RECEIPT["sha256"], "Part 8 anchor digest differs")
    require([row["source"] for row in rows] == ["new-training"] * 5 + ["part08-retained"], "rung lineage differs")


def check_heldouts(heldout):
    require(set(heldout) == set(HOLDOUT_PINS), "expected both frozen heldouts")
    for corpus, (digest, count, bytes_scored, targets) in HOLDOUT_PINS.items():
        row = heldout[corpus]
        require((row["source_sha256"], row["documents"], row["source_bytes"], row["targets"]) ==
                (digest, count, bytes_scored, targets), f"{corpus}: heldout denominator differs")
        require((row["context"], row["stride"]) == (1024, 512), f"{corpus}: scoring windows differ")
        nll = row["nll_nats"]
        require(nll >= 0 and near(row["bpb"], nll / math.log(2) / bytes_scored)
                and near(row["loss_nats_per_target"], nll / targets), f"{corpus}: loss arithmetic differs")


def check_position_summary(result):
    require(result["documents_scored"] == 491 and result["documents_skipped"] == 479,
            "FineWeb contiguous-cohort counts differ")
    require(result["positions_1_based"] == [50, 500] and result["minimum_document_content_tokens"] == 600,
            "contiguous-position policy differs")
    require(near(result["mean_late_minus_early_nats"],
                 result["position_500_mean_nats"] - result["position_50_mean_nats"]),
            "signed contiguous-position difference differs")


def check_positions(result):
    check_position_summary(result)
    rows = result["records"]
    indices = [row["document_index"] for row in rows]
    require(len(indices) == 491 and indices == sorted(set(indices))
            and all(0 <= index < 970 for index in indices), "contiguous documents differ")
    for row in rows:
        require(row["content_tokens"] >= 600 and near(
            row["late_minus_early_nats"], row["position_500_nats"] - row["position_50_nats"]),
            "invalid contiguous-document score")
    curve = result["curve_mean_nats"]
    require(len(curve) == 500 and result["curve_positions_1_based"] == [1, 500]
            and all(math.isfinite(value) and value >= 0 for value in curve), "invalid curve")
    for index, key in [(49, "position_50"), (499, "position_500")]:
        require(near(curve[index], fmean(row[f"{key}_nats"] for row in rows))
                and near(curve[index], result[f"{key}_mean_nats"]), "curve anchors do not match document rows")
    deltas = [row["late_minus_early_nats"] for row in rows]
    require(near(fmean(deltas), result["mean_late_minus_early_nats"]), "position mean differs")
    interval = result["paired_document_bootstrap_95_interval_nats"]
    require(len(interval) == 2 and all(near(a, b) for a, b in zip(interval, paired_interval(deltas), strict=True)),
            "paired document interval differs")
    strata = [
        ("600–999", [row["late_minus_early_nats"] for row in rows if row["content_tokens"] < 1000]),
        ("1,000–1,999", [row["late_minus_early_nats"] for row in rows if 1000 <= row["content_tokens"] < 2000]),
        ("2,000+", [row["late_minus_early_nats"] for row in rows if row["content_tokens"] >= 2000]),
    ]
    expected_strata = [(bucket, len(values), fmean(values)) for bucket, values in sorted(strata) if values]
    recorded_strata = result["length_strata"]
    require(len(recorded_strata) == len(expected_strata), "position length strata differ")
    for row, (bucket, count, mean) in zip(recorded_strata, expected_strata, strict=True):
        require(row["content_tokens"] == bucket and row["documents"] == count
                and near(row["mean_late_minus_early_nats"], mean), "position strata arithmetic differs")
    return [(row["document_index"], row["content_tokens"]) for row in rows]


def check_panel(panel):
    queries, demos = panel["query_indices"], panel["demonstration_indices"]
    require(panel["seed"] == 42 and panel["shot_counts"] == list(SHOTS)
            and len(queries) == QUERY_COUNT and len(demos) == max(SHOTS)
            and len(set(queries + demos)) == QUERY_COUNT + max(SHOTS)
            and all(isinstance(index, int) and 0 <= index < 10_042 for index in queries + demos),
            "HellaSwag roster differs")
    return queries


def check_fewshot_summary(result):
    require(result["chance_accuracy"] == .25 and [row["shots"] for row in result["conditions"]] == list(SHOTS),
            "HellaSwag evaluation settings differ")
    for summary in result["conditions"]:
        require(summary["count"] == QUERY_COUNT, "HellaSwag paired query count differs")
        for key in ("raw", "character_normalized"):
            correct = summary[f"{key}_correct"]
            require(isinstance(correct, int) and 0 <= correct <= QUERY_COUNT
                    and near(summary[f"{key}_accuracy"], correct / QUERY_COUNT),
                    "HellaSwag accuracy denominator differs")
            delta = (correct - result["conditions"][0][f"{key}_correct"]) / QUERY_COUNT
            interval = summary[f"{key}_paired_95_interval"]
            require(near(summary[f"{key}_delta_from_zero_shot"], delta)
                    and len(interval) == 2 and -1 <= interval[0] <= interval[1] <= 1,
                    "HellaSwag paired difference or interval is malformed")


def check_fewshot(result, queries):
    check_fewshot_summary(result)
    rows = result["records"]
    require([(row["query_index"], row["shots"]) for row in rows] ==
            [(query, shot) for query in queries for shot in SHOTS], "HellaSwag ordinals differ")
    for row in rows:
        scores, lengths = row["log_likelihoods_nats"], row["ending_characters"]
        sizes = row["continuation_tokens"]
        require(len(scores) == len(lengths) == len(sizes) == 4 and all(value > 0 for value in lengths + sizes)
                and all(math.isfinite(value) and value <= 0 for value in scores), "invalid continuation scores")
        require(row["label"] in range(4) and 0 < row["prompt_tokens"] <= 1024
                and row["prompt_tokens"] + max(sizes) - 1 <= 1024, "invalid query label or lengths")
        raw = max(range(4), key=lambda i: scores[i])
        normalized = max(range(4), key=lambda i: scores[i] / lengths[i])
        require((row["prediction"], row["normalized_prediction"], row["correct"], row["normalized_correct"]) ==
                (raw, normalized, raw == row["label"], normalized == row["label"]), "HellaSwag ranking differs")
    baseline = rows[::len(SHOTS)]
    for offset, summary in enumerate(result["conditions"]):
        selected = rows[offset::len(SHOTS)]
        for row, control in zip(selected, baseline, strict=True):
            require(row["label"] == control["label"] and row["continuation_tokens"] == control["continuation_tokens"]
                    and row["ending_characters"] == control["ending_characters"], "query or continuation changes across shots")
        for key, field in [("raw", "correct"), ("character_normalized", "normalized_correct")]:
            deltas = [int(row[field]) - int(control[field]) for row, control in zip(selected, baseline, strict=True)]
            ci = summary[f"{key}_paired_95_interval"]
            require(sum(row[field] for row in selected) == summary[f"{key}_correct"]
                    and near(fmean(deltas), summary[f"{key}_delta_from_zero_shot"])
                    and len(ci) == 2 and all(near(a, b) for a, b in zip(ci, paired_interval(deltas), strict=True)),
                    "HellaSwag paired summaries differ")
    return [row["label"] for row in baseline]


def check_forecast(forecast, rows):
    require(forecast["study_id"] == STUDY_ID and forecast["tier"] == "short-study"
            and forecast["forecast_protocol"] == "DRM short-study exploratory forecast v1"
            and forecast["publication_eligible"] is False and forecast["publication_eligible_for_flagship"] is False
            and forecast["flagship_launched"] is False and forecast["target_is_unobserved"] is True
            and forecast["target_params_total"] == 355_871_744
            and forecast["target_hypothetical_short_study_targets"] == 284_295_168,
            "forecast scope differs")
    require(len(forecast["observations"]) == len(rows), "forecast input count differs")
    for obs, row in zip(forecast["observations"], rows, strict=True):
        fineweb = row["heldout"]["fineweb"]
        require((obs["name"], obs["params_total"], obs["targets"], obs["run_id"], obs["checkpoint_sha256"]) ==
                (row["name"], row["params_total"], row["target_count"], row["run_id"], row["checkpoint_sha256"])
                and near(obs["loss_nats_per_target"], fineweb["loss_nats_per_target"])
                and near(obs["bpb"], fineweb["bpb"]), "forecast observations do not match heldout evidence")
    if forecast["status"] == "fit_unavailable":
        require(bool(forecast["diagnostic"]), "missing failed-fit diagnostic")
        return
    require(forecast["status"] == "exploratory_fit", "unrecognized forecast fit state")
    fit = forecast["fit"]
    target = forecast["target_params_total"]
    factor = HOLDOUT_PINS["fineweb"][3] / (math.log(2) * HOLDOUT_PINS["fineweb"][2])
    predicted = fit["E"] + fit["A"] / target ** fit["alpha"]
    require(near(predicted, forecast["predicted_loss"]) and near(predicted * factor, forecast["predicted_bpb"]),
            "forecast point estimate arithmetic differs")
    fitted = forecast["fitted_loss_by_rung"]
    residual = forecast["observed_minus_fitted_nats"]
    require(len(fitted) == len(residual) == len(rows), "fit diagnostic arrays differ")
    for obs, estimate, difference in zip(forecast["observations"], fitted, residual, strict=True):
        require(near(estimate, fit["E"] + fit["A"] / obs["params_total"] ** fit["alpha"])
                and near(difference, obs["loss_nats_per_target"] - estimate), "fit residual arithmetic differs")
    if "without_largest_rung" in forecast:
        estimate = forecast["without_largest_rung"]
        require(near(estimate["difference_from_all_rungs_nats"], estimate["predicted_loss"] - predicted),
                "leave-largest-out sensitivity arithmetic differs")
    if "bootstrap" in forecast:
        bootstrap = forecast["bootstrap"]
        low, high = bootstrap["interval"]
        require(0 <= low <= high and bootstrap["confidence"] == .95
                and bootstrap["bootstrap_successes"] >= 160 and bootstrap["bootstrap_requested"] == 200
                and len(forecast["bpb_interval"]) == 2
                and all(near(a, b * factor) for a, b in zip(forecast["bpb_interval"], (low, high), strict=True)),
                "forecast interval is malformed")


def portable_text(text, cwd):
    if cwd not in ("", "/", "."):
        text = text.replace(cwd, "$PROJECT_ROOT")
    text = re.sub(r"(?<![\w.])\.\./part08(?=/|\b)", lambda _: "$PART08_ROOT", text)
    text = PRIVATE.sub("[local environment]", text)
    text = SECRET.sub("[credential omitted]", text)
    return TIMESTAMPS.sub("[timestamp omitted]", text)


def terminal_members(folder, labels):
    entries = []
    members = {}
    for path in sorted(folder.glob("*/capture.json")):
        receipt = parse_json(path.read_bytes())
        label = receipt["label"]
        if label not in labels or "exit_code" not in receipt:
            continue
        require(receipt["part"] == 9 and path.parent.name == receipt["capture_id"], "terminal receipt identity differs")
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", label), "invalid terminal label")
        raw = (path.parent / "output.log").read_bytes()
        require((len(raw), sha(raw)) == (receipt["output_bytes"], receipt["output_sha256"]),
                f"terminal transcript checksum differs for {label}")
        cwd = receipt.get("cwd", "")
        args = [portable_text(value, cwd) for value in receipt["argv"]]
        if Path(receipt["argv"][0]).name.startswith("python"):
            args[0] = "python"
        if args[0].startswith("[local environment]"):
            args[0] = "$LAUNCHER"
        command = " ".join(
            '"' + arg + '"' if re.fullmatch(r"\$[A-Z_][A-Z0-9_]*(?:/[a-zA-Z0-9_./-]+)?", arg) else shlex.quote(arg)
            for arg in args
        )
        lines = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw.decode("utf-8", errors="replace")).splitlines()
        retained = lines if len(lines) <= 12 else lines[:5] + ["[… additional captured lines omitted …]"] + lines[-6:]
        # Bound exceptionally wide JSON/debug lines, and never print whole raw environment details.
        output = "\n".join(portable_text(line, cwd)[:1800] for line in retained)
        fence = "`" * max(3, max((len(run) for run in re.findall(r"`+", command + output)), default=0) + 1)
        text = (
            f"# {label}\n\n"
            f"Working directory `$PROJECT_ROOT`. Exit status {receipt['exit_code']}.\n\n"
            f"{fence}bash\n{command}\n{fence}\n\n"
            f"{fence}text\n{output}\n{fence}\n\n"
            f"Original transcript SHA-256 `{receipt['output_sha256']}`. "
            "The runner verified the original transcript before export. This excerpt has portable paths.\n"
        ).encode()
        name = f"terminal/{len(entries) + 1:02d}-{label}.md"
        members[name] = text
        entries.append({"stage": label, "exit_code": receipt["exit_code"], "excerpt": name, "excerpt_sha256": sha(text),
                        "original_output_sha256": sha(raw), "original_output_bytes": len(raw)})
    members["terminal/index.json"] = pack_json(entries)
    return members


def check_terminals(members):
    entries = parse_json(members["terminal/index.json"])
    expected = {"terminal/index.json"}
    for row in entries:
        name = row["excerpt"]
        require(name not in expected and name.startswith("terminal/") and name.endswith(".md"),
                "duplicate or invalid terminal excerpt")
        require(sha(members[name]) == row["excerpt_sha256"] and exact_digest(row["original_output_sha256"])
                and row["original_output_bytes"] >= 0, "terminal excerpt lineage differs")
        expected.add(name)
    require(expected == {name for name in members if name.startswith("terminal/")}, "unaccounted terminal evidence")
    required = {"short-study-train", "short-study-score", "short-study-forecast"}
    require(required <= {row["stage"] for row in entries if row["exit_code"] == 0},
            "successful training, scoring, and forecast terminal captures are required")


def check_training(members, evaluation):
    original = members["training-manifest.json"]
    training = parse_json(original)
    require(sha(original) == evaluation["training_manifest_sha256"], "evaluation training lineage differs")
    require(training["study_id"] == STUDY_ID and training["schema_version"] == 1
            and training["status"] == "completed" and training["tier"] == "short-study"
            and training["publication_eligible_for_flagship"] is False
            and training["fineweb_heldout_sha256"] == FINEWEB_HELDOUT_SHA256
            and training["identity"]["train_manifest_sha256"] == TRAIN_MANIFEST_SHA256,
            "training protocol differs")
    rows = training["models"]
    check_budget(rows)
    require(training["new_training_targets"] == sum(row["target_count"] for row in rows[:-1]),
            "new training target sum differs")
    require([row["reused"] for row in rows] == [False] * 5 + [True], "Part 8 anchor reuse differs")
    preflight = parse_json(members["preflight.json"])
    pilot = parse_json(members["pilot.json"])
    require(preflight["status"] == "passed" and pilot["status"] == "passed"
            and preflight["identity"] == pilot["identity"] == training["identity"], "Spark readiness and pilot differ")
    require(all(row["status"] == "passed" for row in pilot["rungs"])
            and [row["rung"] for row in pilot["rungs"]] == [rung.as_record() for rung in ladder_plan()[:-1]],
            "five-shape pilot gate differs")
    for row, measured, rung in zip(rows, evaluation["models"], ladder_plan(), strict=True):
        fields = ("name", "run_id", "checkpoint_sha256", "stop_updates", "target_count", "source")
        require(all(row[key] == measured[key] for key in fields), "evaluation checkpoint does not match training")
        folder = f"training/{rung.name}"
        receipt = parse_json(members[f"{folder}/receipt.json"])
        ledger = members[f"{folder}/updates.jsonl"]
        require(receipt["milestone"] is True
                and (receipt["step"], receipt["targets"], receipt["sha256"], receipt["bytes"])
                == (row["stop_updates"], row["target_count"], row["checkpoint_sha256"], row["checkpoint_bytes"])
                and (receipt["ledger_bytes"], receipt["ledger_sha256"]) == (len(ledger), sha(ledger)),
                "checkpoint or ledger receipt differs")
        if row["reused"]:
            require(all(receipt[key] == value for key, value in ANCHOR_RECEIPT.items()), "anchor receipt differs")
        updates = [parse_json(line) for line in ledger.splitlines()]
        observed = verify_update_rows(updates, rung, rung.stop_updates)
        require(all(near(row[key], value) for key, value in observed.items()), "training update rollup differs")
    source_hashes = dict(evaluation["protocol"]["source_sha256"])
    for name, digest in training["identity"]["source_sha256"].items():
        require(source_hashes.get(name, digest) == digest, "training/evaluation source hash disagreement")
        source_hashes[name] = digest
    for name, digest in source_hashes.items():
        require(sha(members[f"code/{name}"]) == digest, "exported tested source hash differs")
    require({name for name in members if name.startswith("code/")} == {f"code/{name}" for name in source_hashes},
            "extra or missing tested source files")
    return training


def check_evaluation(members):
    evaluation = parse_json(members[EVALUATION])
    expected_protocol = (2048, 1024, "published GPT-2", "float32", "float64", False, HELLASWAG_SHA256)
    fields = ("training_context", "scoring_context", "tokenizer", "forward_precision",
              "loss_precision", "tf32", "hellaswag_validation_sha256")
    require(evaluation["study_id"] == STUDY_ID and evaluation["status"] == "complete"
            and tuple(evaluation["protocol"][field] for field in fields) == expected_protocol,
            "evaluation protocol differs")
    identity = parse_json(members["evaluation/identity.json"])
    require(all(evaluation[key] == value for key, value in identity.items()), "evaluation identity differs")
    rows = evaluation["models"]
    check_budget(rows)
    queries = check_panel(evaluation["hellaswag_panel"])
    cohort = labels = None
    for row in rows:
        folder = row["name"]
        heldout = members[f"evaluation/{folder}/heldout.json"]
        positions = members[f"evaluation/{folder}/positions.json"]
        hellaswag = members[f"evaluation/{folder}/hellaswag.json"]
        raw = {f"{folder}/heldout.json": heldout, f"{folder}/positions.json": positions,
               f"{folder}/hellaswag.json": hellaswag}
        require(row["evidence_sha256"] == {name: sha(value) for name, value in raw.items()},
                "measured rung evidence hash differs")
        require(row["heldout"] == parse_json(heldout), "heldout rollup differs")
        check_heldouts(row["heldout"])
        result = parse_json(positions)
        require(row["contiguous"] == {key: value for key, value in result.items() if key != "records"},
                "contiguous rollup differs")
        actual_cohort = check_positions(result)
        require(cohort in (None, actual_cohort), "evaluated document cohort differs across rungs")
        cohort = actual_cohort
        result = parse_json(hellaswag)
        require(row["hellaswag"] == {key: value for key, value in result.items() if key != "records"},
                "HellaSwag rollup differs")
        actual_labels = check_fewshot(result, queries)
        require(labels in (None, actual_labels), "benchmark labels differ across rungs")
        labels = actual_labels
    forecast = parse_json(members[FORECAST])
    require(forecast["evaluation_sha256"] == sha(members[EVALUATION])
            and forecast["training_manifest_sha256"] == evaluation["training_manifest_sha256"]
            and forecast["scoring_protocol"] == evaluation["protocol"], "forecast provenance differs")
    check_forecast(forecast, rows)
    return evaluation, forecast


def compact_summary(evaluation, forecast, training, members):
    rows = []
    for measured, trained in zip(evaluation["models"], training["models"], strict=True):
        contiguous = {key: value for key, value in measured["contiguous"].items() if not key.startswith("curve_")}
        inactive = {"contiguous", "elapsed_seconds_this_invocation"}
        rows.append({key: value for key, value in measured.items() if key not in inactive} | {
            "contiguous": contiguous, "active_update_seconds": trained["active_update_seconds"],
            "reused": trained["reused"], "first_training_loss": trained["first_loss"],
            "last_training_loss": trained["last_loss"],
        })
    pilot = parse_json(members["pilot.json"])
    return {
        "schema_version": 1, "study_id": STUDY_ID, "status": "measured_short_study_complete",
        "flagship_launched": False, "models": rows, "new_training_targets": training["new_training_targets"],
        "evaluation_sha256": sha(members[EVALUATION]), "forecast_sha256": sha(members[FORECAST]),
        "training_manifest_sha256": sha(members["training-manifest.json"]),
        "hellaswag_panel": evaluation["hellaswag_panel"], "evaluation_settings": evaluation["protocol"],
        "forecast": forecast,
        "pilot": [{"name": row["rung"]["name"], "performance": row["performance"],
                   "resume": "passed", "predicted_active_training_seconds": row["predicted_active_training_seconds"]}
                  for row in pilot["rungs"]],
    }


def check_compact(summary):
    require(summary["schema_version"] == 1 and summary["study_id"] == STUDY_ID
            and summary["status"] == "measured_short_study_complete" and summary["flagship_launched"] is False,
            "short-study summary scope differs")
    rows = summary["models"]
    check_budget(rows)
    require(summary["new_training_targets"] == sum(row["target_count"] for row in rows[:-1])
            and [row["reused"] for row in rows] == [False] * 5 + [True], "short-study reuse accounting differs")
    check_panel(summary["hellaswag_panel"])
    for row in rows:
        check_heldouts(row["heldout"])
        check_position_summary(row["contiguous"])
        check_fewshot_summary(row["hellaswag"])
    check_forecast(summary["forecast"], rows)
    require(all(exact_digest(summary[key]) for key in ("evaluation_sha256", "forecast_sha256", "training_manifest_sha256")),
            "missing original evidence hashes")
    require(summary["forecast"]["evaluation_sha256"] == summary["evaluation_sha256"]
            and summary["forecast"]["training_manifest_sha256"] == summary["training_manifest_sha256"],
            "authoring snapshot forecast lineage differs")


def safe_name(name):
    return (isinstance(name, str) and len(name) <= 200
            and re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
            and not name.startswith("/") and all(part not in ("", ".", "..") for part in name.split("/")))


def collect_full(study, root, terminal, labels):
    members = terminal_members(terminal, labels)
    for file in ("preflight.json", "pilot.json", "training-manifest.json", "evaluation/identity.json",
                 EVALUATION, FORECAST):
        members[file] = (study / file).read_bytes()
    training = parse_json(members["training-manifest.json"])
    evaluation = parse_json(members[EVALUATION])
    check_budget(training["models"])
    for row in training["models"]:
        name = row["name"]
        checkpoint = root / row["checkpoint_path"]
        receipt = checkpoint.with_suffix(".json").read_bytes()
        count = parse_json(receipt)["ledger_bytes"]
        require(isinstance(count, int) and 0 < count <= MAX_MEMBER, "invalid ledger prefix length")
        with (checkpoint.parent.parent / "updates.jsonl").open("rb") as stream:
            members[f"training/{name}/updates.jsonl"] = stream.read(count)
        members[f"training/{name}/receipt.json"] = receipt
        for leaf in ("heldout.json", "positions.json", "hellaswag.json"):
            file = f"evaluation/{name}/{leaf}"
            members[file] = (study / file).read_bytes()
    sources = set(training["identity"]["source_sha256"]) | set(evaluation["protocol"]["source_sha256"])
    for name in sources:
        require(safe_name(name) and name.endswith(".py"), "invalid tested source location")
        members[f"code/{name}"] = (root / name).read_bytes()
    return members


def verify_scientific_payload(members, mode):
    for name, data in members.items():
        check_public(name, data)
    check_terminals(members)
    if mode == "full":
        evaluation, forecast = check_evaluation(members)
        training = check_training(members, evaluation)
        require(parse_json(members["summary.json"]) == compact_summary(evaluation, forecast, training, members),
                "portable authoring summary differs from complete evidence")
        expected = {"preflight.json", "pilot.json", "training-manifest.json",
                    "evaluation/identity.json", EVALUATION, FORECAST, "summary.json"}
        for model in NAMES:
            expected.update(f"training/{model}/{leaf}" for leaf in ("updates.jsonl", "receipt.json"))
            expected.update(f"evaluation/{model}/{leaf}" for leaf in ("heldout.json", "positions.json", "hellaswag.json"))
        require(expected == {name for name in members if not name.startswith(("terminal/", "code/"))},
                "full evidence contains unexpected files")
    else:
        require({name for name in members if not name.startswith("terminal/")} == {"summary.json"},
                "authoring snapshot contains unexpected files")
    summary = parse_json(members["summary.json"])
    check_compact(summary)
    return summary


def archive_bytes(members, mode):
    payload_manifest = {
        "schema_version": 1, "study_id": STUDY_ID, "mode": mode,
        "payload_files": {name: {"bytes": len(raw), "sha256": sha(raw)} for name, raw in members.items()},
    }
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:xz", preset=6, format=tarfile.USTAR_FORMAT) as bundle:
        for name, raw in sorted(members.items() | {"MANIFEST.json": pack_json(payload_manifest)}.items()):
            require(safe_name(name) and len(raw) <= MAX_MEMBER, "unsafe or oversized archive member")
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            entry.mode = 0o644
            bundle.addfile(entry, io.BytesIO(raw))
    data = archive.getvalue()
    require(0 < len(data) <= MAX_ARCHIVE, "unsupported archive size")
    return data


def open_payload(data, transfer):
    decompressor = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64_000_000)
    raw_tar = decompressor.decompress(data, max_length=MAX_TAR + 1)
    require(len(raw_tar) <= MAX_TAR and decompressor.eof and not decompressor.unused_data,
            "truncated, oversized, or concatenated compressed archive")
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as archive:
        for entry in archive:
            require(safe_name(entry.name) and entry.name not in files
                    and entry.type == tarfile.REGTYPE and not entry.sparse, "unsafe or duplicate archive member")
            require(0 <= entry.size <= MAX_MEMBER and len(files) < MAX_MEMBERS, "archive exceeds member limits")
            total += entry.size
            require(total <= MAX_TOTAL, "archive exceeds uncompressed size limit")
            files[entry.name] = archive.extractfile(entry).read()
        require(not any(raw_tar[archive.offset:]), "unexpected bytes after the tar members")
    require(len(files) == transfer["members"], "archive member count differs")
    raw_manifest = files.pop("MANIFEST.json")
    manifest = parse_json(raw_manifest)
    require(manifest["study_id"] == STUDY_ID and manifest["schema_version"] == 1
            and manifest["mode"] == transfer["mode"], "archive manifest identity differs")
    require(manifest["payload_files"] == {name: {"bytes": len(raw), "sha256": sha(raw)} for name, raw in files.items()},
            "archive payload bytes or hashes differ")
    return files, raw_manifest


def read_transfer(folder):
    raw = (folder / "TRANSFER.json").read_bytes()
    require(len(raw) <= 512_000, "oversized transfer manifest")
    transfer = parse_json(raw)
    require(transfer["schema_version"] == 1 and transfer["study_id"] == STUDY_ID
            and transfer["mode"] in ("authoring", "full") and transfer["archive"] == ARCHIVE_NAME
            and exact_digest(transfer["sha256"]) and 0 < transfer["bytes"] <= MAX_ARCHIVE,
            "transfer manifest identity or size differs")
    chunks = transfer["chunks"]
    require(0 < len(chunks) <= 1200 and sum(row["bytes"] for row in chunks) == transfer["bytes"],
            "chunk counts or total bytes differ")
    for index, row in enumerate(chunks, 1):
        require(row["index"] == index and row["file"] == f"chunk-{index:03d}.txt"
                and 0 < row["bytes"] <= 24_000 and exact_digest(row["sha256"]), "invalid chunk identity")
    archive_path = folder / ARCHIVE_NAME
    files = {path.name for path in folder.glob("chunk-*.txt")}
    if files or not archive_path.is_file():
        require(files == {row["file"] for row in chunks}, "missing or unrecognized chunk envelopes")
        pieces = []
        for index, row in enumerate(chunks, 1):
            path = folder / row["file"]
            require(path.stat().st_size <= 40_000, "oversized chunk envelope")
            envelope = path.read_text()
            match = re.fullmatch(
                rf"BEGIN_PART09_CHUNK_{index}\n([A-Za-z0-9+/=\n]+)\nEND_PART09_CHUNK_{index}\n?", envelope
            )
            require(match is not None, f"missing or truncated chunk {index}")
            chunk = base64.b64decode(match[1].replace("\n", ""), validate=True)
            require(len(chunk) == row["bytes"] and sha(chunk) == row["sha256"], f"chunk {index} checksum differs")
            pieces.append(chunk)
        data = b"".join(pieces)
        if archive_path.is_file():
            require(archive_path.stat().st_size == len(data) and archive_path.read_bytes() == data,
                    "chunk envelopes and archive file disagree")
    else:
        require(archive_path.stat().st_size == transfer["bytes"], "archive size differs")
        data = archive_path.read_bytes()
    require(len(data) == transfer["bytes"] and sha(data) == transfer["sha256"], "archive checksum differs")
    return data, transfer


def write_transport(destination, members, mode, chunk_bytes):
    data = archive_bytes(members, mode)
    transfer = {
        "schema_version": 1, "study_id": STUDY_ID, "mode": mode, "archive": ARCHIVE_NAME,
        "bytes": len(data), "sha256": sha(data), "members": len(members) + 1, "chunks": [],
    }
    with tempfile.TemporaryDirectory(prefix=".part09-export-", dir=destination.parent) as directory:
        temporary = Path(directory)
        for index, offset in enumerate(range(0, len(data), chunk_bytes), 1):
            block = data[offset:offset + chunk_bytes]
            name = f"chunk-{index:03d}.txt"
            chunk = base64.b64encode(block).decode()
            (temporary / name).write_text(f"BEGIN_PART09_CHUNK_{index}\n{chunk}\nEND_PART09_CHUNK_{index}\n")
            transfer["chunks"].append({"index": index, "file": name, "bytes": len(block), "sha256": sha(block)})
        (temporary / "TRANSFER.json").write_bytes(pack_json(transfer))
        transferred, verified = read_transfer(temporary)
        recovered, _ = open_payload(transferred, verified)
        require(recovered == members, "archive did not round-trip through its own chunk envelopes")
        (temporary / ARCHIVE_NAME).write_bytes(data)
        require(not destination.exists(), "existing export is immutable")
        temporary.rename(destination)
    return transfer


def export(args):
    require(not args.output.exists(), "existing export is immutable; choose a new directory")
    require(1000 <= args.chunk_bytes <= 24_000, "chunk size must be between 1000 and 24000")
    labels = TERMINAL_LABELS | set(args.include_terminal_label)
    full = collect_full(args.study, args.root, args.terminal, labels)
    for name, data in full.items():
        check_public(name, data)
    evaluation, forecast = check_evaluation(full)
    training = check_training(full, evaluation)
    summary = compact_summary(evaluation, forecast, training, full)
    members = full if args.mode == "full" else {name: raw for name, raw in full.items() if name.startswith("terminal/")}
    members["summary.json"] = pack_json(summary)
    check_terminals(members)
    check_compact(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    transfer = write_transport(args.output, members, args.mode, args.chunk_bytes)
    print(json.dumps({"status": "passed", "study_id": STUDY_ID, "mode": args.mode,
                      "archive_sha256": transfer["sha256"], "archive_bytes": transfer["bytes"],
                      "chunks": len(transfer["chunks"]), "payload_files": len(members),
                      "evaluation_sha256": summary["evaluation_sha256"], "forecast_sha256": summary["forecast_sha256"]}),
          flush=True)


def verify(args):
    data, transfer = read_transfer(args.transfer)
    members, manifest = open_payload(data, transfer)
    summary = verify_scientific_payload(members, transfer["mode"])
    report = {
        "status": "passed", "study_id": STUDY_ID, "mode": transfer["mode"],
        "archive_sha256": transfer["sha256"], "archive_bytes": transfer["bytes"],
        "payload_files": len(members), "portable_artifacts_verified": True,
        "independent_raw_evidence_checks": transfer["mode"] == "full",
        "evaluation_sha256": summary["evaluation_sha256"], "forecast_sha256": summary["forecast_sha256"],
        "training_manifest_sha256": summary["training_manifest_sha256"],
    }
    if not args.verify_only:
        target = args.output
        require(not target.exists(), "existing import is immutable; choose a new directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".part09-import-", dir=target.parent) as directory:
            staged = Path(directory)
            files = members | {"MANIFEST.json": manifest, "verification.json": pack_json(report)}
            for name, raw in files.items():
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            require(not target.exists(), "existing import is immutable")
            staged.rename(target)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("export")
    publish.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    publish.add_argument("--root", type=Path, default=Path("."))
    publish.add_argument("--terminal", type=Path, default=DEFAULT_TERMINAL)
    publish.add_argument("--include-terminal-label", action="append", default=[])
    publish.add_argument("--mode", choices=("authoring", "full"), default="full")
    publish.add_argument("--chunk-bytes", type=int, default=8000)
    publish.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--transfer", type=Path, required=True)
    target = check.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.command == "export":
        export(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
