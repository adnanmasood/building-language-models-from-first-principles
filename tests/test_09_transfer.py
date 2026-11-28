import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SPEC = importlib.util.spec_from_file_location("transfer_part09", TOOLS / "transfer_part09.py")
transfer = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(TOOLS))
try:
    SPEC.loader.exec_module(transfer)
finally:
    sys.path.pop(0)


pytestmark = pytest.mark.unit


def test_compact_transport_verifies_and_extracts_without_overwriting(tmp_path):
    import math

    rows = []
    for index, rung in enumerate(transfer.ladder_plan()):
        heldout = {}
        for name, (digest, documents, size, targets) in transfer.HOLDOUT_PINS.items():
            heldout[name] = {
                "source_sha256": digest, "documents": documents, "source_bytes": size, "targets": targets,
                "context": 1024, "stride": 512, "nll_nats": 3 * targets, "loss_nats_per_target": 3,
                "bpb": 3 * targets / (math.log(2) * size),
            }
        anchor = index == 5
        rows.append(rung.as_record() | {
            "run_id": f"synthetic-{index}",
            "source": "part08-retained" if anchor else "new-training", "reused": anchor,
            "checkpoint_sha256": transfer.ANCHOR_RECEIPT["sha256"] if anchor else "1" * 64,
            "heldout": heldout, "contiguous": {
                "documents_scored": 491, "documents_skipped": 479, "positions_1_based": [50, 500],
                "minimum_document_content_tokens": 600, "position_500_mean_nats": 4,
                "position_50_mean_nats": 5, "mean_late_minus_early_nats": -1,
            },
            "hellaswag": {"chance_accuracy": .25, "conditions": [
                {"shots": shots, "count": 128, "raw_correct": 32, "raw_accuracy": .25,
                 "character_normalized_correct": 32, "character_normalized_accuracy": .25,
                 "raw_delta_from_zero_shot": 0, "character_normalized_delta_from_zero_shot": 0,
                 "raw_paired_95_interval": [0, 0], "character_normalized_paired_95_interval": [0, 0]}
                for shots in (0, 1, 5)
            ]},
        })
    evaluation_lib = importlib.import_module("drm.part09_evaluation")
    summary = {
        "schema_version": 1, "study_id": transfer.STUDY_ID, "status": "measured_short_study_complete",
        "flagship_launched": False, "models": rows, "new_training_targets": sum(row["target_count"] for row in rows[:-1]),
        "hellaswag_panel": {"seed": 42, "shot_counts": [0, 1, 5], "query_indices": list(range(128)),
                           "demonstration_indices": list(range(128, 133))},
        "forecast": evaluation_lib.exploratory_forecast(rows) | {
            "evaluation_sha256": "2" * 64, "training_manifest_sha256": "2" * 64,
        },
        **dict.fromkeys(("evaluation_sha256", "forecast_sha256", "training_manifest_sha256"), "2" * 64),
    }
    members = {"summary.json": transfer.pack_json(summary)}
    terminal_index = []
    for stage in ["short-study-train", "short-study-score", "short-study-forecast"]:
        path = f"terminal/{stage}.md"
        members[path] = b"synthetic terminal receipt for testing"
        terminal_index.append({"stage": stage, "exit_code": 0, "excerpt": path,
                               "excerpt_sha256": transfer.sha(members[path]),
                               "original_output_sha256": "3" * 64, "original_output_bytes": 0})
    members["terminal/index.json"] = transfer.pack_json(terminal_index)
    folder = tmp_path / "transfer"
    transfer.write_transport(folder, members, "authoring", 1000)
    archive = folder / transfer.ARCHIVE_NAME
    archive.unlink()  # Exercise chunk-only retrieval like the Spark chat handoff.
    imported = tmp_path / "verified"
    args = SimpleNamespace(transfer=folder, output=imported, verify_only=True)
    transfer.verify(args)
    assert not imported.exists()
    args.verify_only = False
    transfer.verify(args)
    assert json.loads((imported / "summary.json").read_bytes()) == summary
    report = json.loads((imported / "verification.json").read_bytes())
    assert report["status"] == "passed" and not report["independent_raw_evidence_checks"]
    with pytest.raises(ValueError, match="existing import"):
        transfer.verify(args)
    chunk = folder / "chunk-001.txt"
    chunk.write_text(chunk.read_text().replace("BEGIN_PART09_CHUNK_1", "BEGIN_PART09_CHUNK_2"))
    with pytest.raises(ValueError, match="truncated chunk"):
        transfer.verify(args)


@pytest.mark.parametrize("name, kind", [("../outside", tarfile.REGTYPE), ("safe.txt", tarfile.SYMTYPE)])
def test_archive_rejects_traversal_and_links(name, kind):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as archive:
        entry = tarfile.TarInfo(name)
        entry.type = kind
        entry.linkname = "../outside"
        archive.addfile(entry)
    with pytest.raises(ValueError, match="unsafe or duplicate"):
        transfer.open_payload(buffer.getvalue(), {"members": 1})


def test_terminal_capture_preserves_receipt_and_scrubs_local_environment(tmp_path):
    label = "short-study-train"
    capture_id = "20261128T015948Z_short-study-train_012ab3"
    folder = tmp_path / capture_id
    folder.mkdir()
    raw = b"2026-11-28T01:59:48Z spark-abcd /work/part09/files 192.168.4.2\n"
    (folder / "output.log").write_bytes(raw)
    (folder / "capture.json").write_bytes(transfer.pack_json({
        "label": label, "part": 9, "capture_id": capture_id, "cwd": "/work/part09",
        "argv": ["/work/part09/.venv/bin/python", "tools/train_part09.py", "train", "--anchor-root", "../part08"],
        "exit_code": 0, "output_bytes": len(raw), "output_sha256": transfer.sha(raw),
    }))
    evidence = transfer.terminal_members(tmp_path, {label})
    text = evidence["terminal/01-short-study-train.md"]
    transfer.check_public("terminal/01-short-study-train.md", text)
    assert b'python tools/train_part09.py train --anchor-root "$PART08_ROOT"' in text
    assert b"$PROJECT_ROOT/files" in text
    assert transfer.sha(raw).encode() in text
