"""Persistent registry of generated reports, grouped by batch (pure, no Qt).

Each finalized case writes a sidecar ``report_record.json`` next to its outputs. The
Reports page scans these to show the user's real generated reports -- no mock data, and
the list survives app restarts. Sidecars (one per case) avoid shared-file write races
between the upload auto-finalize worker and the review worker.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
RECORD_NAME = "report_record.json"


def overall_result_text(case_result: dict) -> str:
    """Short human summary of a case: truncation result + clinical pattern."""
    outputs = case_result.get("outputs") or {}
    prediction = outputs.get("fvl_prediction") or {}
    labels = prediction.get("labels") or []

    truncation = "Truncation not evaluated"
    if len(labels) >= 2:
        exp, insp = bool(labels[0] >= 0.5), bool(labels[1] >= 0.5)
        if exp and insp:
            truncation = "Expiratory + inspiratory truncation"
        elif exp:
            truncation = "Expiratory truncation"
        elif insp:
            truncation = "Inspiratory truncation"
        else:
            truncation = "No truncation"

    classification = case_result.get("classification") or {}
    pattern = classification.get("pre_pattern")
    if pattern:
        severity = classification.get("pre_severity", "")
        pattern_text = f"{pattern}" + (f" ({severity})" if severity else "")
        return f"{truncation} - {pattern_text}"
    return truncation


def record_report(case_result: dict, batch_id: str, batch_name: str) -> Path | None:
    """Write a per-case report record sidecar; returns its path (or None on failure)."""
    outputs = case_result.get("outputs") or {}
    case_id = str(case_result.get("case_id") or "case")

    case_dir = outputs.get("case_dir")
    target_dir = Path(case_dir) if case_dir else RESULTS_DIR / batch_id / case_id
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    classification = case_result.get("classification") or {}
    record = {
        "batch_id": batch_id,
        "batch_name": batch_name,
        "case_id": case_id,
        "source_pdf": case_result.get("source_pdf", ""),
        "status": case_result.get("status", ""),
        "report_pdf": outputs.get("report_pdf"),
        "overall_result": overall_result_text(case_result),
        "pre_pattern": classification.get("pre_pattern"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    record_path = target_dir / RECORD_NAME
    try:
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    except OSError:
        return None
    return record_path


def load_reports_grouped() -> list[dict[str, Any]]:
    """Return batches (newest first), each with its case report records (newest first)."""
    if not RESULTS_DIR.exists():
        return []

    batches: dict[str, dict[str, Any]] = {}
    for record_path in RESULTS_DIR.glob(f"*/*/{RECORD_NAME}"):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        batch_id = str(record.get("batch_id") or record_path.parents[1].name)
        batch = batches.setdefault(
            batch_id,
            {
                "batch_id": batch_id,
                "batch_name": record.get("batch_name") or batch_id,
                "created_at": record.get("created_at", ""),
                "cases": [],
            },
        )
        batch["cases"].append(record)
        # Track the most recent case timestamp as the batch time.
        if str(record.get("created_at", "")) > str(batch["created_at"]):
            batch["created_at"] = record.get("created_at", "")

    grouped = list(batches.values())
    for batch in grouped:
        batch["cases"].sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
    grouped.sort(key=lambda b: str(b.get("created_at", "")), reverse=True)
    return grouped
