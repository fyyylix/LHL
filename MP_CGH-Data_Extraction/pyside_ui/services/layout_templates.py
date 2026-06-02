"""Layout template store + position matcher for the crop-review workflow.

A *layout template* records where the correct flow-volume-loop (FVL) and table crops sit
on a given report format, as normalized bounding boxes. Once saved, a future case whose
detected candidate crops overlap those boxes (IoU >= threshold) can reuse the selection
directly -- skipping both the candidate-selector model and manual review.

Pure module (no Qt). Templates live in ``data/layouts/<name>.json``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAYOUTS_DIR = PROJECT_ROOT / "data" / "layouts"

# Minimum intersection-over-union for a detected candidate to count as matching a
# template's saved region. Tunable per report-format variability.
DEFAULT_IOU_THRESHOLD = 0.5

BBox = dict[str, float]


def _safe_name(raw: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip())
    return clean.strip("._-")[:80] or "template"


def iou(box_a: BBox | None, box_b: BBox | None) -> float:
    """Intersection-over-union of two normalized bboxes ({x, y, width, height})."""
    if not box_a or not box_b:
        return 0.0
    ax1, ay1 = float(box_a["x"]), float(box_a["y"])
    ax2, ay2 = ax1 + float(box_a["width"]), ay1 + float(box_a["height"])
    bx1, by1 = float(box_b["x"]), float(box_b["y"])
    bx2, by2 = bx1 + float(box_b["width"]), by1 + float(box_b["height"])

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_candidate(
    candidates: list[dict[str, Any]],
    template_bbox: BBox | None,
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any] | None:
    """Return the candidate whose normalized_bbox best matches ``template_bbox``."""
    best: dict[str, Any] | None = None
    best_iou = threshold
    for candidate in candidates:
        score = iou(candidate.get("normalized_bbox"), template_bbox)
        if score >= best_iou:
            best_iou = score
            best = candidate
    return best


def save_template(
    name: str,
    page_index: int | None,
    fvl_bbox_norm: BBox,
    table_bbox_norm: BBox | None,
    source_case: str = "",
) -> Path:
    """Persist a layout template and return its path."""
    LAYOUTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_name(name)
    template = {
        "name": safe_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "page_index": page_index,
        "fvl_bbox_norm": fvl_bbox_norm,
        "table_bbox_norm": table_bbox_norm,
        "source_case": source_case,
    }
    path = LAYOUTS_DIR / f"{safe_name}.json"
    path.write_text(json.dumps(template, indent=2), encoding="utf-8")
    return path


def load_templates() -> list[dict[str, Any]]:
    """Load all saved layout templates (newest first)."""
    if not LAYOUTS_DIR.exists():
        return []
    templates = []
    for path in LAYOUTS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        data["_path"] = str(path)
        templates.append(data)
    templates.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return templates


def get_template(name: str) -> dict[str, Any] | None:
    """Return a saved template by name (case-insensitive), or None."""
    target = _safe_name(name)
    for template in load_templates():
        if _safe_name(str(template.get("name", ""))) == target:
            return template
    return None


def apply_template(
    template: dict[str, Any] | None,
    candidate_pool: list[dict[str, Any]],
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any] | None:
    """Match one named template's FVL/table boxes to a case's candidate pool.

    Returns ``{"template", "fvl_candidate", "table_candidate"}`` when the FVL region (and the
    table region, if the template stores one) matches a detected crop, else None.
    """
    if not template:
        return None
    fvl_candidate = match_candidate(
        candidate_pool, template.get("fvl_bbox_norm"), threshold
    )
    if fvl_candidate is None:
        return None

    table_candidate = None
    table_bbox = template.get("table_bbox_norm")
    if table_bbox:
        table_candidate = match_candidate(candidate_pool, table_bbox, threshold)
        if table_candidate is None:
            return None

    return {
        "template": template,
        "fvl_candidate": fvl_candidate,
        "table_candidate": table_candidate,
    }


def best_template_for_case(
    table_candidates: list[dict[str, Any]],
    fvl_candidates: list[dict[str, Any]],
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any] | None:
    """Find a saved template whose FVL (and table, when present) regions both match.

    Returns ``{"template", "fvl_candidate", "table_candidate"}`` or ``None``. A template
    matches when its FVL box overlaps some detected FVL candidate; if the template also
    stores a table box, a matching table candidate is required too.
    """
    for template in load_templates():
        fvl_candidate = match_candidate(
            fvl_candidates, template.get("fvl_bbox_norm"), threshold
        )
        if fvl_candidate is None:
            continue

        table_bbox = template.get("table_bbox_norm")
        table_candidate = None
        if table_bbox:
            table_candidate = match_candidate(table_candidates, table_bbox, threshold)
            if table_candidate is None:
                continue

        return {
            "template": template,
            "fvl_candidate": fvl_candidate,
            "table_candidate": table_candidate,
        }
    return None
