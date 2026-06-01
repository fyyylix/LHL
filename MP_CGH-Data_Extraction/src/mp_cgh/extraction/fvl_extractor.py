"""Detect and crop possible image regions from rendered PDF pages.

This module reads a converted case folder produced by ``pdf_converter.py``.
It looks at full page renders in ``page_images/``, detects possible graph,
table, or image regions using OpenCV, saves crops into ``all_images/``, and
writes crop coordinates to ``all_images/coordinates.json``.

This file does not decide which crop is the flow-volume loop. It does not run
AI, OCR, table value extraction, PySide6 UI code, or model loading.

Other Python code should import and call ``extract_candidates_from_case``:

    from pathlib import Path
    from mp_cgh.extraction.fvl_extractor import extract_candidates_from_case

    result = extract_candidates_from_case(
        case_dir=Path("data/results/2026 05 06 151115/DEID_Case_22")
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


X_TIE_FRACTION = 0.01
Y_TIE_FRACTION = 0.01
WIDTH_TIE_FRACTION = 0.015
HEIGHT_TIE_FRACTION = 0.015


@dataclass
class GraphCandidate:
    """Store one detected candidate crop and its page coordinates."""

    candidate_id: str
    page_index: int
    page_number_display: int
    x: int
    y: int
    width: int
    height: int
    area: int
    normalized_bbox: dict[str, float]
    ranks: dict[str, int]


# Path helpers


def validate_case_folder(case_dir: Path) -> Path:
    """Return a resolved case folder after checking that page_images exists."""
    resolved_case_dir = case_dir.expanduser().resolve()
    page_images_dir = resolved_case_dir / "page_images"

    if not resolved_case_dir.exists():
        raise FileNotFoundError(f"Case folder does not exist: {resolved_case_dir}")

    if not resolved_case_dir.is_dir():
        raise ValueError(f"Case path is not a folder: {resolved_case_dir}")

    if not page_images_dir.exists() or not page_images_dir.is_dir():
        raise FileNotFoundError(f"Missing page_images folder: {page_images_dir}")

    return resolved_case_dir


def get_sorted_page_images(page_images_dir: Path) -> list[Path]:
    """Return page image paths sorted by page number when filenames are numeric."""
    page_image_paths = list(page_images_dir.glob("*.png"))

    if not page_image_paths:
        raise FileNotFoundError(f"No PNG page images found in: {page_images_dir}")

    return sorted(page_image_paths, key=_page_sort_key)


def _page_sort_key(image_path: Path) -> tuple[int, int | str]:
    """Sort numeric page filenames before non-numeric filenames."""
    if image_path.stem.isdigit():
        return (0, int(image_path.stem))

    return (1, image_path.name)


def _page_index_from_path(image_path: Path, fallback_index: int) -> int:
    """Return the numeric page index from the filename, or a fallback index."""
    if image_path.stem.isdigit():
        return int(image_path.stem)

    return fallback_index


# Image loading


def load_page_image(image_path: Path) -> np.ndarray:
    """Load one page image from disk using OpenCV."""
    page_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if page_image is None:
        raise ValueError(f"Could not load page image: {image_path}")

    return page_image


# Candidate detection


def detect_candidate_boxes(
    page_image: np.ndarray,
    page_index: int,
    page_number_display: int,
    min_area_frac: float,
    max_area_frac: float,
) -> list[GraphCandidate]:
    """Detect possible graph, table, or image regions from one page image."""
    page_height, page_width = page_image.shape[:2]
    min_area = int(page_width * page_height * min_area_frac)
    max_area = int(page_width * page_height * max_area_frac)

    gray_image = cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    edge_image = cv2.Canny(blurred_image, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed_edges = cv2.morphologyEx(edge_image, cv2.MORPH_CLOSE, kernel, iterations=2)
    dilated_edges = cv2.dilate(closed_edges, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated_edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates: list[GraphCandidate] = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)

        if not _is_reasonable_box(
            x=x,
            y=y,
            width=width,
            height=height,
            page_width=page_width,
            page_height=page_height,
            min_area=min_area,
            max_area=max_area,
        ):
            continue

        candidate = GraphCandidate(
            candidate_id="",
            page_index=page_index,
            page_number_display=page_number_display,
            x=int(x),
            y=int(y),
            width=int(width),
            height=int(height),
            area=int(width * height),
            normalized_bbox={},
            ranks={},
        )
        candidate.normalized_bbox = calculate_normalized_bbox(
            candidate,
            page_width,
            page_height,
        )
        candidates.append(candidate)

    return sorted(candidates, key=lambda item: (item.y, item.x, -item.area))


def _is_reasonable_box(
    x: int,
    y: int,
    width: int,
    height: int,
    page_width: int,
    page_height: int,
    min_area: int,
    max_area: int,
) -> bool:
    """Return True when a contour box is large enough and not page-sized."""
    area = width * height

    if area < min_area or area > max_area:
        return False

    if width < page_width * 0.05 or height < page_height * 0.03:
        return False

    if width > page_width * 0.98 and height > page_height * 0.98:
        return False

    aspect_ratio = width / height if height else 0
    if aspect_ratio < 0.08 or aspect_ratio > 20:
        return False

    if x < 0 or y < 0:
        return False

    return True


def calculate_normalized_bbox(
    candidate: GraphCandidate,
    page_width: int,
    page_height: int,
) -> dict[str, float]:
    """Calculate candidate box coordinates as fractions of the page size."""
    return {
        "x": round(candidate.x / page_width, 3),
        "y": round(candidate.y / page_height, 3),
        "width": round(candidate.width / page_width, 3),
        "height": round(candidate.height / page_height, 3),
    }


# Overlap removal


def calculate_iou(box_a: GraphCandidate, box_b: GraphCandidate) -> float:
    """Calculate intersection-over-union between two candidate boxes."""
    a_right = box_a.x + box_a.width
    a_bottom = box_a.y + box_a.height
    b_right = box_b.x + box_b.width
    b_bottom = box_b.y + box_b.height

    intersection_left = max(box_a.x, box_b.x)
    intersection_top = max(box_a.y, box_b.y)
    intersection_right = min(a_right, b_right)
    intersection_bottom = min(a_bottom, b_bottom)

    intersection_width = max(0, intersection_right - intersection_left)
    intersection_height = max(0, intersection_bottom - intersection_top)
    intersection_area = intersection_width * intersection_height

    union_area = box_a.area + box_b.area - intersection_area
    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def remove_overlapping_candidates(
    candidates: list[GraphCandidate],
    iou_threshold: float = 0.5,
) -> list[GraphCandidate]:
    """Remove heavily overlapping boxes while keeping larger useful boxes."""
    kept_candidates: list[GraphCandidate] = []
    candidates_by_area = sorted(candidates, key=lambda item: item.area, reverse=True)

    for candidate in candidates_by_area:
        overlaps_existing = any(
            calculate_iou(candidate, kept_candidate) > iou_threshold
            for kept_candidate in kept_candidates
        )

        if not overlaps_existing:
            kept_candidates.append(candidate)

    return sorted(kept_candidates, key=lambda item: (item.page_index, item.y, item.x))


# Ranking helpers


def assign_competition_rank(
    candidates: list[GraphCandidate],
    field: str,
    rank_name: str,
    ascending: bool,
    tolerance: float,
) -> None:
    """Assign competition ranks to candidates using one numeric field."""
    if not candidates:
        return

    sorted_candidates = sorted(
        candidates,
        key=lambda candidate: getattr(candidate, field),
        reverse=not ascending,
    )

    current_rank = 0
    group_value = float(getattr(sorted_candidates[0], field))

    for sorted_index, candidate in enumerate(sorted_candidates):
        candidate_value = float(getattr(candidate, field))

        if abs(candidate_value - group_value) > tolerance:
            current_rank = sorted_index
            group_value = candidate_value

        candidate.ranks[rank_name] = current_rank


def rank_candidates_for_page(
    candidates: list[GraphCandidate],
    page_width: int,
    page_height: int,
) -> list[GraphCandidate]:
    """Assign position and size ranks to candidates on the same page."""
    assign_competition_rank(
        candidates,
        field="y",
        rank_name="top_to_bottom_rank",
        ascending=True,
        tolerance=page_height * Y_TIE_FRACTION,
    )
    assign_competition_rank(
        candidates,
        field="x",
        rank_name="left_to_right_rank",
        ascending=True,
        tolerance=page_width * X_TIE_FRACTION,
    )
    assign_competition_rank(
        candidates,
        field="width",
        rank_name="width_rank",
        ascending=True,
        tolerance=page_width * WIDTH_TIE_FRACTION,
    )
    assign_competition_rank(
        candidates,
        field="height",
        rank_name="height_rank",
        ascending=False,
        tolerance=page_height * HEIGHT_TIE_FRACTION,
    )

    return sorted(candidates, key=lambda item: (item.y, item.x, -item.area))


# Crop and metadata output


def crop_candidate_image(
    page_image: np.ndarray,
    candidate: GraphCandidate,
    output_path: Path,
) -> None:
    """Crop one candidate region from the page image and save it as PNG."""
    page_height, page_width = page_image.shape[:2]
    left = max(candidate.x, 0)
    top = max(candidate.y, 0)
    right = min(candidate.x + candidate.width, page_width)
    bottom = min(candidate.y + candidate.height, page_height)

    candidate_crop = page_image[top:bottom, left:right]
    if candidate_crop.size == 0:
        raise ValueError(f"Candidate crop is empty: {candidate.candidate_id}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved = cv2.imwrite(str(output_path), candidate_crop)

    if not saved:
        raise ValueError(f"Could not save candidate image: {output_path}")


def write_coordinates_json(output_path: Path, metadata: dict) -> None:
    """Write candidate crop coordinates to all_images/coordinates.json."""
    output_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def clear_existing_candidate_output(all_images_dir: Path) -> None:
    """Remove old FVL candidate output before writing a fresh result."""
    for image_path in all_images_dir.glob("candidate_*.png"):
        image_path.unlink()

    coordinates_path = all_images_dir / "coordinates.json"
    if coordinates_path.exists():
        coordinates_path.unlink()


def _candidate_to_dict(candidate: GraphCandidate, image_file: str) -> dict[str, Any]:
    """Convert one candidate object into the coordinates.json shape."""
    return {
        "candidate_id": candidate.candidate_id,
        "image_file": image_file,
        "page_index": candidate.page_index,
        "page_number_display": candidate.page_number_display,
        "bbox": {
            "x": candidate.x,
            "y": candidate.y,
            "width": candidate.width,
            "height": candidate.height,
        },
        "normalized_bbox": candidate.normalized_bbox,
        "area": candidate.area,
        "ranks": candidate.ranks,
    }


def _build_coordinates_metadata(
    case_id: str,
    candidate_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the full coordinates.json metadata dictionary."""
    return {
        "case_id": case_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "page_images",
        "candidate_count": len(candidate_records),
        "candidates": candidate_records,
        "ranking_direction": {
            "top_to_bottom_rank": "ascending_y",
            "left_to_right_rank": "ascending_x",
            "width_rank": "ascending_width_smallest_is_0",
            "height_rank": "descending_height_largest_is_0",
        },
        "tie_tolerance": {
            "x_fraction_of_page_width": X_TIE_FRACTION,
            "y_fraction_of_page_height": Y_TIE_FRACTION,
            "width_fraction_of_page_width": WIDTH_TIE_FRACTION,
            "height_fraction_of_page_height": HEIGHT_TIE_FRACTION,
        },
    }


def _validate_detection_settings(
    min_area_frac: float,
    max_area_frac: float,
    iou_threshold: float,
) -> None:
    """Check that detection settings are in useful numeric ranges."""
    if min_area_frac <= 0:
        raise ValueError("min_area_frac must be greater than 0")

    if max_area_frac <= min_area_frac or max_area_frac > 1:
        raise ValueError("max_area_frac must be greater than min_area_frac and <= 1")

    if iou_threshold < 0 or iou_threshold > 1:
        raise ValueError("iou_threshold must be between 0 and 1")


# Main extraction function


def extract_candidates_from_case(
    case_dir: Path,
    min_area_frac: float = 0.005,
    max_area_frac: float = 0.80,
    iou_threshold: float = 0.5,
) -> dict:
    """Detect candidate crops from a converted case folder and save metadata."""
    _validate_detection_settings(min_area_frac, max_area_frac, iou_threshold)

    case_output_dir = validate_case_folder(case_dir)
    page_images_dir = case_output_dir / "page_images"
    all_images_dir = case_output_dir / "all_images"
    all_images_dir.mkdir(parents=True, exist_ok=True)
    clear_existing_candidate_output(all_images_dir)

    candidate_records: list[dict[str, Any]] = []
    candidate_number = 0

    page_image_paths = get_sorted_page_images(page_images_dir)
    for fallback_page_index, page_image_path in enumerate(page_image_paths):
        page_index = _page_index_from_path(page_image_path, fallback_page_index)
        page_number_display = page_index + 1
        page_image = load_page_image(page_image_path)
        page_height, page_width = page_image.shape[:2]

        detected_candidates = detect_candidate_boxes(
            page_image=page_image,
            page_index=page_index,
            page_number_display=page_number_display,
            min_area_frac=min_area_frac,
            max_area_frac=max_area_frac,
        )
        filtered_candidates = remove_overlapping_candidates(
            detected_candidates,
            iou_threshold=iou_threshold,
        )
        ranked_candidates = rank_candidates_for_page(
            filtered_candidates,
            page_width=page_width,
            page_height=page_height,
        )

        for candidate in ranked_candidates:
            candidate.candidate_id = f"candidate_{candidate_number:03d}"
            image_file = f"all_images/{candidate.candidate_id}.png"
            crop_output_path = case_output_dir / image_file

            crop_candidate_image(page_image, candidate, crop_output_path)
            candidate_records.append(_candidate_to_dict(candidate, image_file))
            candidate_number += 1

    coordinates_metadata = _build_coordinates_metadata(
        case_id=case_output_dir.name,
        candidate_records=candidate_records,
    )
    write_coordinates_json(
        output_path=all_images_dir / "coordinates.json",
        metadata=coordinates_metadata,
    )

    return coordinates_metadata


# Optional manual test


# Local manual testing only:
# Uncomment this block only when running this file directly from the editor.
# Other modules should import extract_candidates_from_case instead.
#
if __name__ == "__main__":
    test_result = extract_candidates_from_case(
        case_dir=Path(
            r"C:\Users\weibo\MP_CGH\MP_CGH\data\results"
            r"\2026 05 06 173825\spiro_alt_unlocked"
        )
    )
    print(json.dumps(test_result, indent=2, ensure_ascii=False))