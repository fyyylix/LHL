"""Detect and crop possible tables from rendered PDF page images.

This module reads a converted case folder produced by ``pdf_converter.py``.
It looks at full page renders in ``page_images/``, searches for table-like
horizontal and vertical line structures, saves table crops into ``all_images/``,
and writes coordinates to ``all_images/table_coordinates.json``.

This file only detects and crops possible table regions. It does not read cell
values, run OCR, use AI, load models, or use PySide6.

Other Python code should import and call ``extract_tables_from_case``:

    from pathlib import Path
    from mp_cgh.extraction.table_extractor import extract_tables_from_case

    result = extract_tables_from_case(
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


@dataclass
class TableCandidate:
    """Store one detected table crop and its page coordinates."""

    table_id: str
    page_index: int
    page_number_display: int
    x: int
    y: int
    width: int
    height: int
    area: int
    normalized_bbox: dict[str, float]
    horizontal_line_count: int
    vertical_line_count: int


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


# Table detection


def detect_table_boxes(
    page_image: np.ndarray,
    page_index: int,
    page_number_display: int,
    min_area_frac: float,
    max_area_frac: float,
) -> list[TableCandidate]:
    """Detect possible table regions from one rendered page image."""
    page_height, page_width = page_image.shape[:2]
    min_area = int(page_width * page_height * min_area_frac)
    max_area = int(page_width * page_height * max_area_frac)

    horizontal_mask, vertical_mask = _build_table_line_masks(page_image)
    shaded_table_candidates = _detect_shaded_table_boxes(
        page_image=page_image,
        page_index=page_index,
        page_number_display=page_number_display,
        min_area=min_area,
        max_area=max_area,
    )
    table_mask = cv2.add(horizontal_mask, vertical_mask)

    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    table_mask = cv2.morphologyEx(table_mask, cv2.MORPH_CLOSE, connect_kernel, iterations=2)
    table_mask = cv2.dilate(table_mask, connect_kernel, iterations=1)

    contours, _ = cv2.findContours(
        table_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    table_candidates: list[TableCandidate] = shaded_table_candidates
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        horizontal_count = _count_horizontal_lines(horizontal_mask, x, y, width, height)
        vertical_count = _count_vertical_lines(vertical_mask, x, y, width, height)

        if not _is_reasonable_table_box(
            x=x,
            y=y,
            width=width,
            height=height,
            page_width=page_width,
            page_height=page_height,
            min_area=min_area,
            max_area=max_area,
            horizontal_line_count=horizontal_count,
            vertical_line_count=vertical_count,
        ):
            continue

        table_candidate = TableCandidate(
            table_id="",
            page_index=page_index,
            page_number_display=page_number_display,
            x=int(x),
            y=int(y),
            width=int(width),
            height=int(height),
            area=int(width * height),
            normalized_bbox={},
            horizontal_line_count=horizontal_count,
            vertical_line_count=vertical_count,
        )
        table_candidate.normalized_bbox = calculate_normalized_bbox(
            table_candidate,
            page_width,
            page_height,
        )
        table_candidates.append(table_candidate)

    return sorted(table_candidates, key=lambda item: (item.page_index, item.y, item.x))


def _detect_shaded_table_boxes(
    page_image: np.ndarray,
    page_index: int,
    page_number_display: int,
    min_area: int,
    max_area: int,
) -> list[TableCandidate]:
    """Detect table-like regions made from light gray shaded cells."""
    page_height, page_width = page_image.shape[:2]
    gray_image = cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)

    shaded_mask = cv2.inRange(gray_image, 120, 245)
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 9))
    shaded_mask = cv2.morphologyEx(shaded_mask, cv2.MORPH_CLOSE, connect_kernel, iterations=1)

    contours, _ = cv2.findContours(
        shaded_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    shaded_candidates: list[TableCandidate] = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)

        if not _is_reasonable_shaded_table_box(
            width=width,
            height=height,
            page_width=page_width,
            page_height=page_height,
            min_area=min_area,
            max_area=max_area,
        ):
            continue

        table_candidate = TableCandidate(
            table_id="",
            page_index=page_index,
            page_number_display=page_number_display,
            x=int(x),
            y=int(y),
            width=int(width),
            height=int(height),
            area=int(width * height),
            normalized_bbox={},
            horizontal_line_count=0,
            vertical_line_count=0,
        )
        table_candidate.normalized_bbox = calculate_normalized_bbox(
            table_candidate,
            page_width,
            page_height,
        )
        shaded_candidates.append(table_candidate)

    return shaded_candidates


def _is_reasonable_shaded_table_box(
    width: int,
    height: int,
    page_width: int,
    page_height: int,
    min_area: int,
    max_area: int,
) -> bool:
    """Return True when a shaded block is large enough to be a table."""
    area = width * height

    if area < min_area or area > max_area:
        return False

    if width < page_width * 0.20 or height < page_height * 0.04:
        return False

    if width > page_width * 0.98 and height > page_height * 0.98:
        return False

    return True


def _build_table_line_masks(page_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create masks that emphasize horizontal and vertical table lines."""
    page_height, page_width = page_image.shape[:2]
    gray_image = cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (3, 3), 0)

    binary_image = cv2.adaptiveThreshold(
        blurred_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    horizontal_kernel_width = max(20, page_width // 80)
    vertical_kernel_height = max(20, page_height // 80)
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (horizontal_kernel_width, 1),
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, vertical_kernel_height),
    )

    horizontal_mask = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_mask = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, vertical_kernel)

    return horizontal_mask, vertical_mask


def _is_reasonable_table_box(
    x: int,
    y: int,
    width: int,
    height: int,
    page_width: int,
    page_height: int,
    min_area: int,
    max_area: int,
    horizontal_line_count: int,
    vertical_line_count: int,
) -> bool:
    """Return True when a detected box looks like a possible table."""
    area = width * height

    if area < min_area or area > max_area:
        return False

    if width < page_width * 0.05 or height < page_height * 0.015:
        return False

    if width > page_width * 0.98 and height > page_height * 0.98:
        return False

    if horizontal_line_count >= 1 and vertical_line_count >= 1:
        return True

    if horizontal_line_count >= 2 and width >= page_width * 0.06:
        return True

    if vertical_line_count >= 2 and height >= page_height * 0.03:
        return True

    return False


def _count_horizontal_lines(
    horizontal_mask: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
) -> int:
    """Count likely horizontal lines inside a detected table box."""
    line_roi = horizontal_mask[y : y + height, x : x + width]
    contours, _ = cv2.findContours(line_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    line_count = 0
    for contour in contours:
        _, _, line_width, line_height = cv2.boundingRect(contour)
        if line_width >= width * 0.25 and line_height <= max(20, height * 0.25):
            line_count += 1

    return line_count


def _count_vertical_lines(
    vertical_mask: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
) -> int:
    """Count likely vertical lines inside a detected table box."""
    line_roi = vertical_mask[y : y + height, x : x + width]
    contours, _ = cv2.findContours(line_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    line_count = 0
    for contour in contours:
        _, _, line_width, line_height = cv2.boundingRect(contour)
        if line_height >= height * 0.25 and line_width <= max(20, width * 0.25):
            line_count += 1

    return line_count


def calculate_normalized_bbox(
    table_candidate: TableCandidate,
    page_width: int,
    page_height: int,
) -> dict[str, float]:
    """Calculate table box coordinates as fractions of the page size."""
    return {
        "x": round(table_candidate.x / page_width, 3),
        "y": round(table_candidate.y / page_height, 3),
        "width": round(table_candidate.width / page_width, 3),
        "height": round(table_candidate.height / page_height, 3),
    }


# Overlap removal


def calculate_iou(box_a: TableCandidate, box_b: TableCandidate) -> float:
    """Calculate intersection-over-union between two table boxes."""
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


def remove_overlapping_tables(
    table_candidates: list[TableCandidate],
    iou_threshold: float = 0.4,
) -> list[TableCandidate]:
    """Remove overlapping or nested table boxes while keeping larger boxes."""
    kept_tables: list[TableCandidate] = []
    tables_by_area = sorted(table_candidates, key=lambda item: item.area, reverse=True)

    for table_candidate in tables_by_area:
        should_skip = any(
            calculate_iou(table_candidate, kept_table) > iou_threshold
            or _contained_fraction(table_candidate, kept_table) > 0.80
            for kept_table in kept_tables
        )

        if not should_skip:
            kept_tables.append(table_candidate)

    return sorted(kept_tables, key=lambda item: (item.page_index, item.y, item.x))


def _contained_fraction(inner_box: TableCandidate, outer_box: TableCandidate) -> float:
    """Return how much of one box is inside another box."""
    inner_right = inner_box.x + inner_box.width
    inner_bottom = inner_box.y + inner_box.height
    outer_right = outer_box.x + outer_box.width
    outer_bottom = outer_box.y + outer_box.height

    intersection_left = max(inner_box.x, outer_box.x)
    intersection_top = max(inner_box.y, outer_box.y)
    intersection_right = min(inner_right, outer_right)
    intersection_bottom = min(inner_bottom, outer_bottom)

    intersection_width = max(0, intersection_right - intersection_left)
    intersection_height = max(0, intersection_bottom - intersection_top)
    intersection_area = intersection_width * intersection_height

    if inner_box.area <= 0:
        return 0.0

    return intersection_area / inner_box.area


# Crop and metadata output


def crop_table_image(
    page_image: np.ndarray,
    table_candidate: TableCandidate,
    output_path: Path,
) -> None:
    """Crop one table region from the page image and save it as PNG."""
    page_height, page_width = page_image.shape[:2]
    left = max(table_candidate.x, 0)
    top = max(table_candidate.y, 0)
    right = min(table_candidate.x + table_candidate.width, page_width)
    bottom = min(table_candidate.y + table_candidate.height, page_height)

    table_crop = page_image[top:bottom, left:right]
    if table_crop.size == 0:
        raise ValueError(f"Table crop is empty: {table_candidate.table_id}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved = cv2.imwrite(str(output_path), table_crop)

    if not saved:
        raise ValueError(f"Could not save table image: {output_path}")


def write_table_coordinates_json(output_path: Path, metadata: dict) -> None:
    """Write table crop coordinates to all_images/table_coordinates.json."""
    output_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def clear_existing_table_output(all_images_dir: Path) -> None:
    """Remove old table output before writing a fresh result."""
    for image_path in all_images_dir.glob("table_*.png"):
        image_path.unlink()

    coordinates_path = all_images_dir / "table_coordinates.json"
    if coordinates_path.exists():
        coordinates_path.unlink()


def _table_to_dict(table_candidate: TableCandidate, image_file: str) -> dict[str, Any]:
    """Convert one table candidate into the table_coordinates.json shape."""
    return {
        "table_id": table_candidate.table_id,
        "image_file": image_file,
        "page_index": table_candidate.page_index,
        "page_number_display": table_candidate.page_number_display,
        "bbox": {
            "x": table_candidate.x,
            "y": table_candidate.y,
            "width": table_candidate.width,
            "height": table_candidate.height,
        },
        "normalized_bbox": table_candidate.normalized_bbox,
        "area": table_candidate.area,
        "line_counts": {
            "horizontal": table_candidate.horizontal_line_count,
            "vertical": table_candidate.vertical_line_count,
        },
    }


def _build_table_metadata(
    case_id: str,
    table_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the full table_coordinates.json metadata dictionary."""
    return {
        "case_id": case_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "page_images",
        "table_count": len(table_records),
        "tables": table_records,
        "detection_method": {
            "description": "OpenCV horizontal and vertical line detection",
            "output_folder": "all_images",
            "output_json": "all_images/table_coordinates.json",
        },
    }


def _validate_detection_settings(
    min_area_frac: float,
    max_area_frac: float,
    iou_threshold: float,
) -> None:
    """Check that table detection settings are in useful numeric ranges."""
    if min_area_frac <= 0:
        raise ValueError("min_area_frac must be greater than 0")

    if max_area_frac <= min_area_frac or max_area_frac > 1:
        raise ValueError("max_area_frac must be greater than min_area_frac and <= 1")

    if iou_threshold < 0 or iou_threshold > 1:
        raise ValueError("iou_threshold must be between 0 and 1")


# Main extraction function


def extract_tables_from_case(
    case_dir: Path,
    min_area_frac: float = 0.001,
    max_area_frac: float = 0.80,
    iou_threshold: float = 0.4,
) -> dict:
    """Detect table crops from a converted case folder and save metadata."""
    _validate_detection_settings(min_area_frac, max_area_frac, iou_threshold)

    case_output_dir = validate_case_folder(case_dir)
    page_images_dir = case_output_dir / "page_images"
    all_images_dir = case_output_dir / "all_images"
    all_images_dir.mkdir(parents=True, exist_ok=True)
    clear_existing_table_output(all_images_dir)

    table_records: list[dict[str, Any]] = []
    table_number = 0

    page_image_paths = get_sorted_page_images(page_images_dir)
    for fallback_page_index, page_image_path in enumerate(page_image_paths):
        page_index = _page_index_from_path(page_image_path, fallback_page_index)
        page_number_display = page_index + 1
        page_image = load_page_image(page_image_path)

        detected_tables = detect_table_boxes(
            page_image=page_image,
            page_index=page_index,
            page_number_display=page_number_display,
            min_area_frac=min_area_frac,
            max_area_frac=max_area_frac,
        )
        filtered_tables = remove_overlapping_tables(
            detected_tables,
            iou_threshold=iou_threshold,
        )

        for table_candidate in filtered_tables:
            table_candidate.table_id = f"table_{table_number:03d}"
            image_file = f"all_images/{table_candidate.table_id}.png"
            crop_output_path = case_output_dir / image_file

            crop_table_image(page_image, table_candidate, crop_output_path)
            table_records.append(_table_to_dict(table_candidate, image_file))
            table_number += 1

    table_metadata = _build_table_metadata(
        case_id=case_output_dir.name,
        table_records=table_records,
    )
    write_table_coordinates_json(
        output_path=all_images_dir / "table_coordinates.json",
        metadata=table_metadata,
    )

    return table_metadata


# Optional manual test


# Local manual testing only:
# Uncomment this block only when running this file directly from the editor.
# Other modules should import extract_tables_from_case instead.
#
if __name__ == "__main__":
    test_result = extract_tables_from_case(
        case_dir=Path(
            r"C:\Users\weibo\MP_CGH\MP_CGH\data\results"
            r"\2026 05 06 173825\spiro_alt_unlocked"
        )
    )
    print(json.dumps(test_result, indent=2, ensure_ascii=False))
