"""Production table-value OCR for one selected spirometry table image.

This is the cell-grid OCR pipeline (``method_1_cell_grid_ocr``): detect the table
grid, crop every cell, OCR each crop, and write artifacts that make wrong cells easy
to audit. It is the single, proven extraction method (measured at ~92% accuracy
against the ground-truth set) and the clean public entry point for the rest of the
app is :func:`extract_table_values`.

The research/batch harness around this method (selection modes, coordinate matching,
batch index CSV, CLI) lives in ``table_extraction_experiments.py``, which imports the
core from here so both paths run identical code.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError:  # pragma: no cover - handled at runtime
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - handled at runtime
    np = None


METHOD_1 = "method_1_cell_grid_ocr"
LOW_CONFIDENCE_THRESHOLD = 0.60

# Maximum relative magnitude difference allowed when comparing two OCR readings
# that agree on magnitude but disagree on sign.  If |abs(a) - abs(b)| / abs(b)
# is within this tolerance we treat the values as "same number, sign only differs"
# and apply sign correction.  15% handles minor decimal OCR noise (e.g. -2.35
# vs -2.31) without being loose enough to conflate genuinely different readings.
_SIGN_MAGNITUDE_TOLERANCE = 0.15

COMMON_ROW_SPECS = [
    {
        "canonical": "FVC",
        "display": "FVC",
        # "FYC"/"FVG"/"FYG" are common OCR misreads of FVC (V->Y, C->G).
        "aliases": ["FVC", "FYC", "FVG", "FYG"],
    },
    {
        "canonical": "FEV1",
        "display": "FEV1",
        "aliases": ["FEV1", "FEVI", "FEV|"],
    },
    {
        "canonical": "FEV1_FVC",
        "display": "FEV1/FVC",
        "aliases": ["FEV1/FVC", "FEVI/FVC", "FEV1IFVC", "FEV1-FVC"],
    },
    {
        "canonical": "VC",
        "display": "VC",
        "aliases": ["VC"],
    },
    {
        "canonical": "FEV1_VC",
        "display": "FEV1/VC",
        "aliases": ["FEV1/VC", "FEVI/VC", "FEV1IVC", "FEV1-VC"],
    },
    {
        "canonical": "FEF25_75",
        "display": "FEF25-75%",
        "aliases": ["FEF25-75%", "FEF25-75", "FEF2575%", "FEF25/75%"],
    },
    {
        "canonical": "PEF",
        "display": "PEF",
        "aliases": ["PEF"],
    },
    {
        "canonical": "MVV",
        "display": "MVV",
        "aliases": ["MVV"],
    },
    {
        "canonical": "GRADE_FVC_N",
        "display": "Grade FVC N",
        "aliases": ["Grade FVC N", "Grade FVC", "G FVC N"],
    },
    {
        "canonical": "GRADE_FEV1_N",
        "display": "Grade FEV1 N",
        "aliases": ["Grade FEV1 N", "Grade FEVI N", "Grade FEV1", "G FEV1 N"],
    },
    {
        "canonical": "FET",
        "display": "FET",
        "aliases": ["FET"],
    },
    {
        "canonical": "FIVC",
        "display": "FIVC",
        "aliases": ["FIVC", "F1VC"],
    },
    {
        "canonical": "BEV",
        "display": "BEV",
        "aliases": ["BEV"],
    },
]

ROW_DISPLAY_BY_CANONICAL = {
    str(row_spec["canonical"]): str(row_spec["display"])
    for row_spec in COMMON_ROW_SPECS
}

IMPORTANT_CANONICAL_KEYS = [
    "FVC_PRE_Z_SCORE",
    "FEV1_PRE_Z_SCORE",
    "FEV1_FVC_PRE_Z_SCORE",
    "FVC_POST_Z_SCORE",
    "FEV1_POST_Z_SCORE",
    "FEV1_FVC_POST_Z_SCORE",
    "FVC_POST_PERCENT_CHANGE",
    "FEV1_POST_PERCENT_CHANGE",
]

IMPORTANT_VALUE_SPECS = {
    "FVC_PRE_Z_SCORE": {
        "row": "FVC",
        "column": "PRE_Z_SCORE",
        "phase": "PRE",
        "metric": "Z_SCORE",
        "decimals": 2,
    },
    "FEV1_PRE_Z_SCORE": {
        "row": "FEV1",
        "column": "PRE_Z_SCORE",
        "phase": "PRE",
        "metric": "Z_SCORE",
        "decimals": 2,
    },
    "FEV1_FVC_PRE_Z_SCORE": {
        "row": "FEV1_FVC",
        "column": "PRE_Z_SCORE",
        "phase": "PRE",
        "metric": "Z_SCORE",
        "decimals": 2,
    },
    "FVC_POST_Z_SCORE": {
        "row": "FVC",
        "column": "POST_Z_SCORE",
        "phase": "POST",
        "metric": "Z_SCORE",
        "decimals": 2,
    },
    "FEV1_POST_Z_SCORE": {
        "row": "FEV1",
        "column": "POST_Z_SCORE",
        "phase": "POST",
        "metric": "Z_SCORE",
        "decimals": 2,
    },
    "FEV1_FVC_POST_Z_SCORE": {
        "row": "FEV1_FVC",
        "column": "POST_Z_SCORE",
        "phase": "POST",
        "metric": "Z_SCORE",
        "decimals": 2,
    },
    "FVC_POST_PERCENT_CHANGE": {
        "row": "FVC",
        "column": "POST_PERCENT_CHANGE",
        "phase": "POST",
        "metric": "PERCENT_CHANGE",
        "decimals": 1,
    },
    "FEV1_POST_PERCENT_CHANGE": {
        "row": "FEV1",
        "column": "POST_PERCENT_CHANGE",
        "phase": "POST",
        "metric": "PERCENT_CHANGE",
        "decimals": 1,
    },
}

TESSERACT_CANDIDATE_PATHS = [
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
]

CELL_DETAILS_FIELDS = [
    "row_index",
    "column_index",
    "row_label",
    "canonical_row",
    "column_header",
    "column_label",
    "canonical_key",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "crop_path",
    "binary_crop_path",
    "ocr_text",
    "ocr_source",
    "crop_ocr_source",
    "crop_ocr_text",
    "crop_ocr_confidence",
    "table_ocr_text",
    "table_ocr_confidence",
    "parsed_value",
    "confidence",
    "status",
]


@dataclass
class BBox:
    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class CellResult:
    row_index: int
    column_index: int
    bbox: BBox
    crop_image: Any
    crop_path: Path | None
    binary_crop_path: Path | None
    text: str
    confidence: float | None
    parsed_value: float | None
    ocr_source: str
    crop_text: str
    crop_confidence: float | None
    crop_source: str
    crop_candidates: list[dict[str, Any]]
    table_text: str
    table_confidence: float | None
    crop_tokens: list[dict[str, Any]]
    table_tokens: list[dict[str, Any]]


@dataclass(frozen=True)
class SelectedTableImage:
    table_image_path: Path
    case_dir: Path
    table_id: str
    selection_source: str
    selection_score: float | None
    coordinate_record: dict[str, Any] | None


def validate_case_folder(case_dir: Path) -> Path:
    """Return a resolved case folder after checking that it exists."""
    resolved_case_dir = _resolve_existing_local_path(case_dir)
    if not resolved_case_dir.exists():
        raise FileNotFoundError(f"Case folder does not exist: {resolved_case_dir}")
    if not resolved_case_dir.is_dir():
        raise ValueError(f"Case path is not a folder: {resolved_case_dir}")
    return resolved_case_dir


def validate_table_image_path(table_image_path: Path) -> Path:
    """Return a resolved table image path after checking that it exists."""
    resolved_table_image_path = _resolve_existing_local_path(table_image_path)
    if not resolved_table_image_path.exists():
        raise FileNotFoundError(f"Table image does not exist: {resolved_table_image_path}")
    if not resolved_table_image_path.is_file():
        raise ValueError(f"Table image path is not a file: {resolved_table_image_path}")
    if resolved_table_image_path.suffix.lower() not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
    }:
        raise ValueError(
            f"Table image must be a PNG/JPG/TIFF file: {resolved_table_image_path}"
        )
    return resolved_table_image_path


def _resolve_existing_local_path(path: Path) -> Path:
    """Resolve native paths and Windows drive paths when running from WSL/Linux."""
    expanded = path.expanduser()
    candidates = [expanded]

    windows_match = re.match(r"^([A-Za-z]):[\\/](.*)$", str(path))
    if windows_match is not None:
        drive = windows_match.group(1).lower()
        tail = windows_match.group(2).replace("\\", "/")
        candidates.append(Path(f"/mnt/{drive}/{tail}"))

    for candidate in candidates:
        resolved_candidate = candidate.resolve()
        if resolved_candidate.exists():
            return resolved_candidate
    return candidates[-1].resolve()


def _now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _write_json(output_path: Path, data: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(data, output_file, indent=2, ensure_ascii=False)


def _clean_experiment_dir(experiment_dir: Path) -> None:
    """Remove only children of the table_experiments directory."""
    experiment_dir.mkdir(parents=True, exist_ok=True)
    for child in experiment_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _relative_path(path: Path, base_dir: Path) -> str:
    if not path:
        return ""
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return str(path)


def normalize_text(raw_text: str | None) -> str:
    if raw_text is None:
        return ""
    cleaned = raw_text.replace("\n", " ").replace("\r", " ")
    return " ".join(cleaned.split()).strip()


def _compact_text(raw_text: str | None) -> str:
    text = normalize_text(raw_text).upper()
    text = text.replace("|", "I")
    text = text.replace(" ", "")
    return re.sub(r"[^A-Z0-9%/.-]", "", text)


def parse_float(raw_text: str | None) -> float | None:
    text = normalize_text(raw_text)
    if not text:
        return None
    cleaned = text.replace(",", ".")
    cleaned = cleaned.replace("−", "-").replace("–", "-").replace("—", "-")
    cleaned = cleaned.replace("O", "0").replace("o", "0")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if match is None:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _normalize_confidence(raw_confidence: Any) -> float | None:
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        return None
    if confidence < 0:
        return None
    if confidence > 1:
        confidence = confidence / 100
    return round(max(0.0, min(confidence, 1.0)), 3)


def _combine_confidences(confidences: list[float | None]) -> float | None:
    available = [confidence for confidence in confidences if confidence is not None]
    if not available:
        return None
    return round(sum(available) / len(available), 3)


def _status_from_cell(text: str, value: float | None, confidence: float | None) -> str:
    if not text:
        return "blank"
    if confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD:
        return "low_confidence"
    if value is None:
        return "text"
    return "value"


def _status_from_required(value: float | None, confidence: float | None) -> str:
    if value is None:
        return "missing"
    if confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD:
        return "low_confidence"
    return "found"


def _load_pytesseract() -> Any:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract is not installed in the active Python environment."
        ) from exc

    tesseract_executable = _configure_tesseract_environment()
    if tesseract_executable is not None:
        pytesseract.pytesseract.tesseract_cmd = str(tesseract_executable)

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        raise RuntimeError(
            "Tesseract executable is not available. Install it or set TESSERACT_CMD."
        ) from exc

    return pytesseract


def _configure_tesseract_environment() -> Path | None:
    tesseract_executable = _find_tesseract_executable()
    if tesseract_executable is None:
        return None

    tesseract_dir = str(tesseract_executable.parent)
    current_path = os.environ.get("PATH", "")
    if tesseract_dir not in current_path.split(os.pathsep):
        os.environ["PATH"] = tesseract_dir + os.pathsep + current_path
    return tesseract_executable


def _find_tesseract_executable() -> Path | None:
    env_path = os.environ.get("TESSERACT_CMD")
    if env_path:
        env_tesseract_path = Path(env_path)
        if env_tesseract_path.exists():
            return env_tesseract_path

    path_tesseract = shutil.which("tesseract")
    if path_tesseract:
        return Path(path_tesseract)

    for candidate_path in TESSERACT_CANDIDATE_PATHS:
        if candidate_path.exists():
            return candidate_path
    return None


def _detect_grid_lines(table_image: Any) -> tuple[list[int], list[int]]:
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required for grid detection.")

    gray = cv2.cvtColor(table_image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        51,
        -8,
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(20, height // 35))
    )
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(30, width // 45), 1)
    )
    vertical_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    horizontal_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

    x_lines = _projection_line_centers(
        mask=vertical_mask,
        orientation="vertical",
        min_strength=int(height * 0.85),
    )
    y_lines = _projection_line_centers(
        mask=horizontal_mask,
        orientation="horizontal",
        min_strength=int(width * 0.80),
    )

    x_lines = _merge_close_lines([0, width - 1, *x_lines], close_distance=20)
    y_lines = _merge_close_lines([0, height - 1, *y_lines], close_distance=20)

    if len(x_lines) < 2 or len(y_lines) < 2:
        raise RuntimeError(
            f"Could not detect a usable grid: x_lines={x_lines}, y_lines={y_lines}"
        )
    return x_lines, y_lines


def _projection_line_centers(
    mask: Any,
    orientation: str,
    min_strength: int,
) -> list[int]:
    if np is None:
        raise RuntimeError("NumPy is required for line projection.")

    if orientation == "vertical":
        projection = (mask > 0).sum(axis=0)
    elif orientation == "horizontal":
        projection = (mask > 0).sum(axis=1)
    else:
        raise ValueError(f"Unsupported line orientation: {orientation}")

    indexes = np.where(projection >= min_strength)[0]
    if len(indexes) == 0:
        return []

    groups: list[tuple[int, int]] = []
    start = previous = int(indexes[0])
    for index in indexes[1:]:
        current = int(index)
        if current <= previous + 2:
            previous = current
            continue
        groups.append((start, previous))
        start = previous = current
    groups.append((start, previous))

    return [(start + end) // 2 for start, end in groups]


def _merge_close_lines(values: list[int], close_distance: int) -> list[int]:
    sorted_values = sorted(set(int(value) for value in values))
    if not sorted_values:
        return []

    merged: list[int] = []
    group: list[int] = [sorted_values[0]]
    for value in sorted_values[1:]:
        if value - group[-1] <= close_distance:
            group.append(value)
            continue
        merged.append(_representative_line(group))
        group = [value]
    merged.append(_representative_line(group))
    return merged


def _representative_line(group: list[int]) -> int:
    if min(group) <= 3:
        return 0
    return int(round(sum(group) / len(group)))


def _crop_every_cell(
    table_image: Any,
    x_lines: list[int],
    y_lines: list[int],
    pytesseract_module: Any,
) -> list[list[CellResult]]:
    grid: list[list[CellResult]] = []

    for row_index in range(len(y_lines) - 1):
        row: list[CellResult] = []
        for column_index in range(len(x_lines) - 1):
            bbox = _cell_content_bbox(x_lines, y_lines, row_index, column_index)
            crop = table_image[
                bbox.y : bbox.y + bbox.height,
                bbox.x : bbox.x + bbox.width,
            ]

            if _is_visually_blank_crop(crop):
                text = ""
                confidence = None
                tokens = []
                crop_source = ""
                crop_candidates = []
            else:
                (
                    text,
                    confidence,
                    tokens,
                    crop_source,
                    crop_candidates,
                ) = _ocr_cell(crop, pytesseract_module)
            row.append(
                CellResult(
                    row_index=row_index,
                    column_index=column_index,
                    bbox=bbox,
                    crop_image=crop,
                    crop_path=None,
                    binary_crop_path=None,
                    text=text,
                    confidence=confidence,
                    parsed_value=parse_float(text),
                    ocr_source="cell_crop",
                    crop_text=text,
                    crop_confidence=confidence,
                    crop_source=crop_source,
                    crop_candidates=crop_candidates,
                    table_text="",
                    table_confidence=None,
                    crop_tokens=tokens,
                    table_tokens=[],
                )
            )
        grid.append(row)
    return grid


def _cell_content_bbox(
    x_lines: list[int],
    y_lines: list[int],
    row_index: int,
    column_index: int,
) -> BBox:
    line_margin = 5
    left = x_lines[column_index]
    right = x_lines[column_index + 1]
    top = y_lines[row_index]
    bottom = y_lines[row_index + 1]

    x1 = min(right - 1, max(left + line_margin, left))
    y1 = min(bottom - 1, max(top + line_margin, top))
    x2 = max(x1 + 1, right - line_margin)
    y2 = max(y1 + 1, bottom - line_margin)
    return BBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)


def _is_visually_blank_crop(crop: Any) -> bool:
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required for OCR preprocessing.")

    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    dark_pixel_ratio = float(np.mean(gray < 170))
    return dark_pixel_ratio < 0.002


def _ocr_cell(
    crop: Any,
    pytesseract_module: Any,
) -> tuple[str, float | None, list[dict], str, list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for variant in _cell_ocr_variants(crop):
        data = pytesseract_module.image_to_data(
            variant["image"],
            output_type=pytesseract_module.Output.DICT,
            config="--oem 3 --psm 7",
            lang="eng",
        )
        text, confidence, tokens = _tokens_from_tesseract_data(data)
        candidates.append(
            {
                "source": f"cell_crop_{variant['source']}",
                "text": text,
                "confidence": confidence,
                "tokens": tokens,
            }
        )

    clean_numeric_candidates = [
        candidate for candidate in candidates if _is_clean_numeric(candidate["text"])
    ]
    if clean_numeric_candidates:
        selected = max(clean_numeric_candidates, key=_score_general_crop_candidate)
    else:
        selected = max(candidates, key=_score_general_crop_candidate)
    return (
        str(selected["text"]),
        selected["confidence"],
        selected["tokens"],
        str(selected["source"]),
        candidates,
    )


def _score_general_crop_candidate(candidate: dict[str, Any]) -> float:
    confidence = candidate.get("confidence")
    score = 0.0 if confidence is None else float(confidence)
    score += _cell_crop_source_weight(str(candidate.get("source", "")))
    if _is_clean_numeric(candidate.get("text")):
        score += 0.25
    elif _has_ascii_alnum(candidate.get("text")):
        score += 0.10
    return score


def _tokens_from_tesseract_data(
    data: dict[str, Any],
) -> tuple[str, float | None, list[dict]]:

    tokens: list[dict[str, Any]] = []
    token_count = len(data.get("text", []))
    for token_index in range(token_count):
        raw_text = normalize_text(data["text"][token_index])
        if not raw_text:
            continue
        confidence = _normalize_confidence(data.get("conf", [None])[token_index])
        tokens.append(
            {
                "text": raw_text,
                "confidence": confidence,
                "bbox": {
                    "x": _safe_int_from_data(data, "left", token_index),
                    "y": _safe_int_from_data(data, "top", token_index),
                    "width": _safe_int_from_data(data, "width", token_index),
                    "height": _safe_int_from_data(data, "height", token_index),
                },
            }
        )

    text = normalize_text(" ".join(token["text"] for token in tokens))
    confidence = _combine_confidences([token["confidence"] for token in tokens])
    return text, confidence, tokens


def _cell_ocr_variants(crop: Any) -> list[dict[str, Any]]:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for OCR preprocessing.")

    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    upscaled_gray = _upscale_gray(gray)
    binary = _binarize_for_ocr(crop)
    otsu = cv2.threshold(
        upscaled_gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )[1]
    adaptive = cv2.adaptiveThreshold(
        upscaled_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        8,
    )
    return [
        {"source": "clean_binary_upscaled", "image": binary},
        {"source": "adaptive_binary_upscaled", "image": adaptive},
        {"source": "otsu_binary_upscaled", "image": otsu},
        {"source": "gray_upscaled", "image": upscaled_gray},
        {"source": "gray_original", "image": gray},
    ]


def _cell_crop_source_weight(source: str) -> float:
    if "clean_binary_upscaled" in source:
        return 0.50
    if "adaptive_binary_upscaled" in source:
        return 0.42
    if "otsu_binary_upscaled" in source:
        return 0.35
    if "gray_upscaled" in source:
        return 0.15
    if "gray_original" in source:
        return 0.05
    return 0.0


def _binarize_for_ocr(image: Any) -> Any:
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required for OCR preprocessing.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    upscaled = _upscale_gray(gray)
    denoised = cv2.GaussianBlur(upscaled, (3, 3), 0)
    binary = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )[1]
    if float(np.mean(binary)) < 127:
        binary = cv2.bitwise_not(binary)
    return binary


def _upscale_gray(gray: Any) -> Any:
    return cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def _run_whole_table_ocr(table_image_path: Path, pytesseract_module: Any) -> list[dict]:
    data = pytesseract_module.image_to_data(
        str(table_image_path),
        output_type=pytesseract_module.Output.DICT,
        config="--oem 3 --psm 6",
        lang="eng",
    )

    tokens: list[dict[str, Any]] = []
    token_count = len(data.get("text", []))
    for token_index in range(token_count):
        raw_text = normalize_text(data["text"][token_index])
        if not raw_text:
            continue
        tokens.append(
            {
                "text": raw_text,
                "confidence": _normalize_confidence(data.get("conf", [None])[token_index]),
                "bbox": {
                    "x": _safe_int_from_data(data, "left", token_index),
                    "y": _safe_int_from_data(data, "top", token_index),
                    "width": _safe_int_from_data(data, "width", token_index),
                    "height": _safe_int_from_data(data, "height", token_index),
                },
            }
        )
    return tokens


def _assign_whole_table_tokens_to_cells(
    grid: list[list[CellResult]],
    x_lines: list[int],
    y_lines: list[int],
    table_tokens: list[dict],
) -> None:
    tokens_by_cell: dict[tuple[int, int], list[dict]] = {}
    for token in table_tokens:
        bbox = token["bbox"]
        center_x = bbox["x"] + (bbox["width"] / 2)
        center_y = bbox["y"] + (bbox["height"] / 2)
        column_index = _interval_index(x_lines, center_x)
        row_index = _interval_index(y_lines, center_y)
        if row_index is None or column_index is None:
            continue
        tokens_by_cell.setdefault((row_index, column_index), []).append(token)

    for row in grid:
        for cell in row:
            assigned_tokens = tokens_by_cell.get((cell.row_index, cell.column_index), [])
            assigned_tokens.sort(key=lambda token: (token["bbox"]["y"], token["bbox"]["x"]))
            cell.table_tokens = assigned_tokens
            cell.table_text = normalize_text(" ".join(token["text"] for token in assigned_tokens))
            cell.table_confidence = _combine_confidences(
                [token["confidence"] for token in assigned_tokens]
            )
            _choose_final_cell_ocr(cell)


def _interval_index(lines: list[int], value: float) -> int | None:
    for index in range(len(lines) - 1):
        if lines[index] <= value < lines[index + 1]:
            return index
    if lines and value == lines[-1]:
        return len(lines) - 2
    return None


def _choose_final_cell_ocr(cell: CellResult) -> None:
    crop_clean_numeric = _is_clean_numeric(cell.crop_text)
    table_clean_numeric = _is_clean_numeric(cell.table_text)
    is_data_cell = cell.row_index > 0 and cell.column_index > 0

    if not cell.table_text and not _has_ascii_alnum(cell.crop_text):
        cell.crop_text = ""
        cell.crop_confidence = None

    if is_data_cell:
        if crop_clean_numeric:
            _set_final_cell_ocr(cell, cell.crop_source or "cell_crop")
        elif _has_ascii_alnum(cell.crop_text):
            _set_final_cell_ocr(cell, cell.crop_source or "cell_crop")
        elif table_clean_numeric:
            _set_final_cell_ocr(cell, "whole_table_token_map_fallback")
        elif cell.table_text:
            _set_final_cell_ocr(cell, "whole_table_token_map_fallback")
        else:
            cell.crop_text = ""
            cell.crop_confidence = None
            _set_final_cell_ocr(cell, cell.crop_source or "cell_crop")
        return

    if cell.crop_text:
        _set_final_cell_ocr(cell, cell.crop_source or "cell_crop")
    elif cell.table_text:
        _set_final_cell_ocr(cell, "whole_table_token_map")
    else:
        _set_final_cell_ocr(cell, "cell_crop")


def _set_final_cell_ocr(cell: CellResult, source: str) -> None:
    cell.ocr_source = source
    if source.startswith("whole_table_token_map"):
        cell.text = cell.table_text
        cell.confidence = cell.table_confidence
    else:
        cell.text = cell.crop_text
        cell.confidence = cell.crop_confidence
    cell.parsed_value = parse_float(cell.text)


def _refine_known_format_cells(
    grid: list[list[CellResult]],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
    pytesseract_module: Any,
) -> None:
    for row in grid[1:]:
        for cell in row[1:]:
            header = column_headers[cell.column_index]
            row_info = row_labels[cell.row_index]

            if _is_grade_best_cell(row_info, header):
                grade_candidate = _choose_expected_grade_candidate(
                    cell=cell,
                    pytesseract_module=pytesseract_module,
                )
                if grade_candidate is None:
                    if _parse_grade_letter(cell.text) is None:
                        cell.ocr_source = "cell_crop_strict_grade_missing"
                        cell.text = ""
                        cell.confidence = None
                        cell.parsed_value = None
                    continue
                cell.ocr_source = str(grade_candidate["source"])
                cell.text = str(grade_candidate["text"])
                cell.confidence = grade_candidate["confidence"]
                cell.parsed_value = None
                continue

            decimals = _expected_decimals_for_header(header)
            if decimals is None:
                continue
            numeric_candidate = _choose_expected_numeric_candidate(
                cell=cell,
                header=header,
                decimals=decimals,
                pytesseract_module=pytesseract_module,
            )
            if numeric_candidate is None:
                cell.parsed_value = None
                continue

            cell.ocr_source = str(numeric_candidate["source"])
            cell.text = str(numeric_candidate["text"])
            cell.confidence = numeric_candidate["confidence"]
            cell.parsed_value = numeric_candidate["value"]


def _expected_decimals_for_header(header: str) -> int | None:
    if header.endswith("_Z_SCORE"):
        return 2
    if header.endswith("_PERCENT_CHANGE"):
        return 1
    if header.endswith("_PERCENT_PRED"):
        return 1
    return None


def _verify_sign_with_evidence(
    best_value: float,
    all_candidates: list[dict[str, Any]],
    table_text: str,
    header: str,
    decimals: int,
) -> tuple[float, str | None]:
    """Cross-check the sign of best_value against all independent OCR evidence.

    Returns (corrected_value, evidence_source_name | None).
    evidence_source_name is non-None only when a sign correction was applied,
    identifying which source triggered it for audit/debug purposes.

    Strategy (no hardcoded characters — purely numeric reasoning):

    OCR drops minus signs far more often than it hallucinates them.  A tight
    cell crop (PSM 7) sees the minus sign at the extreme left edge with no
    context; the whole-table token (PSM 6) reads the sign as part of the full
    number in its natural flow.  The strict-numeric whitelist pass ("-.0123456789")
    also independently re-encounters the minus sign with a config that explicitly
    whitelists it.

    A sign flip is applied only when ALL of these hold:
      1. best_value is strictly positive (nothing to do for zero or negatives).
      2. At least one independent evidence source reads a NEGATIVE value.
      3. That negative value has the same magnitude as best_value within
         _SIGN_MAGNITUDE_TOLERANCE (i.e. same number, only the sign differs).
      4. The negated value is still within the expected range for this header.
    """
    if best_value <= 0:
        return best_value, None

    negated = -abs(best_value)
    if not _value_in_expected_range(negated, header):
        return best_value, None

    magnitude = abs(best_value)
    if magnitude < 1e-6:
        return best_value, None

    def _magnitude_agrees(other_value: float) -> bool:
        rel_diff = abs(abs(other_value) - magnitude) / magnitude
        return rel_diff <= _SIGN_MAGNITUDE_TOLERANCE

    # Evidence source 1 — whole-table PSM 6 token.
    # This is the highest-quality independent signal: the full-table OCR run
    # reads the minus sign in context with the digits that follow it rather
    # than seeing it isolated at the left edge of a tight crop.
    if table_text:
        parsed = _parse_expected_decimal_number(table_text, decimals)
        if parsed is not None:
            table_value, _, _ = parsed
            if table_value < 0 and _magnitude_agrees(table_value):
                return negated, "whole_table_token"

    # Evidence source 2 — strict-numeric whitelist candidates.
    # The "-" character is explicitly in the whitelist="-.0123456789" pass, so
    # Tesseract has explicit permission to output it.  If the MAJORITY of those
    # candidates agree on a negative reading with matching magnitude, the sign
    # was almost certainly present in the image but dropped by the general pass.
    strict_negative = 0
    strict_total = 0
    for c in all_candidates:
        if "strict_numeric" not in str(c.get("source", "")):
            continue
        parsed = _parse_expected_decimal_number(c.get("text"), decimals)
        if parsed is None:
            continue
        candidate_value, _, _ = parsed
        strict_total += 1
        if candidate_value < 0 and _magnitude_agrees(candidate_value):
            strict_negative += 1

    if strict_total > 0 and strict_negative > strict_total / 2:
        return negated, "strict_numeric_majority"

    return best_value, None


def _choose_expected_numeric_candidate(
    cell: CellResult,
    header: str,
    decimals: int,
    pytesseract_module: Any,
) -> dict[str, Any] | None:
    strict_candidates = _ocr_strict_cell_candidates(
        cell=cell,
        pytesseract_module=pytesseract_module,
        whitelist="-.0123456789",
        psm=7,
        suffix="strict_numeric",
    )
    cell.crop_candidates.extend(strict_candidates)
    candidates = [*strict_candidates, *cell.crop_candidates]

    parsed_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        source = str(candidate.get("source", "cell_crop"))
        raw_text = str(candidate.get("text", ""))
        confidence = candidate.get("confidence")
        parsed = _parse_expected_decimal_number(raw_text, decimals)
        if parsed is None:
            continue
        value, formatted_text, exact_decimal = parsed
        if not _value_in_expected_range(value, header):
            continue

        normalized_confidence = confidence
        if not exact_decimal and normalized_confidence is not None:
            normalized_confidence = round(max(0.0, normalized_confidence - 0.05), 3)
        score = 0.0 if normalized_confidence is None else normalized_confidence
        score += _cell_crop_source_weight(source)
        score += 0.65 if "strict_numeric" in source else 0.0
        score += 0.55 if exact_decimal else 0.12
        parsed_candidates.append(
            {
                "source": (
                    source if exact_decimal else f"{source}_decimal_inferred"
                ),
                "text": formatted_text,
                "confidence": normalized_confidence,
                "value": value,
                "score": score,
            }
        )

    if not parsed_candidates:
        return None

    best = max(parsed_candidates, key=lambda candidate: float(candidate["score"]))

    corrected_value, sign_source = _verify_sign_with_evidence(
        best_value=best["value"],
        all_candidates=candidates,
        table_text=cell.table_text or "",
        header=header,
        decimals=decimals,
    )
    if sign_source is not None:
        corrected_text = _format_decimal(corrected_value, decimals)
        best = {
            **best,
            "value": corrected_value,
            "text": corrected_text,
            "source": f"{best['source']}_sign_corrected_by_{sign_source}",
        }

    return best


def _is_grade_best_cell(
    row_info: dict[str, str | int | None],
    header: str,
) -> bool:
    return (
        row_info.get("canonical_row") in {"GRADE_FVC_N", "GRADE_FEV1_N"}
        and header in {"PRE_BEST", "POST_BEST"}
    )


def _choose_expected_grade_candidate(
    cell: CellResult,
    pytesseract_module: Any,
) -> dict[str, Any] | None:
    strict_candidates = _ocr_strict_cell_candidates(
        cell=cell,
        pytesseract_module=pytesseract_module,
        whitelist="ABCDEFU",
        psm=10,
        suffix="strict_grade",
    )
    cell.crop_candidates.extend(strict_candidates)
    candidates = [*strict_candidates, *cell.crop_candidates]

    parsed_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        parsed = _parse_grade_letter(candidate.get("text"))
        if parsed is None:
            continue
        source = str(candidate.get("source", "cell_crop"))
        confidence = candidate.get("confidence")
        score = 0.0 if confidence is None else float(confidence)
        score += _cell_crop_source_weight(source)
        score += 0.75 if "strict_grade" in source else 0.0
        parsed_candidates.append(
            {
                "source": source,
                "text": parsed,
                "confidence": confidence,
                "score": score,
            }
        )

    if not parsed_candidates:
        return None
    return max(parsed_candidates, key=lambda candidate: float(candidate["score"]))


def _ocr_strict_cell_candidates(
    cell: CellResult,
    pytesseract_module: Any,
    whitelist: str,
    psm: int,
    suffix: str,
) -> list[dict[str, Any]]:
    if cell.crop_image is None:
        return []

    candidates: list[dict[str, Any]] = []
    config = f"--oem 3 --psm {psm} -c tessedit_char_whitelist={whitelist}"
    for variant in _cell_ocr_variants(cell.crop_image):
        data = pytesseract_module.image_to_data(
            variant["image"],
            output_type=pytesseract_module.Output.DICT,
            config=config,
            lang="eng",
        )
        text, confidence, tokens = _tokens_from_tesseract_data(data)
        candidates.append(
            {
                "source": f"cell_crop_{variant['source']}_{suffix}",
                "text": text,
                "confidence": confidence,
                "tokens": tokens,
            }
        )
    return candidates


def _parse_grade_letter(raw_text: Any) -> str | None:
    text = normalize_text("" if raw_text is None else str(raw_text)).upper()
    if not text:
        return None

    cleaned = text.replace("@", "A").replace("4", "A")
    cleaned = cleaned.replace("|", "I").replace("1", "I").replace("!", "I")
    for letter in re.findall(r"[A-Z]", cleaned):
        if letter in {"A", "B", "C", "D", "E", "F", "U"}:
            return letter
    return None


def _value_in_expected_range(value: float, header: str) -> bool:
    if header.endswith("_Z_SCORE"):
        return -15.0 <= value <= 15.0
    if header.endswith("_PERCENT_CHANGE"):
        return -100.0 <= value <= 300.0
    if header.endswith("_PERCENT_PRED"):
        return 0.0 <= value <= 300.0
    return True


def _parse_expected_decimal_number(
    raw_text: str | None,
    decimals: int,
) -> tuple[float, str, bool] | None:
    text = normalize_text(raw_text)
    if not text:
        return None

    cleaned = text.replace(",", ".")
    cleaned = cleaned.replace("−", "-").replace("–", "-").replace("—", "-")
    cleaned = cleaned.replace("O", "0").replace("o", "0")
    cleaned = cleaned.replace("I", "1").replace("l", "1")
    cleaned = cleaned.replace("S", "5").replace("s", "5")

    decimal_match = re.search(r"[-+]?\d+(?:\.\d+)", cleaned)
    if decimal_match is not None:
        value = float(decimal_match.group(0))
        return value, _format_decimal(value, decimals), True

    integer_match = re.search(r"[-+]?\d+", cleaned)
    if integer_match is None:
        return None

    integer_text = integer_match.group(0)
    negative = integer_text.startswith("-")
    digits = re.sub(r"\D", "", integer_text)
    if not digits:
        return None

    if decimals <= 0:
        value = float(f"{'-' if negative else ''}{digits}")
        return value, _format_decimal(value, decimals), True

    padded_digits = digits.zfill(decimals + 1)
    whole_digits = padded_digits[:-decimals]
    fractional_digits = padded_digits[-decimals:]
    value_text = f"{'-' if negative else ''}{whole_digits}.{fractional_digits}"
    value = float(value_text)
    return value, _format_decimal(value, decimals), False


def _format_decimal(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _is_clean_numeric(raw_text: str | None) -> bool:
    text = normalize_text(raw_text)
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text))


def _has_ascii_alnum(raw_text: str | None) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", normalize_text(raw_text)))


def _safe_int_from_data(data: dict[str, Any], key: str, token_index: int) -> int:
    try:
        return int(float(data[key][token_index]))
    except (KeyError, IndexError, TypeError, ValueError):
        return 0


def _build_column_headers(grid: list[list[CellResult]]) -> list[str]:
    if not grid:
        return []

    raw_headers = [_best_header_text(cell) for cell in grid[0]]
    separator_index = _find_group_separator_column(raw_headers)
    headers: list[str] = []
    current_group: str | None = None

    for column_index, raw_header in enumerate(raw_headers):
        if column_index == 0:
            headers.append("ROW_LABEL")
            continue

        explicit_group = _explicit_group_from_header(raw_header)
        if explicit_group is not None:
            current_group = explicit_group

        kind = _header_kind(raw_header)
        if kind == "BEST":
            group = explicit_group or _fallback_header_group(column_index, separator_index)
            current_group = group
            headers.append(f"{group}_BEST")
        elif kind == "PERCENT_PRED":
            group = current_group or _fallback_header_group(column_index, separator_index)
            headers.append(f"{group}_PERCENT_PRED")
        elif kind == "Z_SCORE":
            group = current_group or _fallback_header_group(column_index, separator_index)
            headers.append(f"{group}_Z_SCORE")
        elif kind == "LLN":
            headers.append("LLN")
        elif kind == "PRED":
            headers.append("PRED")
        elif kind == "PERCENT_CHANGE":
            group = explicit_group or current_group or _fallback_header_group(
                column_index, separator_index
            )
            headers.append(f"{group}_PERCENT_CHANGE")
        else:
            headers.append(f"BLANK_{column_index:02d}")

    return _dedupe_headers(headers)


def _best_header_text(cell: CellResult) -> str:
    return _best_candidate_text(
        [cell.text, cell.crop_text, cell.table_text],
        matcher=_header_kind,
    )


def _best_candidate_text(
    candidates: list[str],
    matcher: Any,
) -> str:
    normalized_candidates = [
        normalize_text(candidate)
        for candidate in candidates
        if normalize_text(candidate)
    ]
    if not normalized_candidates:
        return ""
    for candidate in normalized_candidates:
        if matcher(candidate) is not None:
            return candidate
    return normalized_candidates[0]


def _find_group_separator_column(raw_headers: list[str]) -> int | None:
    blank_columns = [
        column_index
        for column_index, raw_header in enumerate(raw_headers)
        if column_index > 0 and not normalize_text(raw_header)
    ]
    if blank_columns:
        return blank_columns[0]
    return None


def _explicit_group_from_header(raw_header: str) -> str | None:
    compact = _compact_text(raw_header)
    if compact.startswith("POST") or "POSTBEST" in compact:
        return "POST"
    if compact.startswith("PRE") or "PREBEST" in compact:
        return "PRE"
    return None


def _fallback_header_group(column_index: int, separator_index: int | None) -> str:
    if separator_index is not None and column_index > separator_index:
        return "POST"
    return "PRE"


def _header_kind(raw_header: str) -> str | None:
    compact = _compact_text(raw_header)
    if not compact:
        return None
    compact = compact.replace("???", "%").replace("2SCORE", "ZSCORE")
    if "CHG" in compact:
        return "PERCENT_CHANGE"
    if "BEST" in compact:
        return "BEST"
    if "LLN" in compact:
        return "LLN"
    if "%PRED" in compact or "PERCENTPRED" in compact:
        return "PERCENT_PRED"
    compact_no_dash = compact.replace("-", "")
    if (
        "ZSCORE" in compact_no_dash
        or "Z5CORE" in compact_no_dash
        or compact_no_dash.startswith("2SCORE")
        or compact_no_dash.startswith("7SCORE")
        or compact_no_dash.startswith("SCORE")
    ):
        return "Z_SCORE"
    if compact in {"PRED", "PRED."}:
        return "PRED"
    return None


def _column_display_label(header: str) -> str:
    if header == "ROW_LABEL":
        return ""
    if header.endswith("_BEST"):
        return f"{header.split('_', 1)[0]}-BEST"
    if header == "LLN":
        return "LLN"
    if header == "PRED":
        return "Pred"
    if header.endswith("_PERCENT_PRED"):
        return "%Pred"
    if header.endswith("_Z_SCORE"):
        return "Z-Score"
    if header.endswith("_PERCENT_CHANGE"):
        return "%CHG"
    if header.startswith("BLANK_"):
        return ""
    return header


def _dedupe_headers(headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    unique_headers: list[str] = []
    for header in headers:
        seen[header] = seen.get(header, 0) + 1
        if seen[header] == 1:
            unique_headers.append(header)
        else:
            unique_headers.append(f"{header}_{seen[header]}")
    return unique_headers


def _build_row_labels(grid: list[list[CellResult]]) -> list[dict[str, str | int | None]]:
    row_labels: list[dict[str, str | int | None]] = []
    for row in grid:
        if not row or row[0].row_index == 0:
            label = ""
        else:
            label = _best_row_label_text(row[0])
        canonical_row = _canonical_row_label(label)
        display_label = _display_row_label(label, canonical_row)
        row_labels.append(
            {
                "row_index": row[0].row_index if row else None,
                "row_label": display_label,
                "raw_row_label": label,
                "canonical_row": canonical_row,
            }
        )
    return row_labels


def _apply_canonical_labels(
    grid: list[list[CellResult]],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
) -> None:
    if not grid:
        return

    grid[0][0].text = ""
    grid[0][0].confidence = None
    grid[0][0].parsed_value = None

    for column_index, header in enumerate(column_headers):
        if column_index == 0:
            continue
        display_label = _column_display_label(header)
        if not display_label:
            continue
        cell = grid[0][column_index]
        cell.text = display_label
        cell.parsed_value = None

    for row_info in row_labels[1:]:
        row_index = row_info["row_index"]
        display_label = row_info["row_label"]
        if row_index is None or display_label is None:
            continue
        cell = grid[int(row_index)][0]
        cell.text = str(display_label)
        cell.parsed_value = None


def _best_row_label_text(cell: CellResult) -> str:
    return _best_candidate_text(
        [cell.text, cell.crop_text, cell.table_text],
        matcher=_canonical_row_label,
    )


def _display_row_label(raw_label: str, canonical_row: str | None = None) -> str:
    if canonical_row is not None:
        return ROW_DISPLAY_BY_CANONICAL.get(canonical_row, raw_label)
    return raw_label


def _canonical_row_label(raw_label: str) -> str | None:
    label_key = _row_match_key(raw_label)
    if not label_key:
        return None

    exact_match = _exact_row_match(label_key)
    if exact_match is not None:
        return exact_match

    best_canonical: str | None = None
    best_score = 0.0
    for row_spec in COMMON_ROW_SPECS:
        for alias in row_spec["aliases"]:
            alias_key = _row_match_key(str(alias))
            score = SequenceMatcher(None, label_key, alias_key).ratio()
            if score > best_score:
                best_score = score
                best_canonical = str(row_spec["canonical"])

    if best_score >= 0.86:
        return best_canonical
    return None


def _exact_row_match(label_key: str) -> str | None:
    for row_spec in COMMON_ROW_SPECS:
        for alias in row_spec["aliases"]:
            if label_key == _row_match_key(str(alias)):
                return str(row_spec["canonical"])
    return None


def _row_match_key(raw_label: str | None) -> str:
    compact = _compact_text(raw_label)
    if not compact:
        return ""
    compact = compact.replace("FEVI", "FEV1")
    compact = compact.replace("FEV|", "FEV1")
    compact = compact.replace("F1VC", "FIVC")
    return re.sub(r"[^A-Z0-9]", "", compact)


def _build_required_values(
    grid: list[list[CellResult]],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
    method_dir: Path,
) -> dict[str, dict[str, Any]]:
    row_index_by_canonical: dict[str, int] = {}
    for row_info in row_labels:
        if row_info["canonical_row"] is None or row_info["row_index"] is None:
            continue
        row_index_by_canonical.setdefault(
            str(row_info["canonical_row"]),
            int(row_info["row_index"]),
        )
    column_index_by_header = {
        header: column_index for column_index, header in enumerate(column_headers)
    }

    required_values: dict[str, dict[str, Any]] = {}
    for debug_index, canonical_key in enumerate(IMPORTANT_CANONICAL_KEYS, start=1):
        spec = IMPORTANT_VALUE_SPECS[canonical_key]
        row_index = row_index_by_canonical.get(spec["row"])
        column_index = column_index_by_header.get(spec["column"])

        if row_index is None or column_index is None:
            required_values[canonical_key] = {
                "debug_index": debug_index,
                "canonical_key": canonical_key,
                "status": "missing",
                "value": None,
                "formatted_value": "",
                "raw_text": "",
                "confidence": None,
                "row": spec["row"],
                "row_label": ROW_DISPLAY_BY_CANONICAL.get(str(spec["row"]), str(spec["row"])),
                "column": spec["column"],
                "column_label": _column_display_label(str(spec["column"])),
                "phase": spec["phase"],
                "metric": spec["metric"],
                "expected_decimals": spec["decimals"],
                "row_index": row_index,
                "column_index": column_index,
                "crop_path": "",
                "binary_crop_path": "",
                "bbox": None,
            }
            continue

        cell = grid[row_index][column_index]
        required_values[canonical_key] = {
            "debug_index": debug_index,
            "canonical_key": canonical_key,
            "status": _status_from_required(cell.parsed_value, cell.confidence),
            "value": cell.parsed_value,
            "formatted_value": (
                ""
                if cell.parsed_value is None
                else _format_decimal(float(cell.parsed_value), int(spec["decimals"]))
            ),
            "raw_text": cell.text,
            "confidence": cell.confidence,
            "row": spec["row"],
            "row_label": ROW_DISPLAY_BY_CANONICAL.get(str(spec["row"]), str(spec["row"])),
            "column": spec["column"],
            "column_label": _column_display_label(str(spec["column"])),
            "phase": spec["phase"],
            "metric": spec["metric"],
            "expected_decimals": spec["decimals"],
            "row_index": row_index,
            "column_index": column_index,
            "crop_path": _relative_path(cell.crop_path, method_dir),
            "binary_crop_path": _relative_path(cell.binary_crop_path, method_dir),
            "bbox": cell.bbox.to_dict(),
        }
    return required_values


def _write_extracted_table_csv(
    output_path: Path,
    grid: list[list[CellResult]],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=column_headers)
        writer.writeheader()
        for row in grid[1:]:
            writer.writerow(
                {
                    column_headers[column_index]: (
                        _row_label_for_csv(row, column_index, row_labels) or cell.text
                    )
                    for column_index, cell in enumerate(row)
                }
            )


def _row_label_for_csv(
    row: list[CellResult],
    column_index: int,
    row_labels: list[dict[str, str | int | None]],
) -> str:
    if column_index != 0:
        return ""
    return str(row_labels[row[0].row_index]["row_label"])


def _write_cell_details_csv(
    output_path: Path,
    grid: list[list[CellResult]],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
    required_values: dict[str, dict[str, Any]],
    method_dir: Path,
) -> None:
    required_by_coord = {
        (value["row_index"], value["column_index"]): canonical_key
        for canonical_key, value in required_values.items()
        if value["row_index"] is not None and value["column_index"] is not None
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CELL_DETAILS_FIELDS)
        writer.writeheader()
        for row in grid:
            row_info = row_labels[row[0].row_index]
            for cell in row:
                canonical_key = required_by_coord.get(
                    (cell.row_index, cell.column_index), ""
                )
                writer.writerow(
                    {
                        "row_index": cell.row_index,
                        "column_index": cell.column_index,
                        "row_label": row_info["row_label"],
                        "canonical_row": row_info["canonical_row"] or "",
                        "column_header": column_headers[cell.column_index],
                        "column_label": _column_display_label(
                            column_headers[cell.column_index]
                        ),
                        "canonical_key": canonical_key,
                        "bbox_x": cell.bbox.x,
                        "bbox_y": cell.bbox.y,
                        "bbox_width": cell.bbox.width,
                        "bbox_height": cell.bbox.height,
                        "crop_path": _relative_path(cell.crop_path, method_dir),
                        "binary_crop_path": _relative_path(
                            cell.binary_crop_path, method_dir
                        ),
                        "ocr_text": cell.text,
                        "ocr_source": cell.ocr_source,
                        "crop_ocr_text": cell.crop_text,
                        "crop_ocr_confidence": (
                            "" if cell.crop_confidence is None else cell.crop_confidence
                        ),
                        "table_ocr_text": cell.table_text,
                        "table_ocr_confidence": (
                            "" if cell.table_confidence is None else cell.table_confidence
                        ),
                        "parsed_value": (
                            "" if cell.parsed_value is None else cell.parsed_value
                        ),
                        "confidence": "" if cell.confidence is None else cell.confidence,
                        "status": _status_from_cell(
                            cell.text, cell.parsed_value, cell.confidence
                        ),
                    }
                )


def _build_extracted_table_json(
    table_image_path: Path,
    grid: list[list[CellResult]],
    x_lines: list[int],
    y_lines: list[int],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
    required_values: dict[str, dict[str, Any]],
    method_dir: Path,
) -> dict[str, Any]:
    return {
        "method": METHOD_1,
        "created_at": _now_iso(),
        "table_image_path": str(table_image_path),
        "grid": {
            "row_count": len(grid),
            "column_count": len(grid[0]) if grid else 0,
            "x_lines": x_lines,
            "y_lines": y_lines,
        },
        "column_headers": [
            {
                "column_index": column_index,
                "header": header,
                "label": _column_display_label(header),
                "raw_text": _best_header_text(grid[0][column_index]) if grid else "",
            }
            for column_index, header in enumerate(column_headers)
        ],
        "row_labels": row_labels,
        "cells": [
            [
                {
                    "row_index": cell.row_index,
                    "column_index": cell.column_index,
                    "column_header": column_headers[cell.column_index],
                    "column_label": _column_display_label(
                        column_headers[cell.column_index]
                    ),
                    "row_label": row_labels[cell.row_index]["row_label"],
                    "canonical_row": row_labels[cell.row_index]["canonical_row"],
                    "text": cell.text,
                    "ocr_source": cell.ocr_source,
                    "crop_text": cell.crop_text,
                    "crop_confidence": cell.crop_confidence,
                    "table_text": cell.table_text,
                    "table_confidence": cell.table_confidence,
                    "parsed_value": cell.parsed_value,
                    "confidence": cell.confidence,
                    "status": _status_from_cell(
                        cell.text, cell.parsed_value, cell.confidence
                    ),
                    "crop_path": _relative_path(cell.crop_path, method_dir),
                    "binary_crop_path": _relative_path(
                        cell.binary_crop_path, method_dir
                    ),
                    "bbox": cell.bbox.to_dict(),
                    "crop_tokens": cell.crop_tokens,
                    "table_tokens": cell.table_tokens,
                }
                for cell in row
            ]
            for row in grid
        ],
        "important_values": required_values,
        "required_values": required_values,
    }


def _write_important_values_json(
    output_path: Path,
    important_values: dict[str, dict[str, Any]],
    has_post_section: bool,
) -> None:
    _write_json(
        output_path,
        {
            "created_at": _now_iso(),
            "has_post_section": has_post_section,
            "schema": "spirometry_important_cells_v1",
            "important_values": important_values,
        },
    )


def _write_important_values_csv(
    output_path: Path,
    important_values: dict[str, dict[str, Any]],
) -> None:
    fieldnames = [
        "debug_index",
        "canonical_key",
        "value",
        "confidence",
        "status",
        "phase",
        "row",
        "row_label",
        "column",
        "column_label",
        "formatted_value",
        "raw_text",
        "row_index",
        "column_index",
        "bbox_x",
        "bbox_y",
        "bbox_width",
        "bbox_height",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for canonical_key in IMPORTANT_CANONICAL_KEYS:
            value_info = important_values[canonical_key]
            bbox = value_info.get("bbox") or {}
            writer.writerow(
                {
                    "debug_index": value_info.get("debug_index", ""),
                    "canonical_key": canonical_key,
                    "value": "" if value_info.get("value") is None else value_info["value"],
                    "confidence": (
                        ""
                        if value_info.get("confidence") is None
                        else value_info["confidence"]
                    ),
                    "status": value_info.get("status", ""),
                    "phase": value_info.get("phase", ""),
                    "row": value_info.get("row", ""),
                    "row_label": value_info.get("row_label", ""),
                    "column": value_info.get("column", ""),
                    "column_label": value_info.get("column_label", ""),
                    "formatted_value": value_info.get("formatted_value", ""),
                    "raw_text": value_info.get("raw_text", ""),
                    "row_index": (
                        ""
                        if value_info.get("row_index") is None
                        else value_info["row_index"]
                    ),
                    "column_index": (
                        ""
                        if value_info.get("column_index") is None
                        else value_info["column_index"]
                    ),
                    "bbox_x": bbox.get("x", ""),
                    "bbox_y": bbox.get("y", ""),
                    "bbox_width": bbox.get("width", ""),
                    "bbox_height": bbox.get("height", ""),
                }
            )


def _write_important_values_wide_csv(
    output_path: Path,
    important_values: dict[str, dict[str, Any]],
    has_post_section: bool,
) -> None:
    fieldnames = ["schema", "has_post_section", *IMPORTANT_CANONICAL_KEYS]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "schema": "spirometry_important_cells_v1",
                "has_post_section": has_post_section,
                **{
                    canonical_key: important_values[canonical_key].get(
                        "formatted_value", ""
                    )
                    for canonical_key in IMPORTANT_CANONICAL_KEYS
                },
            }
        )


def _has_post_section(column_headers: list[str]) -> bool:
    return any(header.startswith("POST_") for header in column_headers)


def _draw_important_cells_debug(
    output_path: Path,
    table_image: Any,
    important_values: dict[str, dict[str, Any]],
) -> None:
    debug_image = table_image.copy()
    for debug_index, canonical_key in enumerate(IMPORTANT_CANONICAL_KEYS, start=1):
        value_info = important_values[canonical_key]
        if value_info.get("bbox") is None:
            continue

        bbox = value_info["bbox"]
        phase = str(value_info.get("phase", ""))
        metric = str(value_info.get("metric", ""))
        color = (255, 90, 0) if phase == "PRE" else (0, 0, 220)
        if metric == "PERCENT_CHANGE":
            color = (180, 0, 180)

        x1 = int(bbox["x"])
        y1 = int(bbox["y"])
        x2 = x1 + int(bbox["width"])
        y2 = y1 + int(bbox["height"])
        cv2.rectangle(debug_image, (x1, y1), (x2, y2), color, 7)
        cv2.rectangle(debug_image, (x1, y1), (x1 + 48, y1 + 44), (255, 255, 255), -1)
        cv2.rectangle(debug_image, (x1, y1), (x1 + 48, y1 + 44), color, 3)
        cv2.putText(
            debug_image,
            str(debug_index),
            (x1 + 13, y1 + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output_path), debug_image)


def _draw_grid_debug(
    output_path: Path,
    table_image: Any,
    x_lines: list[int],
    y_lines: list[int],
) -> None:
    debug_image = table_image.copy()
    height, width = debug_image.shape[:2]

    for column_index, x in enumerate(x_lines):
        cv2.line(debug_image, (x, 0), (x, height - 1), (0, 0, 255), 3)
        if column_index < len(x_lines) - 1:
            label_x = min(width - 80, max(5, x + 12))
            cv2.putText(
                debug_image,
                f"c{column_index}",
                (label_x, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 0, 0),
                3,
                cv2.LINE_AA,
            )

    for row_index, y in enumerate(y_lines):
        cv2.line(debug_image, (0, y), (width - 1, y), (0, 128, 255), 3)
        if row_index < len(y_lines) - 1:
            label_y = min(height - 10, max(30, y + 35))
            cv2.putText(
                debug_image,
                f"r{row_index}",
                (15, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 0, 0),
                3,
                cv2.LINE_AA,
            )

    cv2.imwrite(str(output_path), debug_image)


def _draw_cell_ocr_debug(
    output_path: Path,
    grid: list[list[CellResult]],
    column_headers: list[str],
    row_labels: list[dict[str, str | int | None]],
    important_values: dict[str, dict[str, Any]] | None = None,
) -> None:
    if np is None:
        raise RuntimeError("NumPy is required for debug image creation.")

    tile_width = 300
    tile_height = 140
    thumbnail_height = 72
    row_count = len(grid)
    column_count = len(grid[0]) if grid else 0
    important_by_coord = _important_values_by_coord(important_values)
    canvas = np.full(
        (row_count * tile_height, column_count * tile_width, 3),
        255,
        dtype=np.uint8,
    )

    for row in grid:
        for cell in row:
            left = cell.column_index * tile_width
            top = cell.row_index * tile_height
            right = left + tile_width - 1
            bottom = top + tile_height - 1
            crop = cell.crop_image
            if crop is None and cell.crop_path is not None:
                crop = cv2.imread(str(cell.crop_path), cv2.IMREAD_COLOR)
            if crop is not None:
                thumb = _fit_image(crop, tile_width - 12, thumbnail_height - 8)
                canvas[
                    top + 4 : top + 4 + thumb.shape[0],
                    left + 6 : left + 6 + thumb.shape[1],
                ] = thumb

            color = _confidence_color(cell.text, cell.confidence)
            cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)

            header = column_headers[cell.column_index]
            row_label = normalize_text(str(row_labels[cell.row_index]["row_label"]))
            title = f"r{cell.row_index} c{cell.column_index}"
            if cell.row_index > 0 and cell.column_index > 0:
                title = f"{row_label[:10]} / {header[:14]}"

            important_label = important_by_coord.get((cell.row_index, cell.column_index))
            if important_label is not None:
                cv2.rectangle(canvas, (left + 3, top + 3), (right - 3, bottom - 3), (180, 0, 180), 4)
                title = f"{important_label} {title}"

            cv2.putText(
                canvas,
                title,
                (left + 8, top + thumbnail_height + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (40, 40, 40),
                1,
                cv2.LINE_AA,
            )
            _put_wrapped_text(
                canvas,
                cell.text or "<blank>",
                (left + 8, top + thumbnail_height + 43),
                max_width=tile_width - 16,
                color=(0, 0, 0),
                scale=0.52,
            )
            confidence_text = (
                "conf: n/a" if cell.confidence is None else f"conf: {cell.confidence:.3f}"
            )
            if cell.ocr_source.startswith("whole_table_token_map"):
                source_text = "src: table"
            elif cell.ocr_source.startswith("cell_crop"):
                source_text = "src: crop"
            else:
                source_text = f"src: {cell.ocr_source[:8]}"
            cv2.putText(
                canvas,
                f"{confidence_text} {source_text}",
                (left + 8, bottom - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                color,
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(str(output_path), canvas)


def _important_values_by_coord(
    important_values: dict[str, dict[str, Any]] | None,
) -> dict[tuple[int, int], str]:
    if important_values is None:
        return {}

    important_by_coord: dict[tuple[int, int], str] = {}
    for canonical_key in IMPORTANT_CANONICAL_KEYS:
        value_info = important_values.get(canonical_key)
        if not value_info:
            continue
        row_index = value_info.get("row_index")
        column_index = value_info.get("column_index")
        if row_index is None or column_index is None:
            continue
        important_by_coord[(int(row_index), int(column_index))] = str(
            value_info.get("debug_index", "")
        )
    return important_by_coord


def _fit_image(image: Any, max_width: int, max_height: int) -> Any:
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    output = np.full((max_height, max_width, 3), 245, dtype=np.uint8)
    output[:new_height, :new_width] = resized
    return output


def _confidence_color(text: str, confidence: float | None) -> tuple[int, int, int]:
    if not text:
        return (160, 160, 160)
    if confidence is None:
        return (0, 0, 180)
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return (0, 0, 220)
    if confidence < 0.85:
        return (0, 165, 255)
    return (0, 150, 0)


def _put_wrapped_text(
    image: Any,
    text: str,
    origin: tuple[int, int],
    max_width: int,
    color: tuple[int, int, int],
    scale: float,
) -> None:
    x, y = origin
    words = text.split() or [text]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        candidate_width = cv2.getTextSize(
            candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )[0][0]
        if candidate_width <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    for line in lines[:2]:
        cv2.putText(
            image,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )
        y += int(24 * scale) + 8


def _run_method_1_cell_grid_ocr(
    table_image_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for table cell extraction.")

    pytesseract_module = _load_pytesseract()
    table_image = cv2.imread(str(table_image_path), cv2.IMREAD_COLOR)
    if table_image is None:
        raise RuntimeError(f"Could not read table image: {table_image_path}")

    x_lines, y_lines = _detect_grid_lines(table_image)
    grid = _crop_every_cell(
        table_image=table_image,
        x_lines=x_lines,
        y_lines=y_lines,
        pytesseract_module=pytesseract_module,
    )
    table_tokens = _run_whole_table_ocr(table_image_path, pytesseract_module)
    _assign_whole_table_tokens_to_cells(grid, x_lines, y_lines, table_tokens)
    column_headers = _build_column_headers(grid)
    row_labels = _build_row_labels(grid)
    _apply_canonical_labels(grid, column_headers, row_labels)
    _refine_known_format_cells(
        grid,
        column_headers,
        row_labels,
        pytesseract_module,
    )
    required_values = _build_required_values(
        grid=grid,
        column_headers=column_headers,
        row_labels=row_labels,
        method_dir=output_dir,
    )
    has_post_section = _has_post_section(column_headers)

    extracted_table_csv = output_dir / "extracted_table.csv"
    important_values_csv = output_dir / "important_values.csv"
    extraction_debug_png = output_dir / "extraction_debug.png"

    important_values_wide_csv = output_dir / "important_values_wide.csv"
    cell_details_csv = output_dir / "cell_details.csv"

    _write_extracted_table_csv(extracted_table_csv, grid, column_headers, row_labels)
    _write_important_values_csv(important_values_csv, required_values)
    _write_important_values_wide_csv(important_values_wide_csv, required_values, has_post_section)
    _write_cell_details_csv(cell_details_csv, grid, column_headers, row_labels, required_values, output_dir)
    _draw_cell_ocr_debug(
        extraction_debug_png,
        grid,
        column_headers,
        row_labels,
        important_values=required_values,
    )

    summary = {
        "method": METHOD_1,
        "status": "completed",
        "created_at": _now_iso(),
        "description": "OpenCV grid detection, per-cell crops, and per-cell Tesseract OCR.",
        "table_image_path": str(table_image_path),
        "row_count": len(grid),
        "column_count": len(grid[0]) if grid else 0,
        "cell_count": sum(len(row) for row in grid),
        "whole_table_token_count": len(table_tokens),
        "x_lines": x_lines,
        "y_lines": y_lines,
        "column_headers": column_headers,
        "row_labels": row_labels,
        "has_post_section": has_post_section,
        "important_found": [
            key
            for key, value in required_values.items()
            if value["status"] in {"found", "low_confidence"}
        ],
        "important_missing": [
            key for key, value in required_values.items() if value["status"] == "missing"
        ],
        "required_found": [
            key
            for key, value in required_values.items()
            if value["status"] in {"found", "low_confidence"}
        ],
        "required_missing": [
            key for key, value in required_values.items() if value["status"] == "missing"
        ],
        "outputs": {
            "extracted_table_csv": _relative_path(extracted_table_csv, output_dir),
            "important_values_csv": _relative_path(important_values_csv, output_dir),
            "important_values_wide_csv": _relative_path(important_values_wide_csv, output_dir),
            "cell_details_csv": _relative_path(cell_details_csv, output_dir),
            "extraction_debug_png": _relative_path(extraction_debug_png, output_dir),
        },
    }
    return {
        "summary": summary,
        "required_values": required_values,
    }


def run_table_value_extraction_experiments(
    case_dir: Path,
    table_image_path: Path,
) -> dict[str, Any]:
    """Run the single clean table-value extraction experiment."""
    resolved_case_dir = validate_case_folder(case_dir)
    resolved_table_image_path = validate_table_image_path(table_image_path)

    experiment_dir = resolved_case_dir / "table_experiments"
    _clean_experiment_dir(experiment_dir)

    method_dir = experiment_dir / METHOD_1
    method_dir.mkdir(parents=True, exist_ok=True)
    result = _run_method_1_cell_grid_ocr(
        table_image_path=resolved_table_image_path,
        output_dir=method_dir,
    )

    summary = {
        "status": "completed",
        "created_at": _now_iso(),
        "case_dir": str(resolved_case_dir),
        "table_image_path": str(resolved_table_image_path),
        "experiment_dir": str(experiment_dir),
        "method": result["summary"],
        "important_values": result["required_values"],
        "required_values": result["required_values"],
    }
    return summary


def extract_table_values(
    table_image_path: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract spirometry values from a single selected table crop.

    This is the clean production entry point used by the extraction orchestrator and
    the PySide6 app once a table image has been selected. It runs the proven
    ``method_1_cell_grid_ocr`` pipeline and writes the standard artifacts
    (``extracted_table.csv``, ``important_values.csv``, ``important_values_wide.csv``,
    ``cell_details.csv``, ``extraction_debug.png``) into ``output_dir``.

    Args:
        table_image_path: PNG crop of the table to read.
        output_dir: Where artifacts are written. Defaults to a
            ``table_experiments/method_1_cell_grid_ocr/<table_stem>`` folder next to
            the image's ``all_images`` directory.

    Returns:
        A summary dict with ``status``, ``created_at``, ``method`` (the method summary
        including output paths and row/column counts), and ``important_values`` (the
        eight canonical spirometry values keyed by :data:`IMPORTANT_CANONICAL_KEYS`).
    """
    resolved_table_image_path = validate_table_image_path(table_image_path)

    if output_dir is None:
        case_dir = resolved_table_image_path.parent.parent
        output_dir = (
            case_dir / "table_experiments" / METHOD_1 / resolved_table_image_path.stem
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    result = _run_method_1_cell_grid_ocr(
        table_image_path=resolved_table_image_path,
        output_dir=output_dir,
    )

    return {
        "status": "completed",
        "created_at": _now_iso(),
        "table_image_path": str(resolved_table_image_path),
        "output_dir": str(output_dir),
        "method": result["summary"],
        "important_values": result["required_values"],
        "required_values": result["required_values"],
    }


