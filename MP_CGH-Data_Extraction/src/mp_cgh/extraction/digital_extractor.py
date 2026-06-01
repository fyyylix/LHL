"""Fast-path text extraction for digitally-typeset spirometry PDF reports.

This module inserts into the pipeline **before** the image-rendering and OCR
steps.  When a PDF contains selectable embedded text (i.e. it was exported
from a digital reporting system rather than scanned), the spirometry values
can be read directly from the PDF text layer with perfect fidelity and zero
dependency on Tesseract or OpenCV.

Pipeline position
-----------------
Current (OCR path):
    PDF -> render pages to PNG -> detect table regions -> crop images -> OCR

New (digital fast path):
    PDF -> detect_pdf_type()
        "digital"  -> extract_spirometry_values_digital()  [this module]
        "scanned"  -> existing image/OCR path (table_extraction_experiments.py)
        "mixed"    -> try digital first; fall back to OCR for pages with no text

The caller decides which path to take based on the return value of
``detect_pdf_type``.  When the digital path succeeds (returns at least one
of the eight important values), the OCR path can be skipped entirely.  When
it finds zero values the caller must fall back.

Output compatibility
--------------------
``extract_spirometry_values_digital`` returns a dict whose ``"important_values"``
key maps canonical keys to the same record shape used by
``_build_required_values`` in table_extraction_experiments.py.  The
``"formatted_value"`` field in each record makes the output compatible with
``_write_important_values_wide_csv`` and ``table_extraction_batch_index.csv``
without any translation.

Usage
-----
    from pathlib import Path
    from mp_cgh.extraction.digital_extractor import (
        detect_pdf_type,
        extract_spirometry_values_digital,
    )

    pdf_type = detect_pdf_type(Path("report.pdf"))   # "digital" | "scanned" | "mixed"
    if pdf_type in ("digital", "mixed"):
        result = extract_spirometry_values_digital(Path("report.pdf"))
        if result["found_count"] > 0:
            # use result["important_values"] directly
            ...
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import fitz  # PyMuPDF


# ---------------------------------------------------------------------------
# Constants shared with table_extraction_experiments.py
# ---------------------------------------------------------------------------

IMPORTANT_CANONICAL_KEYS: list[str] = [
    "FVC_PRE_Z_SCORE",
    "FEV1_PRE_Z_SCORE",
    "FEV1_FVC_PRE_Z_SCORE",
    "FVC_POST_Z_SCORE",
    "FEV1_POST_Z_SCORE",
    "FEV1_FVC_POST_Z_SCORE",
    "FVC_POST_PERCENT_CHANGE",
    "FEV1_POST_PERCENT_CHANGE",
]

IMPORTANT_VALUE_SPECS: dict[str, dict[str, Any]] = {
    "FVC_PRE_Z_SCORE":       {"row": "FVC",     "column": "PRE_Z_SCORE",          "phase": "PRE",  "metric": "Z_SCORE",        "decimals": 2},
    "FEV1_PRE_Z_SCORE":      {"row": "FEV1",    "column": "PRE_Z_SCORE",          "phase": "PRE",  "metric": "Z_SCORE",        "decimals": 2},
    "FEV1_FVC_PRE_Z_SCORE":  {"row": "FEV1_FVC","column": "PRE_Z_SCORE",          "phase": "PRE",  "metric": "Z_SCORE",        "decimals": 2},
    "FVC_POST_Z_SCORE":      {"row": "FVC",     "column": "POST_Z_SCORE",         "phase": "POST", "metric": "Z_SCORE",        "decimals": 2},
    "FEV1_POST_Z_SCORE":     {"row": "FEV1",    "column": "POST_Z_SCORE",         "phase": "POST", "metric": "Z_SCORE",        "decimals": 2},
    "FEV1_FVC_POST_Z_SCORE": {"row": "FEV1_FVC","column": "POST_Z_SCORE",         "phase": "POST", "metric": "Z_SCORE",        "decimals": 2},
    "FVC_POST_PERCENT_CHANGE":  {"row": "FVC",  "column": "POST_PERCENT_CHANGE",  "phase": "POST", "metric": "PERCENT_CHANGE", "decimals": 1},
    "FEV1_POST_PERCENT_CHANGE": {"row": "FEV1", "column": "POST_PERCENT_CHANGE",  "phase": "POST", "metric": "PERCENT_CHANGE", "decimals": 1},
}

# Row specs: canonical name, human label, aliases used for fuzzy matching.
COMMON_ROW_SPECS: list[dict[str, Any]] = [
    {"canonical": "FVC",      "display": "FVC",      "aliases": ["FVC"]},
    {"canonical": "FEV1",     "display": "FEV1",     "aliases": ["FEV1", "FEVI", "FEV|", "FEV.1"]},
    {"canonical": "FEV1_FVC", "display": "FEV1/FVC", "aliases": ["FEV1/FVC", "FEVI/FVC", "FEV1IFVC", "FEV1-FVC", "FEV1/FVC%"]},
    {"canonical": "VC",       "display": "VC",       "aliases": ["VC"]},
    {"canonical": "FEV1_VC",  "display": "FEV1/VC",  "aliases": ["FEV1/VC", "FEVI/VC"]},
    {"canonical": "FEF25_75", "display": "FEF25-75%","aliases": ["FEF25-75%", "FEF25-75", "FEF2575", "FEF25/75"]},
    {"canonical": "PEF",      "display": "PEF",      "aliases": ["PEF"]},
    {"canonical": "MVV",      "display": "MVV",      "aliases": ["MVV"]},
]

ROW_DISPLAY_BY_CANONICAL: dict[str, str] = {
    str(spec["canonical"]): str(spec["display"]) for spec in COMMON_ROW_SPECS
}

# Minimum character-count on a page to call it "digital".
_DIGITAL_CHAR_THRESHOLD: int = 50

# Confidence assigned to every value extracted via the digital path.
# Digital extraction is deterministic (no OCR noise), so we report high
# confidence but deliberately keep it below 1.0 to leave room for
# structural-parsing errors.
_DIGITAL_CONFIDENCE: float = 0.97

# Value-range guards (mirrors _value_in_expected_range in experiments file).
_Z_SCORE_RANGE: tuple[float, float] = (-15.0, 15.0)
_PERCENT_CHANGE_RANGE: tuple[float, float] = (-100.0, 300.0)


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass
class _Word:
    """One word token returned by page.get_text("words")."""
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class _TextRow:
    """Words that share approximately the same vertical band."""
    y_center: float
    words: list[_Word] = field(default_factory=list)

    def sorted_words(self) -> list[_Word]:
        return sorted(self.words, key=lambda w: w.x0)

    def full_text(self) -> str:
        return " ".join(w.text for w in self.sorted_words())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_pdf_type(
    pdf_path: Path,
) -> Literal["digital", "scanned", "mixed"]:
    """Return whether a PDF's pages contain selectable embedded text.

    The classification is based on the raw character count returned by
    PyMuPDF's ``page.get_text()``.  A page is called *digital* when it has
    at least ``_DIGITAL_CHAR_THRESHOLD`` non-whitespace characters.

    Parameters
    ----------
    pdf_path:
        Absolute path to the PDF file.  Must exist and have a .pdf extension.

    Returns
    -------
    "digital"
        Every page has sufficient embedded text.
    "scanned"
        No page has sufficient embedded text.
    "mixed"
        Some pages have embedded text and others do not.

    Raises
    ------
    FileNotFoundError
        If ``pdf_path`` does not exist.
    ValueError
        If ``pdf_path`` is not a PDF file.
    """
    resolved = _validate_pdf_path(pdf_path)
    digital_pages: list[int] = []
    scanned_pages: list[int] = []

    with fitz.open(resolved) as doc:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            raw_text = page.get_text()
            char_count = len(raw_text.replace(" ", "").replace("\n", ""))
            if char_count >= _DIGITAL_CHAR_THRESHOLD:
                digital_pages.append(page_index)
            else:
                scanned_pages.append(page_index)

    if not digital_pages:
        return "scanned"
    if not scanned_pages:
        return "digital"
    return "mixed"


def extract_spirometry_values_digital(
    pdf_path: Path,
) -> dict[str, Any]:
    """Extract the eight important spirometry values from a digital PDF.

    This function reads the PDF's embedded text layer directly — no image
    rendering, no OCR.  It locates the spirometry results table by searching
    for characteristic keywords (FVC, FEV1, Z-Score) and then resolves each
    of the eight important canonical values by matching row labels and column
    headers to their canonical names.

    Parameters
    ----------
    pdf_path:
        Absolute path to the PDF file.

    Returns
    -------
    dict with keys:

    ``"method"``
        Always ``"digital_text"``.
    ``"status"``
        ``"completed"`` or ``"failed"``.
    ``"created_at"``
        ISO-8601 timestamp.
    ``"pdf_path"``
        Stringified resolved path of the input PDF.
    ``"found_count"``
        Number of important values successfully parsed (0-8).
    ``"has_post_section"``
        True when POST-phase values were found.
    ``"confidence"``
        Scalar confidence for the whole extraction (``_DIGITAL_CONFIDENCE``
        when at least one value was found, else 0.0).
    ``"important_values"``
        Dict mapping each canonical key to a value-record compatible with
        ``_build_required_values`` in table_extraction_experiments.py.
        Fields: canonical_key, value, formatted_value, confidence, status,
        phase, metric, row, row_label, column, column_label, raw_text.
    ``"error_message"``
        Present and non-empty only when ``"status"`` is ``"failed"``.

    Raises
    ------
    FileNotFoundError
        If ``pdf_path`` does not exist.
    ValueError
        If ``pdf_path`` is not a PDF file.
    """
    resolved = _validate_pdf_path(pdf_path)
    created_at = _now_iso()

    empty_important_values = _build_empty_important_values()

    try:
        words_by_page = _extract_words_by_page(resolved)
        table_words = _find_spirometry_table_words(words_by_page)

        if not table_words:
            # No spirometry table keywords found on any page — return empty.
            return _build_result(
                pdf_path=resolved,
                created_at=created_at,
                important_values=empty_important_values,
                has_post_section=False,
            )

        rows = _group_words_into_rows(table_words)
        column_map = _detect_column_layout(rows)
        important_values = _extract_important_values(rows, column_map)
        has_post = _result_has_post_section(important_values)

        return _build_result(
            pdf_path=resolved,
            created_at=created_at,
            important_values=important_values,
            has_post_section=has_post,
        )

    except Exception as exc:
        return {
            "method": "digital_text",
            "status": "failed",
            "created_at": created_at,
            "pdf_path": str(resolved),
            "found_count": 0,
            "has_post_section": False,
            "confidence": 0.0,
            "important_values": empty_important_values,
            "error_message": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# PDF validation (mirrors pdf_converter.py)
# ---------------------------------------------------------------------------

def _validate_pdf_path(pdf_path: Path) -> Path:
    resolved = pdf_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"PDF file does not exist: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"PDF path is not a file: {resolved}")
    if resolved.suffix.lower() != ".pdf":
        raise ValueError(f"Input file must have a .pdf extension: {resolved}")
    return resolved


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def _extract_words_by_page(pdf_path: Path) -> list[list[_Word]]:
    """Return one list of _Word objects per PDF page."""
    pages: list[list[_Word]] = []
    with fitz.open(pdf_path) as doc:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            # get_text("words") returns tuples:
            # (x0, y0, x1, y1, "word", block_no, line_no, word_no)
            raw_words = page.get_text("words")
            page_words: list[_Word] = []
            for raw in raw_words:
                text = str(raw[4]).strip()
                if text:
                    page_words.append(
                        _Word(
                            x0=float(raw[0]),
                            y0=float(raw[1]),
                            x1=float(raw[2]),
                            y1=float(raw[3]),
                            text=text,
                        )
                    )
            pages.append(page_words)
    return pages


# Spirometry-table anchor keywords.  At least two must appear on the same page
# for it to be considered the spirometry results table page.
_SPIRO_ANCHOR_KEYWORDS: frozenset[str] = frozenset({
    "FVC", "FEV1", "FEV", "Z-SCORE", "ZSCORE", "Z SCORE",
    "PRE", "POST", "BEST", "%PRED",
})

# Minimum number of anchor keywords that must be present.
_MIN_ANCHOR_COUNT: int = 2


def _find_spirometry_table_words(words_by_page: list[list[_Word]]) -> list[_Word]:
    """Return all words from the page most likely to contain the results table.

    The page is selected by counting how many of the ``_SPIRO_ANCHOR_KEYWORDS``
    appear in its text (case-insensitive).  If no page meets the minimum
    threshold, an empty list is returned.
    """
    best_page_words: list[_Word] = []
    best_score = 0

    for page_words in words_by_page:
        upper_texts = {w.text.upper().strip(".,;:()[]") for w in page_words}
        score = sum(
            1 for kw in _SPIRO_ANCHOR_KEYWORDS
            if any(kw in t for t in upper_texts)
        )
        if score > best_score:
            best_score = score
            best_page_words = page_words

    if best_score < _MIN_ANCHOR_COUNT:
        return []
    return best_page_words


# ---------------------------------------------------------------------------
# Row grouping
# ---------------------------------------------------------------------------

# Two words are in the same text row when their vertical centers are within
# this many PDF points of each other.
_ROW_Y_TOLERANCE: float = 6.0


def _group_words_into_rows(words: list[_Word]) -> list[_TextRow]:
    """Group words that share approximately the same y-coordinate into rows.

    Words are sorted by y-center then x-position before grouping so that the
    resulting rows read left-to-right, top-to-bottom.
    """
    sorted_words = sorted(words, key=lambda w: (w.cy, w.x0))
    rows: list[_TextRow] = []

    for word in sorted_words:
        placed = False
        # Walk backwards through recent rows — spirometry tables are compact.
        for row in reversed(rows[-8:]):
            if abs(word.cy - row.y_center) <= _ROW_Y_TOLERANCE:
                row.words.append(word)
                # Update running average y-center.
                row.y_center = sum(w.cy for w in row.words) / len(row.words)
                placed = True
                break
        if not placed:
            rows.append(_TextRow(y_center=word.cy, words=[word]))

    # Re-sort by y_center in case words arrived out of order.
    rows.sort(key=lambda r: r.y_center)
    return rows


# ---------------------------------------------------------------------------
# Column layout detection
# ---------------------------------------------------------------------------

@dataclass
class _ColumnLayout:
    """Maps canonical column names to approximate x-ranges in PDF points."""
    # Each entry: column_name -> (x_min, x_max)
    columns: dict[str, tuple[float, float]] = field(default_factory=dict)

    def column_for_x(self, x: float) -> str | None:
        for col_name, (x_min, x_max) in self.columns.items():
            if x_min <= x <= x_max:
                return col_name
        return None


# Header patterns for column detection.
# Each tuple: (regex_pattern, canonical_column_name)
_COLUMN_HEADER_PATTERNS: list[tuple[str, str]] = [
    # POST best / POST BEST must come before PRE to avoid partial match
    (r"POST[-\s]?BEST|POST\s+B\.?E\.?S\.?T", "POST_BEST"),
    (r"PRE[-\s]?BEST|PRE\s+B\.?E\.?S\.?T",   "PRE_BEST"),
    # Z-score variants (very common in CGH reports)
    (r"Z[-\s]?SCORE|ZSCORE|Z\.SCORE",         "Z_SCORE"),
    # Percent change
    (r"%\s*CH[GN]|%CHANGE|CHG|CHANGE",        "PERCENT_CHANGE"),
    # % Predicted
    (r"%\s*PRED|%\s*PREDICTED|\%PRED",        "PERCENT_PRED"),
    # LLN
    (r"\bLLN\b",                               "LLN"),
    # Predicted (standalone)
    (r"\bPRED(?:ICTED)?\b",                   "PRED"),
]

# How wide (in PDF points) to extend a column region on each side of the
# detected header word center.
_COLUMN_HALF_WIDTH: float = 55.0


def _detect_column_layout(rows: list[_TextRow]) -> _ColumnLayout:
    """Identify column positions from header rows near the top of the table.

    Strategy
    --------
    1. Scan the first several rows for words matching column-header patterns.
    2. Use each match's x-position as the column center; assign a symmetric
       x-range of ±``_COLUMN_HALF_WIDTH`` points.
    3. When both a raw Z_SCORE header and explicit PRE/POST context appear
       in the same cluster of header rows, promote Z_SCORE to PRE_Z_SCORE
       or POST_Z_SCORE.

    The layout is intentionally permissive — partially overlapping column
    ranges are acceptable because the row-label match already constrains
    which row we are reading from.
    """
    layout = _ColumnLayout()

    # Only search the first 20% of rows or 10 rows, whichever is larger,
    # to avoid picking up data-row noise.
    header_scan_count = max(10, len(rows) // 5)
    header_rows = rows[:header_scan_count]

    # Collect raw column detections: (canonical_name, x_center, y_center)
    raw_detections: list[tuple[str, float, float]] = []
    for row in header_rows:
        for word in row.words:
            upper = word.text.upper().strip(".,;:()[]")
            for pattern, col_name in _COLUMN_HEADER_PATTERNS:
                if re.search(pattern, upper):
                    raw_detections.append((col_name, word.cx, row.y_center))
                    break  # one match per word

    if not raw_detections:
        # Fallback: try a whole-page keyword scan for column positions.
        raw_detections = _fallback_column_scan(rows)

    # Resolve PRE/POST context for bare Z_SCORE/PERCENT_CHANGE detections.
    resolved = _resolve_pre_post_columns(raw_detections, header_rows)

    # Build the layout dict.
    # When the same canonical column name appears multiple times (e.g. two
    # "Z-Score" labels are both resolved to PRE_Z_SCORE or POST_Z_SCORE),
    # we accept the first occurrence and skip subsequent duplicate x-ranges
    # to avoid overwriting a correctly resolved column.
    for col_name, x_center, _ in resolved:
        if col_name not in layout.columns:
            layout.columns[col_name] = (
                x_center - _COLUMN_HALF_WIDTH,
                x_center + _COLUMN_HALF_WIDTH,
            )

    return layout


def _fallback_column_scan(rows: list[_TextRow]) -> list[tuple[str, float, float]]:
    """Scan all rows when no headers were found in the first block."""
    detections: list[tuple[str, float, float]] = []
    for row in rows:
        for word in row.words:
            upper = word.text.upper().strip(".,;:()[]")
            for pattern, col_name in _COLUMN_HEADER_PATTERNS:
                if re.search(pattern, upper):
                    detections.append((col_name, word.cx, row.y_center))
                    break
    return detections


def _resolve_pre_post_columns(
    detections: list[tuple[str, float, float]],
    header_rows: list[_TextRow],
) -> list[tuple[str, float, float]]:
    """Promote bare Z_SCORE/PERCENT_CHANGE columns to PRE_/POST_ variants.

    Hospital spirometry reports typically have a two-level header:
      Row 1: "PRE"  (some blank cells)  "POST"
      Row 2: "Best" "%Pred" "Z-Score"   "Best" "%Pred" "Z-Score" "%CHG"

    Strategy
    --------
    We find the x-position of the POST group boundary using any of these
    markers (whichever appears):

    1. A "POST" label word in the header rows.
    2. A "POST_BEST" column detection in the detections list.

    Everything to the left of that boundary is PRE; everything at or to the
    right is POST.  When no POST boundary can be found at all, the midpoint
    of all detections of the same type is used as the separator.

    This approach is more reliable than nearest-distance matching because
    "PRE" labels in CGH reports often appear far to the left, making all
    z-score columns appear closer to POST.
    """
    # Find the POST boundary x-position.
    post_boundary_x: float | None = _find_post_boundary_x(detections, header_rows)

    # Separate ambiguous column types by the boundary.
    ambiguous_types = {
        "Z_SCORE":        ("PRE_Z_SCORE",           "POST_Z_SCORE"),
        "PERCENT_CHANGE": ("PRE_PERCENT_CHANGE",     "POST_PERCENT_CHANGE"),
        "PERCENT_PRED":   ("PRE_PERCENT_PRED",       "POST_PERCENT_PRED"),
        "BEST":           ("PRE_BEST",               "POST_BEST"),
    }

    resolved: list[tuple[str, float, float]] = []
    for col_name, x_center, y_center in detections:
        if col_name in ambiguous_types:
            pre_variant, post_variant = ambiguous_types[col_name]
            if post_boundary_x is None:
                # No POST boundary found at all — use median x of this
                # column type as a fallback separator.
                same_type_xs = sorted(
                    cx for name, cx, _ in detections if name == col_name
                )
                if len(same_type_xs) >= 2:
                    midpoint = (same_type_xs[0] + same_type_xs[-1]) / 2
                    resolved_name = post_variant if x_center >= midpoint else pre_variant
                else:
                    resolved_name = pre_variant
            else:
                resolved_name = post_variant if x_center >= post_boundary_x else pre_variant
            resolved.append((resolved_name, x_center, y_center))
        else:
            resolved.append((col_name, x_center, y_center))

    return resolved


def _find_post_boundary_x(
    detections: list[tuple[str, float, float]],
    header_rows: list[_TextRow],
) -> float | None:
    """Return the x-position that separates PRE and POST column groups.

    Tries these sources in order:
    1. The x-position of a "POST_BEST" detection (most reliable — it is an
       explicit "POST BEST" combined header that unambiguously marks the POST
       group start).
    2. The x-position of the word "POST" in the header rows.
    3. The midpoint between the left-most and right-most "POST"-associated
       detection when a "PRE_BEST" and a subsequent duplicate column exist.
    """
    # Source 1: explicit POST_BEST column detection.
    for col_name, x_center, _ in detections:
        if col_name == "POST_BEST":
            return x_center

    # Source 2: the word "POST" in the header rows.
    for row in header_rows:
        for word in row.words:
            upper = word.text.upper().strip(".,;:()[]")
            if upper == "POST":
                return word.cx

    # Source 3: if we have a PRE_BEST and the midpoint heuristic is used,
    # fall back to None and let the caller use the median split.
    return None


def _assign_phase_to_column(
    col_name: str,
    x_center: float,
    pre_x: float | None,
    post_x: float | None,
    pre_variant: str,
    post_variant: str,
) -> str:
    """Return PRE or POST variant name based on which phase header is closer."""
    if pre_x is None and post_x is None:
        return pre_variant
    if pre_x is None:
        return post_variant
    if post_x is None:
        return pre_variant
    if abs(x_center - pre_x) <= abs(x_center - post_x):
        return pre_variant
    return post_variant


# ---------------------------------------------------------------------------
# Important value extraction
# ---------------------------------------------------------------------------

def _extract_important_values(
    rows: list[_TextRow],
    column_map: _ColumnLayout,
) -> dict[str, dict[str, Any]]:
    """Build the important_values dict by scanning each text row.

    Algorithm
    ---------
    For every non-header text row:
      1. Identify the row label (first non-numeric word token).
      2. Match the row label to a canonical row via ``_canonical_row_label``.
      3. For each subsequent word in the row, determine which column it belongs
         to via ``column_map.column_for_x``.
      4. Parse the word as a float and assign it to the corresponding
         canonical key (e.g. FVC + PRE_Z_SCORE -> FVC_PRE_Z_SCORE).
    """
    important_values: dict[str, dict[str, Any]] = _build_empty_important_values()

    for row in rows:
        sorted_w = row.sorted_words()
        if not sorted_w:
            continue

        # The first word that looks like a row label (not purely numeric).
        label_word, remaining_words = _split_label_from_data(sorted_w)
        if label_word is None:
            continue

        canonical_row = _canonical_row_label(label_word.text)
        if canonical_row is None:
            continue

        # Walk data words and assign to columns.
        for word in remaining_words:
            col_name = column_map.column_for_x(word.cx)
            if col_name is None:
                # Column layout detection may have missed some columns.
                # Try a positional fallback before giving up.
                col_name = _positional_column_fallback(word, sorted_w, column_map)
            if col_name is None:
                continue

            canonical_key = _build_canonical_key(canonical_row, col_name)
            if canonical_key not in IMPORTANT_CANONICAL_KEYS:
                continue

            spec = IMPORTANT_VALUE_SPECS[canonical_key]
            parsed = _parse_spiro_float(word.text, spec["metric"])
            if parsed is None:
                continue

            # Only update if this slot is still empty (first valid hit wins).
            if important_values[canonical_key]["value"] is not None:
                continue

            formatted = _format_decimal(parsed, int(spec["decimals"]))
            important_values[canonical_key].update({
                "value": parsed,
                "formatted_value": formatted,
                "raw_text": word.text,
                "confidence": _DIGITAL_CONFIDENCE,
                "status": "found",
            })

    return important_values


def _split_label_from_data(
    words: list[_Word],
) -> tuple[_Word | None, list[_Word]]:
    """Return (label_word, remaining_data_words).

    The label word is the first word whose compact form matches a known row
    label.  Words before the first label match that are purely numeric are
    ignored (they might be line numbers or reference values).
    """
    for index, word in enumerate(words):
        compact = _compact_text(word.text)
        if not compact:
            continue
        # If it is purely numeric, skip — it is a data value, not a label.
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", compact):
            continue
        # Reject tiny single non-alpha tokens that are unlikely to be labels.
        if len(compact) < 2 and not compact.isalpha():
            continue
        # Check if this word (or its neighbourhood) looks like a row label.
        if _canonical_row_label(word.text) is not None:
            return word, words[index + 1:]
    return None, []


def _positional_column_fallback(
    word: _Word,
    row_words: list[_Word],
    column_map: _ColumnLayout,
) -> str | None:
    """Assign a column based on relative word position when the layout map
    did not yield a match.

    This handles the common case where the column layout was only partially
    detected.  If exactly one column is mapped and the word is to the right
    of all mapped column ranges, we check the known column order of common
    spirometry table formats.
    """
    if not column_map.columns:
        return None

    # Find data words in this row that do have a column assignment.
    assigned_x: list[tuple[float, str]] = []
    for rw in row_words:
        col = column_map.column_for_x(rw.cx)
        if col is not None:
            assigned_x.append((rw.cx, col))

    if not assigned_x:
        return None

    assigned_x.sort(key=lambda pair: pair[0])
    rightmost_x, rightmost_col = assigned_x[-1]

    if word.cx > rightmost_x:
        # The word is to the right of the last known column.
        # Common trailing column in CGH reports is POST_PERCENT_CHANGE.
        if "POST_Z_SCORE" in rightmost_col or "POST_BEST" in rightmost_col:
            return "POST_PERCENT_CHANGE"

    return None


# ---------------------------------------------------------------------------
# Row label matching (mirrors table_extraction_experiments.py)
# ---------------------------------------------------------------------------

def _compact_text(raw: str | None) -> str:
    if raw is None:
        return ""
    text = raw.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split()).strip().upper()
    text = text.replace("|", "I").replace(" ", "")
    return re.sub(r"[^A-Z0-9%/.-]", "", text)


def _row_match_key(raw_label: str | None) -> str:
    compact = _compact_text(raw_label)
    if not compact:
        return ""
    compact = compact.replace("FEVI", "FEV1").replace("FEV|", "FEV1")
    return re.sub(r"[^A-Z0-9]", "", compact)


def _canonical_row_label(raw_label: str) -> str | None:
    """Return the canonical row name for a raw label string, or None.

    Exact alias matching is tried first; fuzzy matching via SequenceMatcher
    is used as a fallback (threshold >= 0.86, matching the original module).
    """
    label_key = _row_match_key(raw_label)
    if not label_key:
        return None

    # Exact match pass.
    for spec in COMMON_ROW_SPECS:
        for alias in spec["aliases"]:
            if label_key == _row_match_key(str(alias)):
                return str(spec["canonical"])

    # Fuzzy match pass.
    best_canonical: str | None = None
    best_score = 0.0
    for spec in COMMON_ROW_SPECS:
        for alias in spec["aliases"]:
            alias_key = _row_match_key(str(alias))
            score = SequenceMatcher(None, label_key, alias_key).ratio()
            if score > best_score:
                best_score = score
                best_canonical = str(spec["canonical"])

    if best_score >= 0.86:
        return best_canonical
    return None


# ---------------------------------------------------------------------------
# Column-to-canonical-key mapping
# ---------------------------------------------------------------------------

# Maps (row_canonical, column_canonical) -> important canonical key.
_KEY_MAP: dict[tuple[str, str], str] = {
    ("FVC",     "PRE_Z_SCORE"):         "FVC_PRE_Z_SCORE",
    ("FEV1",    "PRE_Z_SCORE"):         "FEV1_PRE_Z_SCORE",
    ("FEV1_FVC","PRE_Z_SCORE"):         "FEV1_FVC_PRE_Z_SCORE",
    ("FVC",     "POST_Z_SCORE"):        "FVC_POST_Z_SCORE",
    ("FEV1",    "POST_Z_SCORE"):        "FEV1_POST_Z_SCORE",
    ("FEV1_FVC","POST_Z_SCORE"):        "FEV1_FVC_POST_Z_SCORE",
    ("FVC",     "POST_PERCENT_CHANGE"): "FVC_POST_PERCENT_CHANGE",
    ("FEV1",    "POST_PERCENT_CHANGE"): "FEV1_POST_PERCENT_CHANGE",
}


def _build_canonical_key(canonical_row: str, col_name: str) -> str:
    """Return the full canonical key string or empty string if not tracked."""
    return _KEY_MAP.get((canonical_row, col_name), "")


# ---------------------------------------------------------------------------
# Numeric parsing
# ---------------------------------------------------------------------------

def _parse_spiro_float(raw: str, metric: str) -> float | None:
    """Parse a spirometry numeric value and range-check it.

    Handles common OCR/PDF encoding artefacts: em-dash as minus, comma as
    decimal separator.
    """
    cleaned = raw.strip()
    # Unicode minus signs used in some PDF encodings.
    cleaned = cleaned.replace("−", "-").replace("–", "-").replace("—", "-")
    cleaned = cleaned.replace(",", ".")
    # Remove stray percentage signs that sometimes attach to numbers.
    cleaned = cleaned.replace("%", "").strip()

    match = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if match is None:
        return None

    try:
        value = float(match.group(0))
    except ValueError:
        return None

    if metric == "Z_SCORE":
        lo, hi = _Z_SCORE_RANGE
    elif metric == "PERCENT_CHANGE":
        lo, hi = _PERCENT_CHANGE_RANGE
    else:
        lo, hi = (-1e9, 1e9)

    if not (lo <= value <= hi):
        return None
    return value


def _format_decimal(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


# ---------------------------------------------------------------------------
# Result assembly helpers
# ---------------------------------------------------------------------------

def _build_empty_important_values() -> dict[str, dict[str, Any]]:
    """Return the skeleton important_values dict with all slots empty."""
    result: dict[str, dict[str, Any]] = {}
    for debug_index, canonical_key in enumerate(IMPORTANT_CANONICAL_KEYS, start=1):
        spec = IMPORTANT_VALUE_SPECS[canonical_key]
        result[canonical_key] = {
            "debug_index": debug_index,
            "canonical_key": canonical_key,
            "status": "missing",
            "value": None,
            "formatted_value": "",
            "raw_text": "",
            "confidence": None,
            "row": spec["row"],
            "row_label": ROW_DISPLAY_BY_CANONICAL.get(spec["row"], spec["row"]),
            "column": spec["column"],
            "column_label": _column_display_label(spec["column"]),
            "phase": spec["phase"],
            "metric": spec["metric"],
            "expected_decimals": spec["decimals"],
        }
    return result


def _column_display_label(header: str) -> str:
    """Human-readable label for a canonical column name."""
    if header.endswith("_Z_SCORE"):
        return "Z-Score"
    if header.endswith("_PERCENT_CHANGE"):
        return "%CHG"
    if header.endswith("_PERCENT_PRED"):
        return "%Pred"
    if header.endswith("_BEST"):
        return f"{header.split('_', 1)[0]}-BEST"
    return header


def _result_has_post_section(important_values: dict[str, dict[str, Any]]) -> bool:
    post_keys = [k for k in IMPORTANT_CANONICAL_KEYS if "POST" in k]
    return any(
        important_values[k]["value"] is not None for k in post_keys
    )


def _build_result(
    pdf_path: Path,
    created_at: str,
    important_values: dict[str, dict[str, Any]],
    has_post_section: bool,
) -> dict[str, Any]:
    found_count = sum(
        1 for v in important_values.values() if v["value"] is not None
    )
    return {
        "method": "digital_text",
        "status": "completed",
        "created_at": created_at,
        "pdf_path": str(pdf_path),
        "found_count": found_count,
        "has_post_section": has_post_section,
        "confidence": _DIGITAL_CONFIDENCE if found_count > 0 else 0.0,
        "important_values": important_values,
    }


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# CLI / manual test block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Digital fast-path extractor for spirometry PDFs.",
    )
    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the PDF file to analyse.",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Only run detect_pdf_type and print the result.",
    )
    args = parser.parse_args()

    if not args.pdf_path.exists():
        print(f"ERROR: File not found: {args.pdf_path}", file=sys.stderr)
        sys.exit(1)

    pdf_type = detect_pdf_type(args.pdf_path)
    print(f"PDF type: {pdf_type}")

    if args.detect_only:
        sys.exit(0)

    result = extract_spirometry_values_digital(args.pdf_path)

    # Print a compact summary first.
    print(f"Status      : {result['status']}")
    print(f"Found values: {result['found_count']} / {len(IMPORTANT_CANONICAL_KEYS)}")
    print(f"Has POST    : {result['has_post_section']}")
    print(f"Confidence  : {result['confidence']}")
    if result.get("error_message"):
        print(f"Error       : {result['error_message']}")

    print("\nImportant values:")
    for key in IMPORTANT_CANONICAL_KEYS:
        info = result["important_values"][key]
        val = info["formatted_value"] or "<missing>"
        conf = info["confidence"]
        conf_str = f"  conf={conf:.3f}" if conf is not None else ""
        print(f"  {key:<35} {val}{conf_str}")

    print("\nFull JSON result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
