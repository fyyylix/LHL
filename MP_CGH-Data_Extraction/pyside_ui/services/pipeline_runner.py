"""Bridge between the PySide UI and the AirVital hybrid extraction/model pipeline.

Hybrid design (decided with the project owner):

* Extraction  - pages, table + FVL candidate crops, and the eight spirometry table
  VALUES come from the most-recent project package ``mp_cgh.extraction``
  (``src/mp_cgh/extraction``), via :func:`mp_cgh.extraction.extraction_main.run_extraction`.
* Candidate selection - which crop is the real table / FVL loop is chosen by the
  ResNet-18 candidate classifier in ``mp_cgh.classification`` using the checkpoint
  ``src/mp_cgh/classification/fvl_models/final_model.pth``. When that checkpoint is
  absent the pipeline degrades gracefully (OCR every table crop for values; FVL
  truncation is skipped until the model is supplied).
* Truncation prediction - expiratory / inspiratory truncation on the selected FVL crop
  is produced by the legacy graph model (``model_predicting/FVLPredict.py`` +
  ``graph_model/``).
* Clinical classification - pattern / severity / bronchodilator response are derived
  from the extracted z-scores by the legacy pure functions in
  ``extraction/v1_14_table_classify.py``.

The result/report shapes are kept compatible with the existing report PDF template.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from services import layout_templates, reports_store


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
# Legacy components reused by the hybrid pipeline.
LEGACY_EXTRACTION_DIR = PROJECT_ROOT / "extraction"          # v1_14_table_classify (pattern)
MODEL_PREDICTING_DIR = PROJECT_ROOT / "model_predicting"     # FVLPredict (truncation)
# Truncation weights: prefer the supplied FVL_classifier_*.pth.tar checkpoint, falling
# back to the legacy graph_model/ directory checkpoint.
_TRUNCATION_MODEL_FILE = MODEL_PREDICTING_DIR / "model" / "FVL_classifier_99_0.04.pth.tar"
GRAPH_MODEL_PATH = (
    _TRUNCATION_MODEL_FILE if _TRUNCATION_MODEL_FILE.exists() else PROJECT_ROOT / "graph_model"
)
# New candidate-selection classifier checkpoint (owner will supply this file).
CLASSIFIER_MODEL_PATH = (
    SRC_DIR / "mp_cgh" / "classification" / "fvl_models" / "final_model.pth"
)
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
PREDICTED_REPORTS_DIR = PROJECT_ROOT / "build" / "predicted_reports"
CONFIG_DIR = PROJECT_ROOT / "config"
APP_SETTINGS_PATH = CONFIG_DIR / "app_settings.json"
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.85
# Report logo: use the in-repo AirVital logo, falling back to the ASPS asset.
ASPS_PROJECT_ROOT = PROJECT_ROOT.parent / "ASPSpirometry-main"
_AIRVITAL_LOGO = PROJECT_ROOT / "pyside_ui" / "airvital_logo.png"
CGH_LOGO_PATH = (
    _AIRVITAL_LOGO if _AIRVITAL_LOGO.exists() else ASPS_PROJECT_ROOT / "assets" / "cgh_logo.png"
)

# Canonical important-value keys produced by both the digital and OCR value paths.
_Z_KEYS = {
    "fvc_pre": "FVC_PRE_Z_SCORE",
    "fev1_pre": "FEV1_PRE_Z_SCORE",
    "ratio_pre": "FEV1_FVC_PRE_Z_SCORE",
    "fvc_post": "FVC_POST_Z_SCORE",
    "fev1_post": "FEV1_POST_Z_SCORE",
    "ratio_post": "FEV1_FVC_POST_Z_SCORE",
    "pct_fvc": "FVC_POST_PERCENT_CHANGE",
    "pct_fev1": "FEV1_POST_PERCENT_CHANGE",
}

ProgressCallback = Callable[[str, int], None]
FileStatusCallback = Callable[[str, str], None]


@dataclass
class GeneratedReport:
    """Fields expected by the existing spirometry report PDF template."""

    source_path: str
    predicted_path: str
    status: str
    message: str = ""
    generated_at: datetime | None = None
    expiratory_truncation: bool | None = None
    inspiratory_truncation: bool | None = None
    exp_confidence: float | None = None
    insp_confidence: float | None = None
    classification: dict | None = None
    table_rows: list | None = None
    table_error: str = ""


def check_runtime_dependencies() -> list[str]:
    """Return missing *hard* runtime dependency messages.

    Model checkpoints are intentionally not treated as hard failures: the pipeline
    degrades gracefully (see module docstring), so their absence is surfaced via the
    per-case warnings instead of aborting the whole batch.
    """
    checks = [
        ("fitz", "PyMuPDF"),
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("PIL", "Pillow"),
        ("pytesseract", "pytesseract"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
    ]
    missing = []
    for module_name, package_name in checks:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)
    return missing


def _low_confidence_threshold() -> float:
    """Read the low-confidence threshold from config (default 0.85)."""
    try:
        data = json.loads(APP_SETTINGS_PATH.read_text(encoding="utf-8"))
        return float(data.get("low_confidence_threshold", DEFAULT_LOW_CONFIDENCE_THRESHOLD))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return DEFAULT_LOW_CONFIDENCE_THRESHOLD


def extract_candidates_for_batch(
    pdf_paths: list[Path],
    batch_name: str,
    progress_callback: ProgressCallback | None = None,
    file_status_callback: FileStatusCallback | None = None,
    template_name: str | None = None,
) -> dict:
    """Stage A: copy PDFs, detect candidate crops, and resolve each case.

    Each case is resolved to one of: ``template`` (a saved layout matched its crops),
    ``model`` (the candidate-selector model picked crops), or ``needs_review`` (the UI
    must ask the user to pick). No OCR/truncation happens here -- that is Stage C
    (:func:`finalize_case`).
    """
    if not pdf_paths:
        raise ValueError("No PDF files were selected.")

    missing = check_runtime_dependencies()
    if missing:
        raise RuntimeError(
            "Missing runtime dependencies: "
            + ", ".join(missing)
            + ". Resolve these before running extraction and prediction."
        )

    _emit_progress(progress_callback, "Preparing batch", 5)
    batch_id = _batch_id(batch_name)
    batch_root = RESULTS_DIR / batch_id
    input_dir = batch_root / "input_pdfs"
    input_dir.mkdir(parents=True, exist_ok=True)

    copied_records = _copy_pdfs(pdf_paths, input_dir, file_status_callback)

    # Point the in-process OCR (used at finalize time) at a Tesseract binary that may not
    # be on PATH; set it now so the env is ready when the user confirms a crop.
    tesseract_cmd = _find_tesseract_cmd()
    if tesseract_cmd:
        os.environ.setdefault("TESSERACT_CMD", tesseract_cmd)

    use_classifier = CLASSIFIER_MODEL_PATH.exists()

    cases = []
    total = len(copied_records)
    for index, record in enumerate(copied_records):
        source_pdf = record["source"]
        copied_pdf = record["copied"]
        _emit_progress(
            progress_callback,
            f"Detecting candidates in {copied_pdf.name}",
            min(15 + int(70 * index / max(1, total)), 85),
        )
        if file_status_callback is not None:
            file_status_callback(str(source_pdf), "Processing")

        cases.append(
            _detect_case_candidates(
                source_pdf=source_pdf,
                copied_pdf=copied_pdf,
                batch_id=batch_id,
                batch_name=batch_name,
                use_classifier=use_classifier,
                template_name=template_name,
            )
        )

    _emit_progress(progress_callback, "Candidates ready", 90)
    return {
        "batch_id": batch_id,
        "batch_root": str(batch_root),
        "input_dir": str(input_dir),
        "classifier_model_used": use_classifier,
        "cases": cases,
    }


def _detect_case_candidates(
    source_pdf: Path,
    copied_pdf: Path,
    batch_id: str,
    batch_name: str,
    use_classifier: bool,
    template_name: str | None = None,
) -> dict:
    """Run extraction for one PDF and resolve its crop selection (template/model/review)."""
    base = {
        "case_id": _sanitize_case_id(copied_pdf.stem),
        "source_pdf": str(source_pdf),
        "copied_pdf": str(copied_pdf),
        "batch_id": batch_id,
        "batch_name": batch_name,
    }
    try:
        extraction = _run_new_extraction(copied_pdf, batch_id, use_classifier)
    except Exception as exc:  # one bad PDF must not kill the batch
        return {**base, "resolution": "failed", "error": str(exc), "candidates": {"table": [], "fvl": []}}

    case_dir = Path(extraction["case_dir"]) if extraction.get("case_dir") else None
    candidates = _read_candidates(case_dir) if case_dir else {"table": [], "fvl": []}
    classification_block = extraction.get("classification") or {}

    selected_table = None
    selected_fvl = None
    template_name = None

    pool = candidates["all"]

    # 0) A specific template chosen for this batch takes precedence.
    if template_name:
        forced = layout_templates.apply_template(
            layout_templates.get_template(template_name), pool
        )
        if forced is not None:
            return {
                **base,
                "case_id": str(extraction.get("case_id") or base["case_id"]),
                "case_dir": str(case_dir) if case_dir else None,
                "page_image": _first_page_image(case_dir) if case_dir else None,
                "pdf_type": extraction.get("pdf_type"),
                "candidates": candidates,
                "resolution": "template",
                "selected_table": forced["table_candidate"],
                "selected_fvl": forced["fvl_candidate"],
                "template_name": (forced["template"] or {}).get("name"),
            }

    # 1) Template auto-match by position (IoU) against the full candidate pool.
    match = layout_templates.best_template_for_case(pool, pool)
    if match is not None:
        resolution = "template"
        selected_fvl = match["fvl_candidate"]
        selected_table = match["table_candidate"]
        template_name = (match["template"] or {}).get("name")
    else:
        # 2) Candidate-selector model picks (when final_model.pth is present). The model
        # may pick the loop/table from either detector set, so match the whole pool.
        model_fvl = _candidate_for_image(
            pool, (classification_block.get("selected_fvl") or {}).get("image")
        )
        model_table = _candidate_for_image(
            pool, (classification_block.get("selected_table") or {}).get("image")
        )
        if model_fvl or model_table:
            resolution = "model"
            selected_fvl = model_fvl
            selected_table = model_table
            if model_fvl is not None:
                model_fvl["confidence"] = (
                    classification_block.get("selected_fvl") or {}
                ).get("confidence")
            if model_table is not None:
                model_table["confidence"] = (
                    classification_block.get("selected_table") or {}
                ).get("confidence")
        else:
            # 3) Needs human review.
            resolution = "needs_review"

    return {
        **base,
        "case_id": str(extraction.get("case_id") or base["case_id"]),
        "case_dir": str(case_dir) if case_dir else None,
        "page_image": _first_page_image(case_dir) if case_dir else None,
        "pdf_type": extraction.get("pdf_type"),
        "candidates": candidates,
        "resolution": resolution,
        "selected_table": selected_table,
        "selected_fvl": selected_fvl,
        "template_name": template_name,
    }


def _ocr_table(selected_table: dict | None) -> tuple[dict | None, str | None]:
    """OCR a selected table crop -> (important_values, warning_or_None)."""
    if not (selected_table and selected_table.get("image")):
        return None, "No table crop selected; table values unavailable."
    try:
        _ensure_src_on_path()
        from mp_cgh.extraction.ocr_processor import extract_table_values

        ocr = extract_table_values(Path(selected_table["image"]))
        return ocr.get("important_values"), None
    except Exception as exc:  # noqa: BLE001 - surface as a warning
        return None, f"Table OCR failed: {exc}"


def _low_confidence_keys(important_values: dict | None, threshold: float | None = None) -> list[str]:
    """Return canonical keys whose extracted value has confidence below the threshold."""
    if not important_values:
        return []
    if threshold is None:
        threshold = _low_confidence_threshold()
    low = []
    for key, info in important_values.items():
        info = info or {}
        if info.get("value") is None:
            continue
        confidence = info.get("confidence")
        try:
            if confidence is not None and float(confidence) < threshold:
                low.append(key)
        except (TypeError, ValueError):
            continue
    return low


def _apply_value_overrides(important_values: dict | None, overrides: dict | None) -> dict | None:
    """Replace extracted values with user-entered corrections (confidence -> manual)."""
    if not important_values or not overrides:
        return important_values
    updated = dict(important_values)
    for key, raw in overrides.items():
        if key not in updated:
            continue
        info = dict(updated[key] or {})
        text = str(raw).strip()
        if text == "":
            info["value"] = None
        else:
            try:
                info["value"] = float(text)
            except ValueError:
                info["value"] = text
        info["confidence"] = 1.0
        info["status"] = "manual"
        updated[key] = info
    return updated


def analyze_case(
    case: dict,
    selected_table: dict | None = None,
    selected_fvl: dict | None = None,
) -> dict:
    """OCR the chosen table crop and flag low-confidence values (no report yet)."""
    selected_table = selected_table or case.get("selected_table")
    selected_fvl = selected_fvl or case.get("selected_fvl")
    important_values, ocr_warning = _ocr_table(selected_table)
    low_keys = _low_confidence_keys(important_values)
    result = dict(case)
    result.update(
        {
            "selected_table": selected_table,
            "selected_fvl": selected_fvl,
            "important_values": important_values,
            "low_value_keys": low_keys,
            "low_confidence": bool(low_keys),
            "ocr_warning": ocr_warning,
            "confidence_threshold": _low_confidence_threshold(),
        }
    )
    return result


def finalize_case(
    case: dict,
    selected_table: dict | None = None,
    selected_fvl: dict | None = None,
    important_values: dict | None = None,
    value_overrides: dict | None = None,
    *,
    save_template: bool = False,
    template_name: str | None = None,
) -> dict:
    """Stage C: classify, predict truncation, render report (OCR if not pre-supplied).

    ``important_values`` may be passed in (from :func:`analyze_case`) to avoid re-OCR;
    ``value_overrides`` (canonical_key -> corrected string) replace extracted values before
    classification. Optionally saves a layout template from the confirmed crop positions.
    """
    selected_table = selected_table or case.get("selected_table")
    selected_fvl = selected_fvl or case.get("selected_fvl")
    warnings: list[str] = []

    if important_values is None:
        important_values, ocr_warning = _ocr_table(selected_table)
        if ocr_warning:
            warnings.append(ocr_warning)
    if value_overrides:
        important_values = _apply_value_overrides(important_values, value_overrides)

    pattern_classification = _classify_pattern(important_values) if important_values else None

    fvl_prediction = None
    if selected_fvl and selected_fvl.get("image"):
        fvl_prediction = _predict_truncation(Path(selected_fvl["image"]))
        if fvl_prediction is None:
            warnings.append(
                "FVL truncation model returned no prediction "
                f"(graph_model present: {GRAPH_MODEL_PATH.exists()})."
            )
    else:
        warnings.append("No FVL crop selected; truncation unavailable.")

    case_id = str(case.get("case_id") or "case")
    result_case = {
        "case_id": case_id,
        "source_pdf": case.get("source_pdf", ""),
        "copied_pdf": case.get("copied_pdf", ""),
        "pdf_type": case.get("pdf_type"),
        "resolution": case.get("resolution"),
        "warnings": warnings,
        "table_preview": _table_preview_rows(important_values, case_id),
        "classification": pattern_classification,
        "outputs": {
            "case_dir": case.get("case_dir"),
            "selected_table_image": (selected_table or {}).get("image"),
            "selected_fvl_image": (selected_fvl or {}).get("image"),
            "fvl_prediction": fvl_prediction,
        },
        "status": _case_status(
            has_values=bool(important_values),
            has_truncation=fvl_prediction is not None,
        ),
    }

    report = _generated_report_from_case(result_case)
    _render_report_pdf(report)
    result_case["outputs"]["report_pdf"] = str(report.predicted_path)

    reports_store.record_report(
        result_case,
        batch_id=str(case.get("batch_id", "")),
        batch_name=str(case.get("batch_name", "")),
    )

    if save_template and selected_fvl and selected_fvl.get("normalized_bbox"):
        template_path = layout_templates.save_template(
            name=template_name or case_id,
            page_index=selected_fvl.get("page_index"),
            fvl_bbox_norm=selected_fvl["normalized_bbox"],
            table_bbox_norm=(selected_table or {}).get("normalized_bbox"),
            source_case=case_id,
        )
        result_case["template_saved"] = str(template_path)

    return result_case


def run_airvital_pipeline(
    pdf_paths: list[Path],
    batch_name: str,
    progress_callback: ProgressCallback | None = None,
    file_status_callback: FileStatusCallback | None = None,
) -> dict:
    """Convenience headless runner: Stage A then Stage C for every case.

    Cases that are not auto-resolved (no template, no model) fall back to a largest-area
    heuristic so a report still renders without a UI. The interactive UI uses
    :func:`extract_candidates_for_batch` + :func:`finalize_case` directly instead.
    """
    extraction = extract_candidates_for_batch(
        pdf_paths, batch_name, progress_callback, file_status_callback
    )
    batch_root = Path(extraction["batch_root"])

    cases = []
    for case in extraction["cases"]:
        if case.get("resolution") == "failed":
            cases.append(
                {
                    "case_id": case["case_id"],
                    "source_pdf": case["source_pdf"],
                    "status": "failed",
                    "warnings": [f"Extraction crashed: {case.get('error')}"],
                    "outputs": {},
                    "table_preview": [],
                    "classification": None,
                }
            )
            if file_status_callback is not None:
                file_status_callback(case["source_pdf"], "Failed")
            continue

        selected_table = case.get("selected_table") or _largest_candidate(case["candidates"]["table"])
        selected_fvl = case.get("selected_fvl") or _largest_candidate(case["candidates"]["fvl"])
        finalized = finalize_case(case, selected_table, selected_fvl)
        cases.append(finalized)
        if file_status_callback is not None:
            ui_status = "Completed" if finalized["status"] in {"completed", "partial"} else "Failed"
            file_status_callback(case["source_pdf"], ui_status)

    _emit_progress(progress_callback, "Collecting outputs", 95)
    report_pdfs = [c["outputs"].get("report_pdf") for c in cases if c.get("outputs", {}).get("report_pdf")]
    summary = {
        "status": _summary_status(cases),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "batch_id": extraction["batch_id"],
        "input_dir": extraction["input_dir"],
        "output_dir": str(batch_root),
        "classifier_model_used": extraction["classifier_model_used"],
        "cases": cases,
        "report_pdfs": report_pdfs,
        "report_pdf": report_pdfs[0] if report_pdfs else None,
    }
    summary_path = batch_root / "pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["summary_path"] = str(summary_path)

    _emit_progress(progress_callback, "Completed", 100)
    return summary


# --------------------------------------------------------------------------------------
# New extraction (mp_cgh) invocation.
# --------------------------------------------------------------------------------------


def _ensure_src_on_path() -> None:
    src = str(SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def _run_new_extraction(pdf_path: Path, batch_id: str, use_classifier: bool) -> dict:
    """Call mp_cgh.extraction.extraction_main.run_extraction for one PDF."""
    _ensure_src_on_path()
    from mp_cgh.extraction.extraction_main import run_extraction

    return run_extraction(
        pdf_path=pdf_path,
        results_dir=RESULTS_DIR,
        dpi=300,
        batch_id=batch_id,
        use_classifier=use_classifier,
        classifier_model_path=CLASSIFIER_MODEL_PATH if use_classifier else None,
        # Without the selector model, OCR every table crop so values still extract.
        ocr_all_candidates=not use_classifier,
    )


def _extract_important_values(table_values: dict) -> dict | None:
    """Return the important-values dict from any run_extraction table-value shape."""
    if not table_values or table_values.get("status") != "completed":
        return None

    direct = table_values.get("important_values")
    if isinstance(direct, dict) and direct:
        return direct

    # ocr_all_candidates fallback: pick the table whose OCR yielded the most values.
    candidate_tables = table_values.get("tables") or []
    best: dict | None = None
    best_score = -1
    for entry in candidate_tables:
        values = entry.get("important_values")
        if not isinstance(values, dict):
            continue
        score = sum(1 for info in values.values() if (info or {}).get("value") is not None)
        if score > best_score:
            best_score = score
            best = values
    return best if best_score > 0 else None


def _value_of(important_values: dict, canonical_key: str) -> float | None:
    info = (important_values or {}).get(canonical_key) or {}
    raw = info.get("value")
    try:
        return None if raw is None else float(raw)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# Candidate-crop reading (from the detector's coordinate JSON files).
# --------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_coord_list(json_path: Path, list_key: str, id_key: str, case_dir: Path) -> list[dict]:
    """Normalize a detector coordinate file into UI/finalize candidate dicts."""
    data = _read_json(json_path) or {}
    items = []
    for raw in data.get(list_key, []) or []:
        image_rel = raw.get("image_file")
        image_abs = str((Path(case_dir) / image_rel).resolve()) if image_rel else None
        items.append(
            {
                "id": raw.get(id_key),
                "image": image_abs,
                "image_rel": image_rel,
                "page_index": raw.get("page_index"),
                "bbox": raw.get("bbox"),
                "normalized_bbox": raw.get("normalized_bbox"),
                "area": raw.get("area"),
            }
        )
    return items


def _read_candidates(case_dir: Path) -> dict:
    """Return candidate dicts for a case.

    The table and FVL detectors over-segment and overlap, and the classifier may pick the
    real loop/table from either set -- so ``all`` is the combined pool used for selection
    and the review UI, while ``table``/``fvl`` are kept for template IoU matching.
    """
    all_images = Path(case_dir) / "all_images"
    fvl = _load_coord_list(
        all_images / "coordinates.json", "candidates", "candidate_id", case_dir
    )
    table = _load_coord_list(
        all_images / "table_coordinates.json", "tables", "table_id", case_dir
    )
    return {"fvl": fvl, "table": table, "all": table + fvl}


def _first_page_image(case_dir: Path) -> str | None:
    """Return the page-2 image if present (where the FVL/table live), else any page."""
    page_dir = Path(case_dir) / "page_images"
    for name in ("1.png", "0.png"):
        candidate = page_dir / name
        if candidate.exists():
            return str(candidate)
    pages = sorted(page_dir.glob("*.png")) if page_dir.exists() else []
    return str(pages[0]) if pages else None


def _candidate_for_image(candidates: list[dict], image_path: str | None) -> dict | None:
    """Find the candidate dict whose crop matches an image path (model selection)."""
    if not image_path:
        return None
    target = Path(image_path)
    target_name = target.name
    for candidate in candidates:
        crop = candidate.get("image")
        if not crop:
            continue
        if Path(crop) == target or Path(crop).name == target_name:
            return candidate
    return None


def _largest_candidate(candidates: list[dict]) -> dict | None:
    """Pick the largest-area candidate (headless fallback when nothing else selects)."""
    usable = [c for c in candidates if c.get("image")]
    if not usable:
        return None
    return max(usable, key=lambda c: float(c.get("area") or 0.0))


# --------------------------------------------------------------------------------------
# Clinical pattern classification (legacy pure functions, fed from new z-scores).
# --------------------------------------------------------------------------------------


def _classify_pattern(important_values: dict, bmi: float | None = None) -> dict:
    """Derive pattern/severity/bronchodilator response from the extracted z-scores."""
    if str(LEGACY_EXTRACTION_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_EXTRACTION_DIR))
    import v1_14_table_classify as tc  # pure functions: classify_spirometry/report/check10pct

    fvc_pre = _value_of(important_values, _Z_KEYS["fvc_pre"])
    fev1_pre = _value_of(important_values, _Z_KEYS["fev1_pre"])
    ratio_pre = _value_of(important_values, _Z_KEYS["ratio_pre"])
    fvc_post = _value_of(important_values, _Z_KEYS["fvc_post"])
    fev1_post = _value_of(important_values, _Z_KEYS["fev1_post"])
    ratio_post = _value_of(important_values, _Z_KEYS["ratio_post"])
    pct_fvc = _value_of(important_values, _Z_KEYS["pct_fvc"])
    pct_fev1 = _value_of(important_values, _Z_KEYS["pct_fev1"])

    warnings: list[str] = []
    if None in (fvc_pre, fev1_pre, ratio_pre):
        warnings.append("Missing pre Z-scores for FVC/FEV1/FEV1-FVC.")
        pre_pattern, pre_severity = "Unknown", "unknown"
        pre_report = "Insufficient data to classify pre-bronchodilator spirometry."
    else:
        pre_pattern, pre_severity = tc.classify_spirometry(fvc_pre, fev1_pre, ratio_pre)
        pre_report = tc.report(pre_pattern, pre_severity, bmi)

    post_present = any(value is not None for value in (fvc_post, fev1_post, ratio_post))
    if not post_present:
        post_pattern, post_severity, post_report = "N/A", "n/a", ""
        combined = f"Spirometry demonstrates {pre_report}"
    elif None in (fvc_post, fev1_post, ratio_post):
        warnings.append("Partial post Z-scores present; classification may be unreliable.")
        post_pattern, post_severity = "Unknown", "unknown"
        post_report = "Insufficient data to classify post-bronchodilator spirometry."
        combined = f"Pre- bronchodilator spirometry demonstrates {pre_report}"
    else:
        post_pattern, post_severity = tc.classify_spirometry(fvc_post, fev1_post, ratio_post)
        post_report = tc.report(post_pattern, post_severity, bmi)
        if pre_pattern == post_pattern and pre_severity == post_severity:
            combined = f"Both pre- and post- bronchodilator spirometry demonstrate {pre_report}"
        else:
            combined = (
                f"Pre- bronchodilator spirometry demonstrates {pre_report}\n"
                f"Post- bronchodilator spirometry demonstrates {post_report}"
            )

    bronchodilator = tc.check10pct([pct_fvc, pct_fev1])

    return {
        "pre_fvc_z": fvc_pre,
        "pre_fev1_z": fev1_pre,
        "pre_ratio_z": ratio_pre,
        "post_fvc_z": fvc_post,
        "post_fev1_z": fev1_post,
        "post_ratio_z": ratio_post,
        "pct_chg_fvc": pct_fvc,
        "pct_chg_fev1": pct_fev1,
        "pre_pattern": pre_pattern,
        "pre_severity": pre_severity,
        "post_pattern": post_pattern,
        "post_severity": post_severity,
        "report_pre": pre_report,
        "report_post": post_report,
        "report_combined": combined,
        "bronchodilator_response": bronchodilator,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------------------
# Truncation prediction (legacy graph_model) on the selected FVL crop.
# --------------------------------------------------------------------------------------


def _predict_truncation(fvl_image_path: Path) -> dict | None:
    """Run the legacy graph model on one FVL crop and return labels/probabilities."""
    if not fvl_image_path or not Path(fvl_image_path).exists():
        return None
    if not GRAPH_MODEL_PATH.exists():
        return None

    if str(MODEL_PREDICTING_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_PREDICTING_DIR))
    from FVLPredict import predict_from_directory

    temp_dir = Path(tempfile.mkdtemp(prefix="airvital_fvl_"))
    try:
        # FVLPredict's dataset globs "*_flow_loop.png"; name the crop accordingly.
        staged = temp_dir / "case_flow_loop.png"
        shutil.copy2(fvl_image_path, staged)
        labels, probabilities, _names = predict_from_directory(
            temp_dir, model_path=GRAPH_MODEL_PATH
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    if labels is None or len(labels) == 0:
        return None
    return {
        "labels": [float(value) for value in labels[0]],
        "probabilities": [float(value) for value in probabilities[0]],
    }


# --------------------------------------------------------------------------------------
# Report-facing helpers (kept compatible with the existing PDF template).
# --------------------------------------------------------------------------------------


def _table_preview_rows(important_values: dict | None, case_id: str) -> list[dict]:
    """Build legacy-shaped table rows (metric / Pre_Z-Score / Post_Z-Score / %CHG)."""
    if not important_values:
        return []

    def fmt(value: float | None) -> str:
        return "" if value is None else f"{value:.2f}"

    rows = [
        {
            "case_id": case_id,
            "metric": "FVC",
            "Pre_Z-Score": fmt(_value_of(important_values, _Z_KEYS["fvc_pre"])),
            "Post_Z-Score": fmt(_value_of(important_values, _Z_KEYS["fvc_post"])),
            "%CHG": fmt(_value_of(important_values, _Z_KEYS["pct_fvc"])),
        },
        {
            "case_id": case_id,
            "metric": "FEV1",
            "Pre_Z-Score": fmt(_value_of(important_values, _Z_KEYS["fev1_pre"])),
            "Post_Z-Score": fmt(_value_of(important_values, _Z_KEYS["fev1_post"])),
            "%CHG": fmt(_value_of(important_values, _Z_KEYS["pct_fev1"])),
        },
        {
            "case_id": case_id,
            "metric": "FEV1/FVC",
            "Pre_Z-Score": fmt(_value_of(important_values, _Z_KEYS["ratio_pre"])),
            "Post_Z-Score": fmt(_value_of(important_values, _Z_KEYS["ratio_post"])),
            "%CHG": "",
        },
    ]
    return rows


def _summary_status(cases: list[dict]) -> str:
    """Return the batch-level status from case statuses."""
    if not cases:
        return "failed"
    statuses = {str(case.get("status")) for case in cases}
    if statuses == {"completed"}:
        return "completed"
    if statuses.intersection({"completed", "partial"}):
        return "completed_with_warnings"
    return "failed"


def _case_status(*, has_values: bool, has_truncation: bool) -> str:
    """Completed needs both table values and a truncation prediction; else partial."""
    if has_values and has_truncation:
        return "completed"
    if has_values or has_truncation:
        return "partial"
    return "failed"


def _emit_progress(callback: ProgressCallback | None, message: str, percent: int) -> None:
    if callback is not None:
        callback(message, percent)


def _batch_id(batch_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_name = _safe_name(batch_name) or "upload_batch"
    return f"{timestamp}_{clean_name}"


def _safe_name(raw: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())
    return clean.strip("._-")[:80]


def _sanitize_case_id(stem: str) -> str:
    return re.sub(r"\s+", "_", (stem or "").strip())


def _copy_pdfs(
    pdf_paths: list[Path],
    input_dir: Path,
    file_status_callback: FileStatusCallback | None,
) -> list[dict[str, Path]]:
    copied = []
    seen_sources = set()
    for source_path in pdf_paths:
        source_path = Path(source_path).expanduser().resolve()
        if source_path in seen_sources:
            continue
        seen_sources.add(source_path)

        if not source_path.exists():
            raise FileNotFoundError(f"PDF file does not exist: {source_path}")
        if source_path.suffix.lower() != ".pdf":
            continue

        destination = _available_destination(input_dir, source_path.name)
        shutil.copy2(source_path, destination)
        copied.append({"source": source_path, "copied": destination})
        if file_status_callback is not None:
            file_status_callback(str(source_path), "Processing")

    if not copied:
        raise ValueError("No PDF files were found in the selected paths.")
    return copied


def _available_destination(folder: Path, file_name: str) -> Path:
    destination = folder / file_name
    if not destination.exists():
        return destination

    stem = destination.stem
    suffix = destination.suffix
    counter = 1
    while True:
        candidate = folder / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _find_tesseract_cmd() -> str | None:
    """Locate the Tesseract OCR binary across common Windows install locations."""
    explicit = os.environ.get("TESSERACT_CMD") or os.environ.get("TESSERACT_EXE")
    if explicit and Path(explicit).exists():
        return explicit

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Tesseract-OCR"
        / "tesseract.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Tesseract-OCR"
        / "tesseract.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs"
        / "Tesseract-OCR"
        / "tesseract.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _generated_report_from_case(case: dict) -> GeneratedReport:
    outputs = case.get("outputs") or {}
    prediction = outputs.get("fvl_prediction") or {}
    labels = prediction.get("labels") or []
    probabilities = prediction.get("probabilities") or []

    exp_label = _prediction_bool(labels, 0)
    insp_label = _prediction_bool(labels, 1)
    exp_conf = _prediction_float(probabilities, 0)
    insp_conf = _prediction_float(probabilities, 1)

    table_error = "\n".join(str(warning) for warning in case.get("warnings", []))
    case_id = str(case.get("case_id") or Path(str(case.get("source_pdf", "report"))).stem)
    predicted_path = _build_predicted_path(PREDICTED_REPORTS_DIR, case_id)

    return GeneratedReport(
        source_path=str(case.get("source_pdf", "")),
        predicted_path=str(predicted_path),
        status="Completed" if case.get("status") in {"completed", "partial"} else "Failed",
        message="",
        generated_at=datetime.now(),
        expiratory_truncation=exp_label,
        inspiratory_truncation=insp_label,
        exp_confidence=exp_conf,
        insp_confidence=insp_conf,
        classification=case.get("classification"),
        table_rows=_key_table_rows(case.get("table_preview") or []),
        table_error=table_error,
    )


def _prediction_bool(values: list, index: int) -> bool | None:
    try:
        return bool(float(values[index]) >= 0.5)
    except (IndexError, TypeError, ValueError):
        return None


def _prediction_float(values: list, index: int) -> float | None:
    try:
        return float(values[index])
    except (IndexError, TypeError, ValueError):
        return None


def _key_table_rows(table_rows: list[dict]) -> list[dict]:
    rows = []
    for row in table_rows:
        metric = (row.get("metric") or "").strip()
        if metric in {"FVC", "FEV1", "FEV1/FVC"}:
            rows.append(
                {
                    "metric": metric,
                    "pre_z": row.get("Pre_Z-Score", ""),
                    "post_z": row.get("Post_Z-Score", ""),
                    "pct": row.get("%CHG", ""),
                }
            )
    return rows


def _build_predicted_path(output_dir: Path, base_name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_case_id(base_name)
    candidate = output_dir / f"{safe_name}_predicted.pdf"
    if not candidate.exists():
        return candidate

    index = 1
    while True:
        candidate = output_dir / f"{safe_name}_predicted_{index}.pdf"
        if not candidate.exists():
            return candidate
        index += 1


def _render_report_pdf(report: GeneratedReport) -> None:
    """Existing spirometry prediction PDF template from ASPS upload_page.py."""
    output_path = Path(report.predicted_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import fitz
    except Exception as exc:
        raise RuntimeError(f"PyMuPDF not available: {exc}") from exc

    exp_label = bool(report.expiratory_truncation)
    insp_label = bool(report.inspiratory_truncation)
    exp_conf = report.exp_confidence or 0.0
    insp_conf = report.insp_confidence or 0.0
    truncation_available = report.expiratory_truncation is not None

    if not truncation_available:
        overall = "FVL truncation not evaluated (candidate-classifier model unavailable)"
    elif exp_label and insp_label:
        overall = "Expiratory + Inspiratory truncation"
    elif exp_label:
        overall = "Expiratory truncation"
    elif insp_label:
        overall = "Inspiratory truncation"
    else:
        overall = "Normal"

    classification = report.classification or {}
    table_warning = report.table_error or ""
    if table_warning:
        table_warning = table_warning.splitlines()[0]

    document = fitz.open()
    page = document.new_page(width=595, height=842)

    margin = 40
    logo_h = 0

    if CGH_LOGO_PATH.exists():
        try:
            pix = fitz.Pixmap(str(CGH_LOGO_PATH))
            logo_w = 120
            logo_h = max(1, int(logo_w * pix.height / pix.width))
            if logo_h > 50:
                logo_h = 50
                logo_w = max(1, int(logo_h * pix.width / pix.height))
            logo_rect = fitz.Rect(margin, 30, margin + logo_w, 30 + logo_h)
            page.insert_image(logo_rect, filename=str(CGH_LOGO_PATH))
        except Exception:
            logo_h = 0

    header_top = 30 + (logo_h + 16 if logo_h else 0)
    header_height = 60
    header_left = margin
    header_width = 555 - margin
    header_rect = fitz.Rect(header_left, header_top, header_width, header_top + header_height)
    page.draw_rect(header_rect, color=(0.82, 0.90, 0.97), width=1)
    page.insert_text((header_left + 8, header_top + 22), "SPIROMETRY PREDICTION REPORT", fontsize=14, fontname="helv")
    page.insert_text((header_left + 8, header_top + 42), "Doctor in-charge: Dr Kundan", fontsize=11, fontname="helv")

    body_top = header_top + header_height + 20

    content_width = 555 - (margin + 10) - 10  # text area inside the section box

    def wrap_line(text, fontsize=11, fontname="helv"):
        """Word-wrap a string (honouring embedded newlines) to the section width."""
        wrapped = []
        for raw in str(text).split("\n"):
            words = raw.split(" ")
            current = ""
            for word in words:
                trial = word if not current else f"{current} {word}"
                if fitz.get_text_length(trial, fontname=fontname, fontsize=fontsize) <= content_width:
                    current = trial
                else:
                    if current:
                        wrapped.append(current)
                    current = word
            wrapped.append(current)
        return wrapped or [""]

    def draw_section(y_start, title, body_lines):
        wrapped_lines = []
        for line in body_lines:
            wrapped_lines.extend(wrap_line(line))
        height = 18 + len(wrapped_lines) * 14 + 12
        rect = fitz.Rect(margin, y_start, 555, y_start + height)
        page.draw_rect(rect, color=(0.82, 0.90, 0.97), width=1)
        page.insert_text((margin + 8, y_start + 16), title, fontsize=12, fontname="helv")
        y_text = y_start + 30
        for line in wrapped_lines:
            page.insert_text((margin + 10, y_text), line, fontsize=11, fontname="helv")
            y_text += 14
        return y_start + height + 14

    def draw_table(y_start, title, headers, rows):
        """Render a real bordered table (header + rows) and return the new y."""
        page.insert_text((margin + 8, y_start + 14), title, fontsize=12, fontname="helv")
        top = y_start + 22
        col_widths = [150, 125, 125, 115]
        col_x = [margin]
        for width in col_widths:
            col_x.append(col_x[-1] + width)
        table_right = col_x[-1]
        header_h = 22
        row_h = 20
        total_h = header_h + len(rows) * row_h

        page.draw_rect(
            fitz.Rect(margin, top, table_right, top + header_h),
            color=(0.6, 0.7, 0.82),
            fill=(0.88, 0.93, 0.98),
            width=0.8,
        )
        for index, head in enumerate(headers):
            page.insert_text((col_x[index] + 6, top + 15), str(head), fontsize=10, fontname="helv")
        for row_index, cells in enumerate(rows):
            row_y = top + header_h + row_index * row_h
            for index, cell in enumerate(cells):
                page.insert_text((col_x[index] + 6, row_y + 14), str(cell), fontsize=10, fontname="helv")

        page.draw_rect(
            fitz.Rect(margin, top, table_right, top + total_h),
            color=(0.6, 0.7, 0.82),
            width=0.8,
        )
        for x in col_x[1:-1]:
            page.draw_line(
                fitz.Point(x, top), fitz.Point(x, top + total_h), color=(0.72, 0.79, 0.88), width=0.6
            )
        line_y = top + header_h
        for _ in range(len(rows) + 1):
            page.draw_line(
                fitz.Point(margin, line_y),
                fitz.Point(table_right, line_y),
                color=(0.72, 0.79, 0.88),
                width=0.6,
            )
            line_y += row_h
        return top + total_h + 16

    if truncation_available:
        graph_lines = [
            f"Overall result: {overall}",
            f"Expiratory truncation: {'Yes' if exp_label else 'No'} (confidence {exp_conf:.2f})",
            f"Inspiratory truncation: {'Yes' if insp_label else 'No'} (confidence {insp_conf:.2f})",
        ]
    else:
        graph_lines = [overall]

    classification_lines = []
    if classification:
        classification_lines.extend(
            [
                f"Pre pattern: {classification.get('pre_pattern', 'N/A')} ({classification.get('pre_severity', 'n/a')})",
                f"Post pattern: {classification.get('post_pattern', 'N/A')} ({classification.get('post_severity', 'n/a')})",
                f"Report: {classification.get('report_combined', '')}",
                f"Bronchodilator response: {classification.get('bronchodilator_response', '')}",
            ]
        )
    else:
        classification_lines.append("Table classification not available.")
    if table_warning:
        classification_lines.append(f"Note: {table_warning}")

    table_headers = ["Metric", "Pre Z-Score", "Post Z-Score", "%CHG"]
    table_cells = []
    for row in report.table_rows or []:
        metric = row.get("metric", "")
        pre = row.get("pre_z") or "-"
        post = row.get("post_z") or "-"
        # FEV1/FVC has no meaningful % change, so leave that cell blank.
        pct = "" if metric == "FEV1/FVC" else (row.get("pct") or "-")
        table_cells.append([metric, str(pre), str(post), str(pct)])

    y = body_top
    y = draw_section(y, "Graph Prediction", graph_lines)
    y = draw_section(y, "Table Classification", classification_lines)
    if table_cells:
        draw_table(y, "Key Table Z-scores", table_headers, table_cells)
    else:
        draw_section(y, "Key Table Z-scores", ["No table values available."])

    document.save(str(output_path))
    document.close()
