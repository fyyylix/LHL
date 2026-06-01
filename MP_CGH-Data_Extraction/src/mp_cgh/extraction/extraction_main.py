"""End-to-end extraction orchestrator: PDF -> values + candidate crops.

Chains the four extraction stages into one call so the desktop app (or an offline CLI
run) can go from an input PDF to:
  * rendered page images,
  * detected table candidate crops + ``table_coordinates.json``,
  * detected flow-volume-loop / graph candidate crops + ``coordinates.json``,
  * the eight spirometry values (digital text fast-path when available, otherwise OCR).

Choosing WHICH detected table/FVL crop is the correct one is intentionally NOT done
here -- that is the job of the teammate's classifier + human-verification step in the
PySide6 app. This orchestrator produces every candidate plus its coordinates and
exposes the OCR step as a hook (``selected_table_image=``) the app calls once a table
has been chosen. For convenience during offline runs, ``ocr_all_candidates=True`` OCRs
every detected table crop.

Pipeline::

    PDF
     |-- detect_pdf_type()                (digital_extractor)
     |     digital/mixed -> extract_spirometry_values_digital()  [fast path]
     |-- convert_pdf_to_images()          (pdf_converter)    -> page_images/
     |-- extract_tables_from_case()       (table_extractor)  -> all_images/table_*.png
     |-- extract_candidates_from_case()   (fvl_extractor)    -> all_images/candidate_*.png
     '-- table values:
            digital values found      -> use them, skip OCR
            selected_table_image set  -> ocr_processor.extract_table_values()
            ocr_all_candidates=True   -> OCR every table_*.png
            otherwise                 -> status "awaiting_table_selection"
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mp_cgh.extraction.digital_extractor import (
    detect_pdf_type,
    extract_spirometry_values_digital,
)
from mp_cgh.extraction.fvl_extractor import extract_candidates_from_case
from mp_cgh.extraction.ocr_processor import extract_table_values
from mp_cgh.extraction.pdf_converter import convert_pdf_to_images
from mp_cgh.extraction.table_extractor import extract_tables_from_case


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_extraction(
    pdf_path: Path,
    results_dir: Path | None = None,
    dpi: int = 300,
    selected_table_image: Path | None = None,
    ocr_all_candidates: bool = False,
    use_classifier: bool = True,
    classifier_model_path: Path | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Run the full extraction pipeline on a single PDF.

    Args:
        pdf_path: Input spirometry report PDF.
        results_dir: Results root passed to :func:`convert_pdf_to_images`. ``None`` uses
            the converter's default (``data/results``).
        dpi: Render resolution for page images.
        batch_id: Shared batch folder name. Pass the same value across many PDFs to
            collect their case folders under one batch (so the evaluator can score them
            together). ``None`` creates a fresh timestamped batch per call.
        selected_table_image: A specific ``all_images/table_*.png`` to OCR. Supplying
            this overrides the classifier (manual / UI-confirmed selection).
        ocr_all_candidates: When ``True`` and no table is otherwise selected, OCR every
            detected table crop (diagnostic / offline convenience).
        use_classifier: When ``True`` (default), the ResNet-18 candidate classifier
            scores every crop and auto-selects the best table (fed to OCR) and FVL graph.
            Degrades gracefully to ``awaiting_table_selection`` if torch or the model
            checkpoint is unavailable.
        classifier_model_path: Override the default checkpoint location.

    Returns:
        A summary dict describing the run, including ``case_dir``, ``pdf_type``, table
        and FVL candidate counts with their coordinate-file paths, ``classification``
        (per-crop predictions and the auto-selected table/FVL), and ``table_values``
        (the extracted values, or ``status: "awaiting_table_selection"``). The same
        summary is written to ``<case_dir>/extraction_summary.json``.
    """
    pdf_path = Path(pdf_path)

    # Stage 0: digital text fast path. Cheap, and free insurance for digital/mixed PDFs.
    # Scanned reports (the current input) return "scanned" here and fall through to OCR.
    pdf_type = detect_pdf_type(pdf_path)
    digital_values: dict[str, Any] | None = None
    if pdf_type in ("digital", "mixed"):
        digital_result = extract_spirometry_values_digital(pdf_path)
        if (
            digital_result.get("status") == "completed"
            and digital_result.get("found_count", 0) > 0
        ):
            digital_values = digital_result

    # Stage 1: render pages. The UI needs the page/candidate images regardless of the
    # digital fast path, so stages 1-3 always run.
    conversion = convert_pdf_to_images(
        pdf_path, results_dir=results_dir, batch_id=batch_id, dpi=dpi
    )
    if conversion.get("status") != "completed":
        return {
            "status": "failed",
            "stage": "pdf_conversion",
            "created_at": _now_iso(),
            "pdf_path": str(pdf_path),
            "pdf_type": pdf_type,
            "error": conversion.get("error_message", "PDF conversion failed"),
            "conversion": conversion,
        }
    case_dir = Path(conversion["case_dir"])
    all_images_dir = Path(conversion["all_images_dir"])

    # Stage 2: detect table candidate crops + table_coordinates.json.
    tables = extract_tables_from_case(case_dir)

    # Stage 3: detect FVL / graph candidate crops + coordinates.json.
    candidates = extract_candidates_from_case(case_dir)

    # Stage 3b: classify every candidate crop (table / fv_loop / neither) and auto-select
    # the best table and FVL. Degrades gracefully if the ML extras/model are missing.
    classification = _run_classifier(case_dir, use_classifier, classifier_model_path)

    # Stage 4: table values. Precedence: digital text -> explicit selection ->
    # classifier-selected table -> OCR-all -> awaiting selection.
    table_values = _resolve_table_values(
        digital_values=digital_values,
        all_images_dir=all_images_dir,
        selected_table_image=selected_table_image,
        ocr_all_candidates=ocr_all_candidates,
        classifier_selection=classification.get("selected_table"),
    )

    summary = {
        "status": "completed",
        "created_at": _now_iso(),
        "pdf_path": str(pdf_path),
        "pdf_type": pdf_type,
        "case_id": conversion.get("case_id"),
        "case_dir": str(case_dir),
        "page_count": conversion.get("page_count"),
        "tables": {
            "table_count": tables.get("table_count", 0),
            "coordinates_json": str(all_images_dir / "table_coordinates.json"),
        },
        "fvl_candidates": {
            "candidate_count": candidates.get("candidate_count", 0),
            "coordinates_json": str(all_images_dir / "coordinates.json"),
        },
        "classification": classification,
        "table_values": table_values,
    }

    summary_path = case_dir / "extraction_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary["summary_path"] = str(summary_path)
    return summary


def _run_classifier(
    case_dir: Path,
    use_classifier: bool,
    classifier_model_path: Path | None,
) -> dict[str, Any]:
    """Classify candidate crops and auto-select the best table/FVL.

    Returns a status-tagged dict. Any missing-dependency / missing-model condition is
    reported (not raised) so the pipeline still produces crops + coordinates for the UI.
    """
    if not use_classifier:
        return {"status": "disabled", "selected_table": None, "selected_fvl": None}
    try:
        from mp_cgh.classification.fvl_classifier import classify_case_candidates
    except ImportError as exc:  # pragma: no cover - ML extras absent
        return {
            "status": "unavailable",
            "error": str(exc),
            "selected_table": None,
            "selected_fvl": None,
        }
    try:
        kwargs = {} if classifier_model_path is None else {"model_path": classifier_model_path}
        result = classify_case_candidates(case_dir, **kwargs)
        result["status"] = "completed"
        return result
    except FileNotFoundError as exc:
        return {
            "status": "model_missing",
            "error": str(exc),
            "selected_table": None,
            "selected_fvl": None,
        }
    except ImportError as exc:  # torch present at import but missing at call
        return {
            "status": "unavailable",
            "error": str(exc),
            "selected_table": None,
            "selected_fvl": None,
        }


def _resolve_table_values(
    digital_values: dict[str, Any] | None,
    all_images_dir: Path,
    selected_table_image: Path | None,
    ocr_all_candidates: bool,
    classifier_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pick the table-value source for stage 4.

    Precedence: digital text -> explicit ``selected_table_image`` -> classifier-selected
    table -> OCR-all-candidates -> awaiting selection.
    """
    if digital_values is not None:
        return {
            "status": "completed",
            "source": "digital_text",
            "important_values": digital_values["important_values"],
            "has_post_section": digital_values.get("has_post_section"),
        }

    if selected_table_image is not None:
        ocr = extract_table_values(Path(selected_table_image))
        return {
            "status": "completed",
            "source": "ocr_selected_table",
            "table_image": str(selected_table_image),
            "output_dir": ocr["output_dir"],
            "important_values": ocr["important_values"],
            "method": ocr["method"],
        }

    if classifier_selection is not None:
        ocr = extract_table_values(Path(classifier_selection["image"]))
        return {
            "status": "completed",
            "source": "ocr_classifier_selected_table",
            "table_image": classifier_selection["image"],
            "classifier_confidence": classifier_selection.get("confidence"),
            "output_dir": ocr["output_dir"],
            "important_values": ocr["important_values"],
            "method": ocr["method"],
        }

    table_image_paths = sorted(all_images_dir.glob("table_*.png"))
    if ocr_all_candidates:
        per_table = []
        for table_image_path in table_image_paths:
            ocr = extract_table_values(table_image_path)
            per_table.append(
                {
                    "table_image": str(table_image_path),
                    "output_dir": ocr["output_dir"],
                    "important_values": ocr["important_values"],
                }
            )
        return {
            "status": "completed",
            "source": "ocr_all_candidates",
            "table_count": len(per_table),
            "tables": per_table,
        }

    return {
        "status": "awaiting_table_selection",
        "source": None,
        "note": (
            "No table selected. Call ocr_processor.extract_table_values() on the chosen "
            "all_images/table_*.png once the classifier/user picks one."
        ),
        "table_candidates": [str(path) for path in table_image_paths],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full extraction pipeline (convert -> tables -> FVL -> OCR) "
        "on one PDF."
    )
    parser.add_argument("--pdf", type=Path, required=True, help="input PDF path")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="results root (default: pdf_converter's default, data/results)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="page render DPI")
    parser.add_argument(
        "--batch-id",
        type=str,
        default=None,
        help="shared batch folder name; reuse across PDFs to group cases for evaluation",
    )
    parser.add_argument(
        "--table-image",
        type=Path,
        default=None,
        help="selected all_images/table_*.png crop to OCR",
    )
    parser.add_argument(
        "--ocr-all-candidates",
        action="store_true",
        help="OCR every detected table_*.png when no table is selected (diagnostic)",
    )
    parser.add_argument(
        "--no-classifier",
        action="store_true",
        help="skip the ResNet-18 candidate classifier auto-selection",
    )
    parser.add_argument(
        "--classifier-model",
        type=Path,
        default=None,
        help="override the classifier checkpoint path "
        "(default: classification/fvl_models/final_model.pth)",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    extraction_result = run_extraction(
        pdf_path=args.pdf,
        results_dir=args.results_root,
        dpi=args.dpi,
        selected_table_image=args.table_image,
        ocr_all_candidates=args.ocr_all_candidates,
        use_classifier=not args.no_classifier,
        classifier_model_path=args.classifier_model,
        batch_id=args.batch_id,
    )
    print(json.dumps(extraction_result, indent=2, ensure_ascii=False))
