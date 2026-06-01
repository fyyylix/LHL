"""Bridge between the PySide UI and the AirVital extraction/model pipeline."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASPS_PROJECT_ROOT = PROJECT_ROOT.parent / "ASPSpirometry-main"
ASP_ROOT = ASPS_PROJECT_ROOT / "asp_python_app"
EXTRACTION_DIR = ASP_ROOT / "extraction" if ASP_ROOT.exists() else PROJECT_ROOT / "extraction"
MODEL_PREDICTING_DIR = PROJECT_ROOT / "model_predicting"
EXPECTED_FVL_MODEL_PATH = ASP_ROOT / "model_predicting" / "model" / "FVL_classifier_97.pth.tar"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
PREDICTED_REPORTS_DIR = PROJECT_ROOT / "build" / "predicted_reports"
CGH_LOGO_PATH = ASPS_PROJECT_ROOT / "assets" / "cgh_logo.png"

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
    """Return missing runtime dependency messages."""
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

    if not EXPECTED_FVL_MODEL_PATH.exists():
        missing.append(f"FVL model file missing: {EXPECTED_FVL_MODEL_PATH}")

    return missing


def run_airvital_pipeline(
    pdf_paths: list[Path],
    batch_name: str,
    progress_callback: ProgressCallback | None = None,
    file_status_callback: FileStatusCallback | None = None,
) -> dict:
    """Run table extraction, graph extraction, table classification, and FVL prediction."""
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
    output_dir = batch_root / "pipeline_output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied_records = _copy_pdfs(pdf_paths, input_dir, file_status_callback)

    _emit_progress(progress_callback, "Running PDF extraction", 20)
    extraction_log = _run_extraction_subprocess(input_dir=input_dir, output_dir=output_dir)

    _emit_progress(progress_callback, "Running FVL graph model", 88)
    fvl_predictions = _run_fvl_predictions(output_dir)

    _emit_progress(progress_callback, "Collecting outputs", 95)
    cases = _build_case_summaries(copied_records, output_dir, fvl_predictions)
    for case in cases:
        source_pdf = str(case["source_pdf"])
        status = (
            "Completed"
            if case["status"] in {"completed", "partial"}
            else "Failed"
        )
        if file_status_callback is not None:
            file_status_callback(source_pdf, status)

    summary = {
        "status": _summary_status(cases),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "batch_id": batch_id,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "extraction_log": extraction_log,
        "cases": cases,
    }
    report_pdfs = _write_report_pdfs(cases)
    summary["report_pdfs"] = [str(path) for path in report_pdfs]
    summary["report_pdf"] = str(report_pdfs[0]) if report_pdfs else None
    summary_path = batch_root / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)

    _emit_progress(progress_callback, "Completed", 100)
    return summary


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


def _run_extraction_subprocess(input_dir: Path, output_dir: Path) -> dict:
    script_path = EXTRACTION_DIR / "v1_14_extract_all_cases.py"
    cmd = [
        sys.executable,
        str(script_path),
        "--pdf-dir",
        str(input_dir),
        "--out-dir",
        str(output_dir),
        "--dpi",
        "300",
        "--engine",
        "auto",
        "--cell-ocr",
        "auto",
        "--cell-ocr-level",
        "fast",
        "--graph-preset",
        "cgh_v1",
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(EXTRACTION_DIR),
            str(MODEL_PREDICTING_DIR),
            env.get("PYTHONPATH", ""),
        ]
    )
    completed = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    extraction_status = "completed"
    warning = None
    if completed.returncode != 0:
        tail = "\n".join((completed.stderr or completed.stdout).splitlines()[-12:])
        if _has_partial_extraction_outputs(output_dir):
            extraction_status = "completed_with_warnings"
            warning = (
                f"Extraction returned code {completed.returncode}, "
                "but partial outputs were produced."
            )
        else:
            extraction_status = "failed"

    log = {
        "command": cmd,
        "returncode": completed.returncode,
        "status": extraction_status,
        "warning": warning,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
    (output_dir / "pipeline_subprocess_log.json").write_text(
        json.dumps(log, indent=2),
        encoding="utf-8",
    )
    if extraction_status == "failed":
        raise RuntimeError(f"Extraction pipeline failed with code {completed.returncode}:\n{tail}")
    return log


def _has_partial_extraction_outputs(output_dir: Path) -> bool:
    """Return True when at least one extraction branch produced usable output."""
    output_checks = [
        output_dir / "tables_csv",
        output_dir / "graphs_png",
        output_dir / "tables_classification",
    ]
    return any(
        folder.exists() and any(path.is_file() for path in folder.iterdir())
        for folder in output_checks
    )


def _run_fvl_predictions(output_dir: Path) -> list[dict]:
    if not EXPECTED_FVL_MODEL_PATH.exists():
        raise FileNotFoundError(
            "FVL model file missing. Expected model path: "
            f"{EXPECTED_FVL_MODEL_PATH}"
        )

    sys.path.insert(0, str(MODEL_PREDICTING_DIR))
    try:
        from FVLPredict import write_predictions_json
    finally:
        try:
            sys.path.remove(str(MODEL_PREDICTING_DIR))
        except ValueError:
            pass

    graphs_dir = output_dir / "graphs_png"
    predictions_path = output_dir / "graph_predictions" / "fvl_predictions.json"
    return write_predictions_json(
        graphs_dir,
        predictions_path,
        model_path=EXPECTED_FVL_MODEL_PATH,
    )


def _build_case_summaries(
    copied_records: list[dict[str, Path]],
    output_dir: Path,
    fvl_predictions: list[dict],
) -> list[dict]:
    predictions_by_case = {
        str(record.get("case_id")): record
        for record in fvl_predictions
        if record.get("case_id") is not None
    }
    cases = []
    for copied_record in copied_records:
        source_pdf = copied_record["source"]
        copied_pdf = copied_record["copied"]
        case_id = _sanitize_case_id(copied_pdf.stem)
        table_csv = output_dir / "tables_csv" / f"{case_id}_p2_table.csv"
        table_classification = (
            output_dir
            / "tables_classification"
            / f"{case_id}_classification.json"
        )
        flow_loop_png = output_dir / "graphs_png" / f"{case_id}_flow_loop.png"
        volume_time_png = output_dir / "graphs_png" / f"{case_id}_vol_time.png"
        fvl_prediction = predictions_by_case.get(case_id)

        outputs = {
            "table_csv": _path_or_none(table_csv),
            "table_classification_json": _path_or_none(table_classification),
            "flow_loop_png": _path_or_none(flow_loop_png),
            "volume_time_png": _path_or_none(volume_time_png),
            "fvl_prediction": fvl_prediction,
        }
        table_exists = table_csv.exists()
        flow_exists = flow_loop_png.exists()
        status = _case_status(table_exists=table_exists, flow_exists=flow_exists)
        cases.append(
            {
                "case_id": case_id,
                "source_pdf": str(source_pdf),
                "copied_pdf": str(copied_pdf),
                "status": status,
                "warnings": _case_warnings(
                    table_csv=table_csv,
                    table_classification=table_classification,
                    flow_loop_png=flow_loop_png,
                    volume_time_png=volume_time_png,
                    fvl_prediction=fvl_prediction,
                ),
                "outputs": outputs,
                "table_preview": _read_table_preview(table_csv),
                "classification": _read_json(table_classification),
            }
        )
    return cases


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


def _case_status(*, table_exists: bool, flow_exists: bool) -> str:
    """Return case status while allowing graph-only partial success."""
    if table_exists and flow_exists:
        return "completed"
    if table_exists or flow_exists:
        return "partial"
    return "failed"


def _case_warnings(
    *,
    table_csv: Path,
    table_classification: Path,
    flow_loop_png: Path,
    volume_time_png: Path,
    fvl_prediction: dict | None,
) -> list[str]:
    """Collect missing-output warnings for a case summary."""
    warnings = []
    if not table_csv.exists():
        warnings.append(
            "Table CSV was not produced. This scanned PDF needs OCR text extraction, "
            "usually via Tesseract."
        )
    if table_csv.exists() and not table_classification.exists():
        warnings.append("Table classification JSON was not produced.")
    if not flow_loop_png.exists():
        warnings.append("Flow-volume-loop graph image was not produced.")
    if not volume_time_png.exists():
        warnings.append("Volume-time graph image was not produced.")
    if flow_loop_png.exists() and fvl_prediction is None:
        warnings.append("FVL model prediction was not produced.")
    return warnings


def _sanitize_case_id(stem: str) -> str:
    return re.sub(r"\s+", "_", (stem or "").strip())


def _path_or_none(path: Path) -> str | None:
    return str(path) if path.exists() else None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_table_preview(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            return list(reader)
    except OSError:
        return []


def _write_report_pdfs(cases: list[dict]) -> list[Path]:
    """Render one predicted PDF per case using the existing report template."""
    report_paths = []
    for case in cases:
        report = _generated_report_from_case(case)
        _render_report_pdf(report)
        report_path = Path(report.predicted_path)
        report_paths.append(report_path)
        outputs = case.setdefault("outputs", {})
        outputs["report_pdf"] = str(report_path)
    return report_paths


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

    if exp_label and insp_label:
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
    logo_w = 0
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
            logo_w = 0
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

    def section_height(line_count, title_height=18, line_height=14, padding=12):
        return title_height + (line_count * line_height) + padding

    def draw_section(y_start, title, body_lines):
        height = section_height(len(body_lines))
        rect = fitz.Rect(margin, y_start, 555, y_start + height)
        page.draw_rect(rect, color=(0.82, 0.90, 0.97), width=1)
        page.insert_text((margin + 8, y_start + 16), title, fontsize=12, fontname="helv")
        y_text = y_start + 30
        for line in body_lines:
            page.insert_text((margin + 10, y_text), str(line), fontsize=11, fontname="helv")
            y_text += 14
        return y_start + height + 14

    graph_lines = [
        f"Overall result: {overall}",
        f"Expiratory truncation: {'Yes' if exp_label else 'No'} (confidence {exp_conf:.2f})",
        f"Inspiratory truncation: {'Yes' if insp_label else 'No'} (confidence {insp_conf:.2f})",
    ]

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
        classification_lines.append(f"Table extraction warning: {table_warning}")

    table_lines = []
    if report.table_rows:
        for row in report.table_rows:
            table_lines.append(
                f"{row.get('metric', '')}: Pre Z {row.get('pre_z') or 'N/A'}, "
                f"Post Z {row.get('post_z') or 'N/A'}, %CHG {row.get('pct') or 'N/A'}"
            )
    else:
        table_lines.append("No table values available.")

    y = body_top
    y = draw_section(y, "Graph Prediction", graph_lines)
    y = draw_section(y, "Table Classification", classification_lines)
    draw_section(y, "Key Table Z-scores", table_lines)

    document.save(str(output_path))
    document.close()
