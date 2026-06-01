"""Research and batch harness around the production table-value OCR method.

The proven cell-grid OCR pipeline now lives in ``ocr_processor.py``; this module keeps
the experiment-only scaffolding: batch runs over a results root, the three table
selection modes (coordinate match against a reference crop, a CSV/JSON manifest, or
every detected candidate), the batch index CSV, and the CLI. It calls the same core as
production via ``ocr_processor._run_method_1_cell_grid_ocr`` /
``run_table_value_extraction_experiments`` so experiment results match production
exactly.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Any

from mp_cgh.extraction.ocr_processor import (
    IMPORTANT_CANONICAL_KEYS,
    METHOD_1,
    SelectedTableImage,
    _clean_experiment_dir,
    _now_iso,
    _relative_path,
    _resolve_existing_local_path,
    _run_method_1_cell_grid_ocr,
    normalize_text,
    run_table_value_extraction_experiments,
    validate_table_image_path,
)


def run_all_table_value_extraction_experiments(
    results_root: Path,
    clean_existing: bool = True,
    reference_table_image: Path | None = None,
    selection_manifest: Path | None = None,
    all_candidates: bool = False,
    coordinate_match_threshold: float = 0.30,
) -> dict[str, Any]:
    """Run OCR for selected table crops under results_root."""
    resolved_results_root = _resolve_existing_local_path(results_root)
    if not resolved_results_root.exists():
        raise FileNotFoundError(f"Results root does not exist: {resolved_results_root}")

    selected_tables = _discover_batch_table_selections(
        results_root=resolved_results_root,
        reference_table_image=reference_table_image,
        selection_manifest=selection_manifest,
        all_candidates=all_candidates,
        coordinate_match_threshold=coordinate_match_threshold,
    )
    case_dirs = sorted({selection.case_dir for selection in selected_tables})
    if clean_existing:
        for case_dir in case_dirs:
            _clean_experiment_dir(case_dir / "table_experiments")

    index_filename = (
        "table_extraction_all_candidates_index.csv"
        if all_candidates
        else "table_extraction_selected_index.csv"
    )
    index_path = resolved_results_root / index_filename
    fieldnames = _batch_index_fieldnames()
    completed_table_images = _completed_table_images_from_index(
        index_path=index_path,
        results_root=resolved_results_root,
        enabled=not clean_existing,
    )
    selected_table_keys = {
        _relative_path(selection.table_image_path, resolved_results_root)
        for selection in selected_tables
    }
    completed_table_images = completed_table_images.intersection(selected_table_keys)
    completed = len(completed_table_images)
    failed = 0
    skipped = 0
    file_mode = "w" if clean_existing or not index_path.exists() else "a"

    with index_path.open(file_mode, newline="", encoding="utf-8") as index_file:
        writer = csv.DictWriter(index_file, fieldnames=fieldnames)
        if file_mode == "w":
            writer.writeheader()

        for table_number, selection in enumerate(selected_tables, start=1):
            table_image_path = selection.table_image_path
            case_dir = selection.case_dir
            table_output_dir = (
                case_dir
                / "table_experiments"
                / METHOD_1
                / table_image_path.stem
            )
            table_output_dir.mkdir(parents=True, exist_ok=True)
            table_key = _relative_path(table_image_path, resolved_results_root)

            if (
                table_key in completed_table_images
                and _expected_table_outputs_exist(table_output_dir)
            ):
                skipped += 1
                print(
                    f"[{table_number}/{len(selected_tables)}] skip {table_key}",
                    flush=True,
                )
                continue

            print(
                f"[{table_number}/{len(selected_tables)}] "
                f"{table_key}",
                flush=True,
            )
            try:
                result = _run_method_1_cell_grid_ocr(
                    table_image_path=table_image_path,
                    output_dir=table_output_dir,
                )
                row = _batch_index_success_row(
                    results_root=resolved_results_root,
                    case_dir=case_dir,
                    table_image_path=table_image_path,
                    output_dir=table_output_dir,
                    result=result,
                    selection=selection,
                )
                completed += 1
            except Exception as exc:  # pragma: no cover - batch resilience
                row = _batch_index_failure_row(
                    results_root=resolved_results_root,
                    case_dir=case_dir,
                    table_image_path=table_image_path,
                    output_dir=table_output_dir,
                    error=exc,
                    selection=selection,
                )
                failed += 1

            writer.writerow(row)
            index_file.flush()
            gc.collect()

    return {
        "status": "completed",
        "created_at": _now_iso(),
        "results_root": str(resolved_results_root),
        "selection_mode": "all_candidates" if all_candidates else "selected_candidates",
        "table_count": len(selected_tables),
        "case_count": len(case_dirs),
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "index_csv": str(index_path),
    }


def _discover_batch_table_selections(
    results_root: Path,
    reference_table_image: Path | None,
    selection_manifest: Path | None,
    all_candidates: bool,
    coordinate_match_threshold: float,
) -> list[SelectedTableImage]:
    selection_modes = [
        bool(reference_table_image),
        bool(selection_manifest),
        all_candidates,
    ]
    if sum(selection_modes) != 1:
        raise ValueError(
            "Batch OCR needs exactly one selection source: "
            "--reference-table-image, --selection-manifest, or --all-candidates."
        )

    if all_candidates:
        return _discover_all_table_image_selections(results_root)
    if selection_manifest is not None:
        return _discover_manifest_selected_tables(selection_manifest, results_root)
    if reference_table_image is not None:
        return _discover_coordinate_matched_table_images(
            results_root=results_root,
            reference_table_image=reference_table_image,
            coordinate_match_threshold=coordinate_match_threshold,
        )
    return []


def _discover_all_table_image_selections(results_root: Path) -> list[SelectedTableImage]:
    selections: list[SelectedTableImage] = []
    for table_image_path in sorted(results_root.glob("**/all_images/table_*.png")):
        selections.append(
            SelectedTableImage(
                table_image_path=table_image_path,
                case_dir=table_image_path.parent.parent,
                table_id=table_image_path.stem,
                selection_source="all_candidates",
                selection_score=None,
                coordinate_record=None,
            )
        )
    return selections


def _discover_coordinate_matched_table_images(
    results_root: Path,
    reference_table_image: Path,
    coordinate_match_threshold: float,
) -> list[SelectedTableImage]:
    resolved_reference_image = validate_table_image_path(reference_table_image)
    reference_case_dir = resolved_reference_image.parent.parent
    reference_record = _table_record_for_image(resolved_reference_image)

    selected_tables: list[SelectedTableImage] = []
    for coordinates_path in sorted(results_root.glob("**/all_images/table_coordinates.json")):
        case_dir = coordinates_path.parent.parent
        coordinates = _read_json_file(coordinates_path)
        best_record: dict[str, Any] | None = None
        best_score: float | None = None
        for table_record in coordinates.get("tables", []):
            score = _coordinate_match_score(reference_record, table_record)
            if best_score is None or score < best_score:
                best_score = score
                best_record = table_record

        if best_record is None or best_score is None:
            continue
        if best_score > coordinate_match_threshold:
            continue

        table_image_path = _table_image_path_from_record(case_dir, best_record)
        selected_tables.append(
            SelectedTableImage(
                table_image_path=table_image_path,
                case_dir=case_dir,
                table_id=str(best_record.get("table_id") or table_image_path.stem),
                selection_source=f"coordinate_match:{reference_case_dir.name}/{resolved_reference_image.name}",
                selection_score=round(best_score, 4),
                coordinate_record=best_record,
            )
        )

    return selected_tables


def _discover_manifest_selected_tables(
    selection_manifest: Path,
    results_root: Path,
) -> list[SelectedTableImage]:
    resolved_manifest = _resolve_existing_local_path(selection_manifest)
    if not resolved_manifest.exists():
        raise FileNotFoundError(f"Selection manifest does not exist: {resolved_manifest}")

    if resolved_manifest.suffix.lower() == ".json":
        entries = _selection_entries_from_json(resolved_manifest)
    else:
        entries = _selection_entries_from_csv(resolved_manifest)

    selections: list[SelectedTableImage] = []
    for entry in entries:
        table_image_path = _table_image_path_from_manifest_entry(
            entry=entry,
            results_root=results_root,
            manifest_dir=resolved_manifest.parent,
        )
        coordinate_record = _optional_table_record_for_image(table_image_path)
        selections.append(
            SelectedTableImage(
                table_image_path=table_image_path,
                case_dir=table_image_path.parent.parent,
                table_id=str(
                    entry.get("table_id")
                    or (coordinate_record or {}).get("table_id")
                    or table_image_path.stem
                ),
                selection_source=str(entry.get("selection_source") or "manifest"),
                selection_score=_optional_float(entry.get("selection_score")),
                coordinate_record=coordinate_record,
            )
        )
    return selections


def _selection_entries_from_csv(selection_manifest: Path) -> list[dict[str, Any]]:
    with selection_manifest.open("r", newline="", encoding="utf-8") as csv_file:
        return [dict(row) for row in csv.DictReader(csv_file)]


def _selection_entries_from_json(selection_manifest: Path) -> list[dict[str, Any]]:
    data = _read_json_file(selection_manifest)
    if isinstance(data, list):
        return [dict(item) for item in data]
    for key in ("selected_tables", "selections", "tables"):
        value = data.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value]
    raise ValueError(
        "JSON selection manifest must be a list or contain selected_tables/selections/tables."
    )


def _table_image_path_from_manifest_entry(
    entry: dict[str, Any],
    results_root: Path,
    manifest_dir: Path,
) -> Path:
    table_image = normalize_text(str(entry.get("table_image") or ""))
    if table_image:
        return validate_table_image_path(
            _resolve_manifest_path(table_image, results_root, manifest_dir)
        )

    case_dir = _case_dir_from_manifest_entry(entry, results_root)
    image_file = normalize_text(str(entry.get("image_file") or ""))
    if image_file:
        return validate_table_image_path(_join_case_relative_path(case_dir, image_file))

    table_id = normalize_text(str(entry.get("table_id") or ""))
    if table_id:
        return validate_table_image_path(case_dir / "all_images" / f"{table_id}.png")

    raise ValueError(f"Selection entry needs table_image, image_file, or table_id: {entry}")


def _case_dir_from_manifest_entry(entry: dict[str, Any], results_root: Path) -> Path:
    case_dir = normalize_text(str(entry.get("case_dir") or ""))
    if case_dir:
        return _resolve_existing_local_path(results_root / case_dir)

    case_id = normalize_text(str(entry.get("case_id") or ""))
    if case_id:
        matches = [path for path in results_root.glob("**/*") if path.is_dir() and path.name == case_id]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(f"No case folder found for case_id={case_id}")
        raise ValueError(f"Multiple case folders found for case_id={case_id}: {matches}")

    raise ValueError(f"Selection entry needs case_dir or case_id: {entry}")


def _resolve_manifest_path(raw_path: str, results_root: Path, manifest_dir: Path) -> Path:
    path = Path(raw_path)
    candidates = [
        _resolve_existing_local_path(path),
        results_root / raw_path,
        manifest_dir / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _optional_table_record_for_image(table_image_path: Path) -> dict[str, Any] | None:
    try:
        return _table_record_for_image(table_image_path)
    except (FileNotFoundError, ValueError):
        return None


def _table_record_for_image(table_image_path: Path) -> dict[str, Any]:
    coordinates_path = table_image_path.parent / "table_coordinates.json"
    if not coordinates_path.exists():
        raise FileNotFoundError(f"Missing table coordinates: {coordinates_path}")

    case_dir = table_image_path.parent.parent
    expected_relative = _relative_path(table_image_path, case_dir).replace("\\", "/")
    coordinates = _read_json_file(coordinates_path)
    for table_record in coordinates.get("tables", []):
        image_file = str(table_record.get("image_file") or "").replace("\\", "/")
        table_id = str(table_record.get("table_id") or "")
        if image_file == expected_relative or table_id == table_image_path.stem:
            return table_record

    raise ValueError(f"Table image is not listed in {coordinates_path}: {table_image_path}")


def _table_image_path_from_record(case_dir: Path, table_record: dict[str, Any]) -> Path:
    image_file = normalize_text(str(table_record.get("image_file") or ""))
    if image_file:
        return validate_table_image_path(_join_case_relative_path(case_dir, image_file))

    table_id = normalize_text(str(table_record.get("table_id") or ""))
    if table_id:
        return validate_table_image_path(case_dir / "all_images" / f"{table_id}.png")

    raise ValueError(f"Table record needs image_file or table_id: {table_record}")


def _join_case_relative_path(case_dir: Path, relative_path: str) -> Path:
    normalized_parts = relative_path.replace("\\", "/").split("/")
    return case_dir.joinpath(*[part for part in normalized_parts if part])


def _coordinate_match_score(
    reference_record: dict[str, Any],
    candidate_record: dict[str, Any],
) -> float:
    reference_bbox = _normalized_bbox(reference_record)
    candidate_bbox = _normalized_bbox(candidate_record)
    reference_center = _bbox_center(reference_bbox)
    candidate_center = _bbox_center(candidate_bbox)

    score = (
        abs(reference_center[0] - candidate_center[0]) * 2
        + abs(reference_center[1] - candidate_center[1]) * 2
        + abs(reference_bbox["width"] - candidate_bbox["width"])
        + abs(reference_bbox["height"] - candidate_bbox["height"])
    )
    if reference_record.get("page_index") != candidate_record.get("page_index"):
        score += 1.0
    return round(float(score), 6)


def _normalized_bbox(table_record: dict[str, Any]) -> dict[str, float]:
    bbox = table_record.get("normalized_bbox") or {}
    required_keys = ("x", "y", "width", "height")
    if not all(key in bbox for key in required_keys):
        raise ValueError(f"Table record is missing normalized_bbox: {table_record}")
    return {key: float(bbox[key]) for key in required_keys}


def _bbox_center(bbox: dict[str, float]) -> tuple[float, float]:
    return bbox["x"] + bbox["width"] / 2, bbox["y"] + bbox["height"] / 2


def _read_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as json_file:
        return json.load(json_file)


def _optional_float(raw_value: Any) -> float | None:
    if raw_value in (None, ""):
        return None
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


def _completed_table_images_from_index(
    index_path: Path,
    results_root: Path,
    enabled: bool,
) -> set[str]:
    if not enabled or not index_path.exists():
        return set()

    completed_table_images: set[str] = set()
    with index_path.open("r", newline="", encoding="utf-8") as index_file:
        reader = csv.DictReader(index_file)
        for row in reader:
            if row.get("status") == "completed":
                completed_table_images.add(row.get("table_image", ""))
    return completed_table_images


def _expected_table_outputs_exist(output_dir: Path) -> bool:
    return all(
        (output_dir / filename).exists()
        for filename in [
            "extracted_table.csv",
            "important_values.csv",
            "extraction_debug.png",
        ]
    )


def _batch_index_fieldnames() -> list[str]:
    fieldnames = [
        "status",
        "case_id",
        "case_dir",
        "table_id",
        "table_image",
        "selection_source",
        "selection_score",
        "page_index",
        "bbox_x",
        "bbox_y",
        "bbox_width",
        "bbox_height",
        "output_dir",
        "extracted_table_csv",
        "important_values_csv",
        "extraction_debug_png",
        "row_count",
        "column_count",
        "has_post_section",
        "important_found_count",
        "important_missing",
        "error",
    ]
    for canonical_key in IMPORTANT_CANONICAL_KEYS:
        fieldnames.append(canonical_key)
        fieldnames.append(f"{canonical_key}_CONFIDENCE")
    return fieldnames


def _batch_index_success_row(
    results_root: Path,
    case_dir: Path,
    table_image_path: Path,
    output_dir: Path,
    result: dict[str, Any],
    selection: SelectedTableImage,
) -> dict[str, Any]:
    summary = result["summary"]
    important_values = result["required_values"]
    row = _batch_index_base_row(
        results_root,
        case_dir,
        table_image_path,
        output_dir,
        selection,
    )
    row.update(
        {
            "status": "completed",
            "extracted_table_csv": _relative_path(
                output_dir / summary["outputs"]["extracted_table_csv"],
                results_root,
            ),
            "important_values_csv": _relative_path(
                output_dir / summary["outputs"]["important_values_csv"],
                results_root,
            ),
            "extraction_debug_png": _relative_path(
                output_dir / summary["outputs"]["extraction_debug_png"],
                results_root,
            ),
            "row_count": summary["row_count"],
            "column_count": summary["column_count"],
            "has_post_section": summary["has_post_section"],
            "important_found_count": len(summary["important_found"]),
            "important_missing": ";".join(summary["important_missing"]),
        }
    )
    for canonical_key in IMPORTANT_CANONICAL_KEYS:
        value_info = important_values[canonical_key]
        row[canonical_key] = value_info.get("formatted_value", "")
        confidence = value_info.get("confidence")
        row[f"{canonical_key}_CONFIDENCE"] = "" if confidence is None else confidence
    return row


def _batch_index_failure_row(
    results_root: Path,
    case_dir: Path,
    table_image_path: Path,
    output_dir: Path,
    error: Exception,
    selection: SelectedTableImage,
) -> dict[str, Any]:
    row = _batch_index_base_row(
        results_root,
        case_dir,
        table_image_path,
        output_dir,
        selection,
    )
    row.update(
        {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
    )
    return row


def _batch_index_base_row(
    results_root: Path,
    case_dir: Path,
    table_image_path: Path,
    output_dir: Path,
    selection: SelectedTableImage,
) -> dict[str, Any]:
    coordinate_record = selection.coordinate_record or {}
    bbox = coordinate_record.get("bbox") or {}
    row = {fieldname: "" for fieldname in _batch_index_fieldnames()}
    row.update(
        {
            "case_id": case_dir.name,
            "case_dir": _relative_path(case_dir, results_root),
            "table_id": selection.table_id,
            "table_image": _relative_path(table_image_path, results_root),
            "selection_source": selection.selection_source,
            "selection_score": (
                "" if selection.selection_score is None else selection.selection_score
            ),
            "page_index": coordinate_record.get("page_index", ""),
            "bbox_x": bbox.get("x", ""),
            "bbox_y": bbox.get("y", ""),
            "bbox_width": bbox.get("width", ""),
            "bbox_height": bbox.get("height", ""),
            "output_dir": _relative_path(output_dir, results_root),
        }
    )
    return row


def _print_compact_single_summary(summary_data: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "status": summary_data["status"],
                "outputs": summary_data["method"]["outputs"],
                "important_values": {
                    key: {
                        "value": value["value"],
                        "confidence": value["confidence"],
                        "status": value["status"],
                    }
                    for key, value in summary_data["important_values"].items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="run batch extraction under --results-root using selected table crops",
    )
    parser.add_argument(
        "--reference-table-image",
        type=Path,
        default=None,
        help=(
            "selected reference crop; each case uses the closest table_coordinates.json "
            "match"
        ),
    )
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        default=None,
        help="CSV/JSON of manually or model-selected table crops",
    )
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="diagnostic mode: OCR every all_images/table_*.png candidate",
    )
    parser.add_argument(
        "--coordinate-match-threshold",
        type=float,
        default=0.30,
        help="maximum coordinate-match score when using --reference-table-image",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("data/results"),
        help="results root used by --all",
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path(
            r"C:\Users\weibo\MP_CGH\data\results"
            r"\2026 05 06 165731\DEID_Case_25"
        ),
        help="case directory for a single-table run",
    )
    parser.add_argument(
        "--table-image",
        type=Path,
        default=Path(
            r"C:\Users\weibo\MP_CGH\data\results"
            r"\2026 05 06 165731\DEID_Case_25\all_images\table_004.png"
        ),
        help="table image path for a single-table run",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="do not clean existing table_experiments folders before a batch run",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    if args.all:
        batch_summary = run_all_table_value_extraction_experiments(
            results_root=args.results_root,
            clean_existing=not args.no_clean,
            reference_table_image=args.reference_table_image,
            selection_manifest=args.selection_manifest,
            all_candidates=args.all_candidates,
            coordinate_match_threshold=args.coordinate_match_threshold,
        )
        print(json.dumps(batch_summary, indent=2, ensure_ascii=False))
    else:
        summary_data = run_table_value_extraction_experiments(
            case_dir=args.case_dir,
            table_image_path=args.table_image,
        )
        _print_compact_single_summary(summary_data)
