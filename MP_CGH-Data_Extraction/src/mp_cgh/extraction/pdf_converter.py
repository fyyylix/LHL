"""Convert one PDF report into rendered page images.

This module is a small reusable building block for the MP_CGH app. It does one
job: take a PDF file, render each page as a PNG image, and write metadata about
where the output files were saved.

This file does not do OCR, table extraction, FVL detection, classification, or
UI work. Other Python code should import and call ``convert_pdf_to_images``:

    from pathlib import Path
    from mp_cgh.extraction.pdf_converter import convert_pdf_to_images

    result = convert_pdf_to_images(
        pdf_path=Path("path/to/report.pdf"),
        dpi=300,
    )

Output folders:
- ``page_images/`` stores full rendered PDF pages such as ``0.png`` and ``1.png``.
- ``all_images/`` is reserved for future extracted candidate crops.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import fitz


# Path helpers


def get_project_root() -> Path:
    """Return the project root folder based on this file's location."""
    return Path(__file__).resolve().parents[3]


def get_default_results_dir() -> Path:
    """Return the default folder where converted PDF results are saved."""
    return get_project_root() / "data" / "results"


# Validation helpers


def validate_pdf_path(pdf_path: Path) -> Path:
    """Return a resolved PDF path after checking that it exists and is a PDF."""
    resolved_pdf_path = pdf_path.expanduser().resolve()

    if not resolved_pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {resolved_pdf_path}")

    if not resolved_pdf_path.is_file():
        raise ValueError(f"PDF path is not a file: {resolved_pdf_path}")

    if resolved_pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Input file must have a .pdf extension: {resolved_pdf_path}")

    return resolved_pdf_path


def sanitize_case_id(pdf_path: Path) -> str:
    """Create a safe case folder name from the PDF filename."""
    filename_without_extension = pdf_path.stem.strip()
    case_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", filename_without_extension)
    case_id = re.sub(r"\s+", " ", case_id)
    case_id = case_id.strip(" ._-")

    if not case_id:
        raise ValueError(f"Could not create a case folder name from: {pdf_path.name}")

    return case_id


# Output folder setup


def create_timestamp() -> str:
    """Create a batch folder timestamp in the format YYYY MM DD HHMMSS."""
    return datetime.now().strftime("%Y %m %d %H%M%S")


def get_available_case_id(batch_dir: Path, case_id: str) -> str:
    """Return a File Explorer-style case ID that is not already used."""
    available_case_id = case_id
    copy_number = 1

    while (batch_dir / available_case_id).exists():
        available_case_id = f"{case_id} ({copy_number})"
        copy_number += 1

    return available_case_id


def create_case_output_dirs(
    results_dir: Path,
    batch_id: str,
    case_id: str,
) -> dict[str, Path]:
    """Create the output folders for one PDF conversion case."""
    batch_dir = results_dir.expanduser().resolve() / batch_id
    available_case_id = get_available_case_id(batch_dir, case_id)
    case_output_dir = batch_dir / available_case_id
    page_images_dir = case_output_dir / "page_images"
    all_images_dir = case_output_dir / "all_images"

    page_images_dir.mkdir(parents=True)
    all_images_dir.mkdir(parents=True)
    (all_images_dir / ".gitkeep").touch(exist_ok=True)

    return {
        "batch_dir": batch_dir,
        "case_id": available_case_id,
        "requested_case_id": case_id,
        "case_dir": case_output_dir,
        "page_images_dir": page_images_dir,
        "all_images_dir": all_images_dir,
    }


def copy_input_pdf(source_pdf_path: Path, case_output_dir: Path) -> Path:
    """Copy the source PDF into the case folder and rename it to input.pdf."""
    copied_pdf_path = case_output_dir / "input.pdf"
    shutil.copy2(source_pdf_path, copied_pdf_path)
    return copied_pdf_path


# PDF rendering


def render_pdf_pages(
    source_pdf_path: Path,
    page_images_dir: Path,
    dpi: int = 300,
) -> list[Path]:
    """Render every PDF page as a PNG image and return the saved image paths."""
    if dpi <= 0:
        raise ValueError(f"DPI must be a positive integer, got: {dpi}")

    rendered_page_paths: list[Path] = []
    zoom = dpi / 72
    render_matrix = fitz.Matrix(zoom, zoom)

    with fitz.open(source_pdf_path) as document:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            pixmap = page.get_pixmap(matrix=render_matrix, alpha=False)

            page_image_path = page_images_dir / f"{page_index}.png"
            pixmap.save(page_image_path)
            rendered_page_paths.append(page_image_path)

    return rendered_page_paths


# Metadata helpers


def write_metadata(metadata_path: Path, metadata: dict) -> None:
    """Write the case conversion metadata to metadata.json."""
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _now_iso() -> str:
    """Return the current local date and time for metadata fields."""
    return datetime.now().isoformat(timespec="seconds")


def _relative_page_paths(rendered_page_paths: list[Path], case_output_dir: Path) -> list[str]:
    """Return rendered page image paths relative to the case output folder."""
    return [
        page_image_path.relative_to(case_output_dir).as_posix()
        for page_image_path in rendered_page_paths
    ]


def _build_base_metadata(
    source_pdf_path: Path,
    case_id: str,
    dpi: int,
    created_at: str,
) -> dict:
    """Build the starting metadata dictionary before rendering begins."""
    return {
        "original_filename": source_pdf_path.name,
        "case_id": case_id,
        "created_at": created_at,
        "modified_at": created_at,
        "status": "pending",
        "page_count": 0,
        "input_file": "input.pdf",
        "page_images_folder": "page_images",
        "all_images_folder": "all_images",
        "page_images": [],
        "dpi": dpi,
    }


# Main conversion function


def convert_pdf_to_images(
    pdf_path: Path,
    results_dir: Path | None = None,
    batch_id: str | None = None,
    dpi: int = 300,
) -> dict:
    """Convert one PDF into page images and return the case metadata."""
    # 1. Validate the source PDF and decide where output should go.
    source_pdf_path = validate_pdf_path(pdf_path)
    output_results_dir = results_dir if results_dir is not None else get_default_results_dir()
    output_batch_id = batch_id if batch_id is not None else create_timestamp()
    case_id = sanitize_case_id(source_pdf_path)
    created_at = _now_iso()

    # 2. Create output folders and prepare metadata.
    output_dirs = create_case_output_dirs(
        results_dir=output_results_dir,
        batch_id=output_batch_id,
        case_id=case_id,
    )
    case_output_dir = output_dirs["case_dir"]
    output_case_id = output_dirs["case_id"]
    page_images_dir = output_dirs["page_images_dir"]
    all_images_dir = output_dirs["all_images_dir"]
    metadata_path = case_output_dir / "metadata.json"

    metadata = _build_base_metadata(
        source_pdf_path=source_pdf_path,
        case_id=output_case_id,
        dpi=dpi,
        created_at=created_at,
    )

    try:
        # 3. Copy the original PDF and render each page as a PNG.
        copy_input_pdf(source_pdf_path, case_output_dir)
        rendered_page_paths = render_pdf_pages(
            source_pdf_path,
            page_images_dir,
            dpi=dpi,
        )

        metadata.update(
            {
                "modified_at": _now_iso(),
                "status": "completed",
                "page_count": len(rendered_page_paths),
                "page_images": _relative_page_paths(
                    rendered_page_paths,
                    case_output_dir,
                ),
            }
        )
    except Exception as exc:
        # If conversion fails after folders are created, still write metadata.
        metadata.update(
            {
                "modified_at": _now_iso(),
                "status": "failed",
                "error_message": str(exc),
            }
        )

    # 4. Add useful output paths, save metadata.json, and return the same data.
    metadata.update(
        {
            "batch_id": output_batch_id,
            "requested_case_id": output_dirs["requested_case_id"],
            "case_id_was_renamed": output_case_id != output_dirs["requested_case_id"],
            "batch_dir": str(output_dirs["batch_dir"]),
            "case_dir": str(case_output_dir),
            "page_images_dir": str(page_images_dir),
            "all_images_dir": str(all_images_dir),
            "metadata_path": str(metadata_path),
        }
    )
    write_metadata(metadata_path, metadata)

    return metadata


# Optional manual test


# Local manual testing only:
# - This block runs only when this file is run directly.
# - Other modules should import convert_pdf_to_images instead.
# - PySide6 and Dataiku should not depend on this block.
# - If VS Code reports "ModuleNotFoundError: No module named 'fitz'",
#   select the project's .venv interpreter.
if __name__ == "__main__":
    test_result = convert_pdf_to_images(
        # pdf_path=Path(r"C:\Users\weibo\Downloads\All_Cases\DEID_Case 25.pdf"),
        pdf_path=Path(r"C:\Users\User\Downloads\FV_Loop_Set\DEID_FV 1.pdf"),
        dpi=300,
    )
    print(json.dumps(test_result, indent=2, ensure_ascii=False))
