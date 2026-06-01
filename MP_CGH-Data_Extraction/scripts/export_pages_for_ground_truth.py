"""Export the most relevant page from each case as a PNG for ground truth review.

Output folder (data/ground_truth/review_images/) is gitignored — it is
~46 MB of derived image data and must be regenerated when new cases are added.
The canonical ground truth labels live in data/ground_truth/ground_truth.csv.

For each case in the batch, this script:
  1. Finds the best candidate page (the one containing the spirometry values table)
  2. Saves it as data/ground_truth/review_images/<case_id>_pageN.png
  3. Writes a manifest CSV listing case_id, page used, and the image path

Usage:
    python scripts/export_pages_for_ground_truth.py
    python scripts/export_pages_for_ground_truth.py --results-dir "data/results/2026 05 08 145516"
    python scripts/export_pages_for_ground_truth.py --dpi 200   # lower DPI for faster output
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import fitz  # PyMuPDF


RESULTS_DIR_DEFAULT = Path("data/results/2026 05 08 145516")
OUTPUT_DIR_DEFAULT  = Path("data/ground_truth/review_images")

# Keywords that appear on the spirometry VALUES page (not the cover/demographics page)
SPIRO_TABLE_KEYWORDS = [
    "FVC", "FEV1", "Z-Score", "Z Score", "ZSCORE",
    "PRE", "POST", "%Pred", "%CHG", "LLN", "Pred",
]


def score_page_for_spiro_content(page: fitz.Page) -> int:
    """Return a keyword match count — higher means this page likely has the values table."""
    text = page.get_text().upper()
    return sum(1 for kw in SPIRO_TABLE_KEYWORDS if kw.upper() in text)


def find_best_page(pdf_path: Path) -> int:
    """Return the 0-based index of the page most likely to have the spirometry table."""
    with fitz.open(pdf_path) as doc:
        if doc.page_count == 1:
            return 0
        scores = [score_page_for_spiro_content(doc.load_page(i)) for i in range(doc.page_count)]
        best = max(range(len(scores)), key=lambda i: scores[i])
        # Prefer page 1 (index 1) over page 0 when scores are tied —
        # the first page is usually patient demographics.
        if doc.page_count > 1 and scores[0] == scores[1]:
            return 1
        return best


def render_page_to_png(pdf_path: Path, page_index: int, output_path: Path, dpi: int = 200) -> None:
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(page_index)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pixmap.save(str(output_path))


def run(results_dir: Path, output_dir: Path, dpi: int) -> None:
    results_dir = results_dir.expanduser().resolve()
    output_dir  = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(d for d in results_dir.iterdir() if d.is_dir())
    print(f"Found {len(case_dirs)} case directories in {results_dir}")

    manifest_path = output_dir / "manifest.csv"
    manifest_rows: list[dict] = []

    for i, case_dir in enumerate(case_dirs, start=1):
        pdf_path = case_dir / "input.pdf"
        if not pdf_path.exists():
            print(f"  [{i:02d}/{len(case_dirs)}] SKIP {case_dir.name} — no input.pdf")
            continue

        best_page = find_best_page(pdf_path)
        safe_name = case_dir.name.replace(" ", "_")
        out_png   = output_dir / f"{safe_name}_page{best_page}.png"

        render_page_to_png(pdf_path, best_page, out_png, dpi=dpi)
        print(f"  [{i:02d}/{len(case_dirs)}] {case_dir.name}  page={best_page}  {out_png.name}")

        manifest_rows.append({
            "case_id":     case_dir.name,
            "source_pdf":  pdf_path.name,
            "page_used":   best_page,
            "image_file":  out_png.name,
        })

    # Write manifest
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "source_pdf", "page_used", "image_file"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print()
    print(f"Done. {len(manifest_rows)} images written to: {output_dir}")
    print(f"Manifest: {manifest_path}")
    print()
    print("Next step:")
    print("  Open data/ground_truth/review_images/ and paste the images")
    print("  in batches to DeepSeek with the ground truth prompt.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export best spirometry page per case for ground truth review.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--output-dir",  type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--dpi", type=int, default=200, help="Render DPI (150=fast, 200=good, 300=high quality)")
    args = parser.parse_args()
    run(args.results_dir, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
