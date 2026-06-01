"""Evaluate spirometry value extraction accuracy against a ground truth CSV.

Usage
-----
Single batch evaluation:
    python scripts/evaluate_extraction.py \\
        --results-dir data/results/2026\\ 05\\ 08\\ 145516 \\
        --ground-truth data/ground_truth/ground_truth.csv

With regression detection against a previous run:
    python scripts/evaluate_extraction.py \\
        --results-dir data/results/2026\\ 05\\ 08\\ 145516 \\
        --ground-truth data/ground_truth/ground_truth.csv \\
        --baseline data/ground_truth/baseline_evaluation_report.csv

What this script does
---------------------
1. Reads data/ground_truth/ground_truth.csv to obtain the 8 reference values
   for every manually verified case.
2. Walks the --results-dir looking for one important_values_wide.csv per case
   folder.  A case folder is any immediate child of the batch directory that
   contains table_experiments/<method>/*/important_values_wide.csv, OR has a
   legacy important_values_wide.csv directly under the case folder.
3. Compares extracted values against ground truth with per-metric tolerances:
     - Z-scores (2 decimal places): absolute tolerance 0.015 (i.e. half the
       last displayed decimal, giving clean rounding headroom).
     - Percent change (1 decimal place): absolute tolerance 0.10.
4. Computes per-value accuracy, missing-value rate, wrong-value rate, and
   per-case all-correct rate.
5. If --baseline is given, flags any metric that regressed (accuracy dropped)
   compared with the baseline evaluation_report.csv from a prior run.
6. Saves evaluation_report.csv next to the batch index and prints a summary
   table to stdout.

Correctness rules in plain terms
---------------------------------
- A value counts as CORRECT  when abs(extracted - ground_truth) <= tolerance
  and neither side is missing.
- A value counts as MISSING  when the extracted value is empty / NaN and the
  ground truth has a numeric value.
- A value counts as WRONG    when the extracted value is numeric but outside
  the tolerance band (i.e. it found something, just the wrong number).
- When the ground truth field is empty / NaN ("not available"), the extracted
  result is SKIPPED and does not affect any rate.
- "important_found_count=0" in the batch index does not guarantee MISSING --
  the script reads important_values_wide.csv directly to get exact values.

Output files
------------
<results_dir>/evaluation_report.csv
    One row per (case_id, canonical_key) pair.  Columns:
        case_id, canonical_key, gt_value, extracted_value, outcome,
        abs_error, tolerance, within_tolerance, has_post_section

<results_dir>/evaluation_summary.json
    Scalar metrics: overall_accuracy, per_metric, per_case, regression_flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError as _exc:
    raise SystemExit(
        "pandas is required: pip install pandas"
    ) from _exc


# ---------------------------------------------------------------------------
# Constants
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

# Absolute tolerance per canonical key.
#
# Z-scores are reported to 2 decimal places.  We use 0.015 so that a value
# rounded to the nearest 0.01 is still accepted (half the ULP + a tiny margin).
#
# Percent-change values are reported to 1 decimal place.  We use 0.10 for the
# same rounding-headroom reason.
TOLERANCE: dict[str, float] = {
    "FVC_PRE_Z_SCORE":        0.015,
    "FEV1_PRE_Z_SCORE":       0.015,
    "FEV1_FVC_PRE_Z_SCORE":   0.015,
    "FVC_POST_Z_SCORE":       0.015,
    "FEV1_POST_Z_SCORE":      0.015,
    "FEV1_FVC_POST_Z_SCORE":  0.015,
    "FVC_POST_PERCENT_CHANGE": 0.10,
    "FEV1_POST_PERCENT_CHANGE": 0.10,
}

# Outcome labels written to evaluation_report.csv
OUTCOME_CORRECT  = "correct"
OUTCOME_WRONG    = "wrong"
OUTCOME_MISSING  = "missing"   # extracted blank, ground truth has value
OUTCOME_SKIPPED  = "skipped"   # ground truth blank (not available)

# Name of the wide CSV that the extraction pipeline writes per case
WIDE_CSV_FILENAME = "important_values_wide.csv"

# Method directory produced by table_extraction_experiments.py
EXTRACTION_METHOD = "method_1_cell_grid_ocr"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    """Holds the comparison result for one case."""
    case_id: str
    has_post_section: bool
    outcomes: dict[str, str] = field(default_factory=dict)   # key -> outcome
    extracted: dict[str, float | None] = field(default_factory=dict)
    ground_truth: dict[str, float | None] = field(default_factory=dict)
    abs_errors: dict[str, float | None] = field(default_factory=dict)
    source_csv: str = ""
    found_in_batch: bool = True


# ---------------------------------------------------------------------------
# Ground truth I/O
# ---------------------------------------------------------------------------

def load_ground_truth(ground_truth_path: Path) -> pd.DataFrame:
    """Read ground_truth.csv and return a DataFrame indexed by case_id.

    Expected columns (all others are ignored):
        case_id (str), FVC_PRE_Z_SCORE (float|blank), ..., notes (str), ...

    Raises FileNotFoundError if the file does not exist.
    Raises ValueError if case_id column is missing or has duplicates.
    """
    if not ground_truth_path.exists():
        raise FileNotFoundError(
            f"Ground truth file does not exist: {ground_truth_path}"
        )

    gt = pd.read_csv(ground_truth_path, dtype=str)
    gt.columns = [col.strip() for col in gt.columns]

    if "case_id" not in gt.columns:
        raise ValueError(
            f"ground_truth.csv must have a 'case_id' column. "
            f"Found: {list(gt.columns)}"
        )

    duplicates = gt[gt.duplicated("case_id", keep=False)]["case_id"].unique()
    if len(duplicates) > 0:
        raise ValueError(
            f"ground_truth.csv has duplicate case_id values: {list(duplicates)}"
        )

    gt = gt.set_index("case_id")
    return gt


def _parse_gt_value(raw: Any) -> float | None:
    """Convert a raw ground-truth cell to float, or None if blank/NA."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text in ("", "nan", "NaN", "NA", "N/A", "n/a", "none", "None"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Batch / case discovery
# ---------------------------------------------------------------------------

def discover_case_dirs(results_dir: Path) -> list[Path]:
    """Return sorted immediate child directories of results_dir.

    These are the per-case folders created by the PDF converter.  We only
    inspect direct children (depth 1) because the batch directory is the
    immediate parent.
    """
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    return sorted(
        child for child in results_dir.iterdir()
        if child.is_dir()
    )


def find_wide_csv(case_dir: Path) -> Path | None:
    """Return the first important_values_wide.csv found inside a case folder.

    Search order (most specific first):
    1. case_dir/table_experiments/<method>/<table_id>/important_values_wide.csv
    2. case_dir/table_experiments/<method>/important_values_wide.csv
    3. case_dir/important_values_wide.csv   (legacy/direct placement)

    Returns None if none is found.
    """
    # Pattern 1: deep inside a per-table subfolder
    deep_matches = sorted(
        case_dir.glob(
            f"table_experiments/{EXTRACTION_METHOD}/*/important_values_wide.csv"
        )
    )
    if deep_matches:
        # Return the one with the most important values found, as a proxy for
        # the "best" table.  Since we cannot load all and pick without I/O
        # overhead, just return the first found (alphabetical = table_000 first).
        return deep_matches[0]

    # Pattern 2: method-level wide CSV (not per-table subdir)
    method_level = (
        case_dir / "table_experiments" / EXTRACTION_METHOD / WIDE_CSV_FILENAME
    )
    if method_level.exists():
        return method_level

    # Pattern 3: legacy location
    legacy = case_dir / WIDE_CSV_FILENAME
    if legacy.exists():
        return legacy

    return None


def _find_best_wide_csv(case_dir: Path) -> tuple[Path | None, bool]:
    """Return (wide_csv_path, has_post_section).

    Among all candidate wide CSVs inside a case folder, select the one where
    has_post_section == True if any exists (because that table is the main
    spirometry results table).  Fall back to the first found.

    Returns (None, False) when no wide CSV exists in the case folder at all.
    """
    all_matches = sorted(
        case_dir.glob(
            f"table_experiments/{EXTRACTION_METHOD}/*/important_values_wide.csv"
        )
    )

    # Also include the method-level and legacy locations
    for extra in [
        case_dir / "table_experiments" / EXTRACTION_METHOD / WIDE_CSV_FILENAME,
        case_dir / WIDE_CSV_FILENAME,
    ]:
        if extra.exists() and extra not in all_matches:
            all_matches.append(extra)

    if not all_matches:
        return None, False

    # Prefer the one that says has_post_section == True
    for candidate in all_matches:
        try:
            df = pd.read_csv(candidate, dtype=str, nrows=1)
            post_val = str(df.get("has_post_section", [""])[0]).strip().lower()
            if post_val in ("true", "1", "yes"):
                return candidate, True
        except Exception:
            continue

    return all_matches[0], False


def read_wide_csv(csv_path: Path) -> dict[str, Any]:
    """Read important_values_wide.csv and return a flat dict of values.

    Returns a dict with keys from IMPORTANT_CANONICAL_KEYS and a
    'has_post_section' bool.  Missing or unreadable values become None.
    """
    result: dict[str, Any] = {key: None for key in IMPORTANT_CANONICAL_KEYS}
    result["has_post_section"] = False

    try:
        df = pd.read_csv(csv_path, dtype=str, nrows=1)
        df.columns = [col.strip() for col in df.columns]

        if df.empty:
            return result

        row = df.iloc[0]

        post_val = str(row.get("has_post_section", "")).strip().lower()
        result["has_post_section"] = post_val in ("true", "1", "yes")

        for key in IMPORTANT_CANONICAL_KEYS:
            if key in row.index:
                raw = str(row[key]).strip()
                if raw in ("", "nan", "NaN", "NA", "N/A", "n/a", "none", "None"):
                    result[key] = None
                else:
                    try:
                        result[key] = float(raw)
                    except ValueError:
                        result[key] = None

    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------

def compare_case(
    case_id: str,
    extracted: dict[str, Any],
    gt_row: pd.Series,
) -> CaseResult:
    """Compare one case's extracted values against its ground truth row."""
    has_post = bool(extracted.get("has_post_section", False))
    result = CaseResult(case_id=case_id, has_post_section=has_post)

    for key in IMPORTANT_CANONICAL_KEYS:
        gt_val = _parse_gt_value(gt_row.get(key, None))
        ext_val = extracted.get(key, None)

        result.ground_truth[key] = gt_val
        result.extracted[key] = ext_val

        if gt_val is None:
            # Ground truth says "not available" — skip this cell entirely
            result.outcomes[key] = OUTCOME_SKIPPED
            result.abs_errors[key] = None
            continue

        if ext_val is None:
            result.outcomes[key] = OUTCOME_MISSING
            result.abs_errors[key] = None
            continue

        abs_err = abs(float(ext_val) - float(gt_val))
        result.abs_errors[key] = round(abs_err, 6)
        tol = TOLERANCE[key]

        if abs_err <= tol:
            result.outcomes[key] = OUTCOME_CORRECT
        else:
            result.outcomes[key] = OUTCOME_WRONG

    return result


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def _outcome_counts(
    results: list[CaseResult],
    key: str,
) -> dict[str, int]:
    """Count outcome types for one canonical key across all cases."""
    counts: dict[str, int] = {
        OUTCOME_CORRECT: 0,
        OUTCOME_WRONG: 0,
        OUTCOME_MISSING: 0,
        OUTCOME_SKIPPED: 0,
        "not_in_batch": 0,
    }
    for r in results:
        if not r.found_in_batch:
            counts["not_in_batch"] += 1
        else:
            counts[r.outcomes.get(key, OUTCOME_MISSING)] += 1
    return counts


def compute_per_metric_stats(
    results: list[CaseResult],
) -> dict[str, dict[str, Any]]:
    """Compute accuracy metrics for each of the 8 canonical keys."""
    stats: dict[str, dict[str, Any]] = {}

    for key in IMPORTANT_CANONICAL_KEYS:
        counts = _outcome_counts(results, key)
        evaluated = counts[OUTCOME_CORRECT] + counts[OUTCOME_WRONG] + counts[OUTCOME_MISSING] + counts["not_in_batch"]
        correct = counts[OUTCOME_CORRECT]
        accuracy = round(correct / evaluated, 4) if evaluated > 0 else None
        missing_rate = round(
            (counts[OUTCOME_MISSING] + counts["not_in_batch"]) / evaluated, 4
        ) if evaluated > 0 else None
        wrong_rate = round(counts[OUTCOME_WRONG] / evaluated, 4) if evaluated > 0 else None

        stats[key] = {
            "correct": correct,
            "wrong": counts[OUTCOME_WRONG],
            "missing": counts[OUTCOME_MISSING] + counts["not_in_batch"],
            "skipped": counts[OUTCOME_SKIPPED],
            "evaluated": evaluated,
            "accuracy": accuracy,
            "missing_rate": missing_rate,
            "wrong_rate": wrong_rate,
            "tolerance": TOLERANCE[key],
        }

    return stats


def compute_per_case_stats(results: list[CaseResult]) -> dict[str, dict[str, Any]]:
    """Compute per-case all-8-correct flag and outcome summary."""
    per_case: dict[str, dict[str, Any]] = {}

    for r in results:
        if not r.found_in_batch:
            per_case[r.case_id] = {
                "all_correct": False,
                "found_in_batch": False,
                "correct_count": 0,
                "wrong_count": 0,
                "missing_count": 0,
                "skipped_count": 0,
                "evaluated_count": 0,
            }
            continue

        outcome_vals = list(r.outcomes.values())
        correct_n   = outcome_vals.count(OUTCOME_CORRECT)
        wrong_n     = outcome_vals.count(OUTCOME_WRONG)
        missing_n   = outcome_vals.count(OUTCOME_MISSING)
        skipped_n   = outcome_vals.count(OUTCOME_SKIPPED)
        evaluated_n = correct_n + wrong_n + missing_n

        # A case is "all correct" when every non-skipped value is correct
        all_correct = (evaluated_n > 0) and (correct_n == evaluated_n)

        per_case[r.case_id] = {
            "all_correct": all_correct,
            "found_in_batch": True,
            "correct_count": correct_n,
            "wrong_count": wrong_n,
            "missing_count": missing_n,
            "skipped_count": skipped_n,
            "evaluated_count": evaluated_n,
        }

    return per_case


def compute_overall_accuracy(per_metric: dict[str, dict[str, Any]]) -> float | None:
    """Return mean accuracy across all 8 metrics."""
    accuracies = [
        v["accuracy"]
        for v in per_metric.values()
        if v["accuracy"] is not None
    ]
    if not accuracies:
        return None
    return round(sum(accuracies) / len(accuracies), 4)


# ---------------------------------------------------------------------------
# Regression detection
# ---------------------------------------------------------------------------

def detect_regressions(
    per_metric: dict[str, dict[str, Any]],
    baseline_path: Path,
) -> dict[str, dict[str, Any]]:
    """Compare current per-metric accuracy against a baseline evaluation_report.

    The baseline must be an evaluation_report.csv produced by a prior run.
    We reconstruct per-metric accuracy from that file and flag any key where
    current accuracy < baseline accuracy.

    Returns a dict: key -> {"baseline_accuracy": float, "current_accuracy":
    float, "regressed": bool, "delta": float}.
    """
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Baseline evaluation report not found: {baseline_path}"
        )

    try:
        baseline_df = pd.read_csv(baseline_path, dtype=str)
        baseline_df.columns = [col.strip() for col in baseline_df.columns]
    except Exception as exc:
        raise ValueError(f"Could not read baseline CSV: {exc}") from exc

    # Reconstruct accuracy from baseline rows: per (canonical_key, outcome)
    baseline_counts: dict[str, dict[str, int]] = {
        key: {OUTCOME_CORRECT: 0, OUTCOME_WRONG: 0, OUTCOME_MISSING: 0}
        for key in IMPORTANT_CANONICAL_KEYS
    }

    for _, row in baseline_df.iterrows():
        key = str(row.get("canonical_key", "")).strip()
        outcome = str(row.get("outcome", "")).strip()
        if key in baseline_counts and outcome in (OUTCOME_CORRECT, OUTCOME_WRONG, OUTCOME_MISSING):
            baseline_counts[key][outcome] += 1

    regressions: dict[str, dict[str, Any]] = {}

    for key in IMPORTANT_CANONICAL_KEYS:
        bc = baseline_counts[key]
        b_evaluated = bc[OUTCOME_CORRECT] + bc[OUTCOME_WRONG] + bc[OUTCOME_MISSING]
        b_accuracy = round(bc[OUTCOME_CORRECT] / b_evaluated, 4) if b_evaluated > 0 else None
        c_accuracy = per_metric[key]["accuracy"]

        if b_accuracy is None or c_accuracy is None:
            regressed = False
            delta = None
        else:
            delta = round(c_accuracy - b_accuracy, 4)
            regressed = c_accuracy < b_accuracy

        regressions[key] = {
            "baseline_accuracy": b_accuracy,
            "current_accuracy": c_accuracy,
            "regressed": regressed,
            "delta": delta,
        }

    return regressions


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def build_report_rows(
    results: list[CaseResult],
) -> list[dict[str, Any]]:
    """Flatten CaseResult list into one row per (case_id, canonical_key)."""
    rows: list[dict[str, Any]] = []

    for r in results:
        for key in IMPORTANT_CANONICAL_KEYS:
            gt_val  = r.ground_truth.get(key)
            ext_val = r.extracted.get(key)
            outcome = r.outcomes.get(key, OUTCOME_MISSING)
            abs_err = r.abs_errors.get(key)

            rows.append({
                "case_id":          r.case_id,
                "canonical_key":    key,
                "found_in_batch":   r.found_in_batch,
                "has_post_section": r.has_post_section,
                "gt_value":         "" if gt_val  is None else gt_val,
                "extracted_value":  "" if ext_val is None else ext_val,
                "outcome":          outcome,
                "abs_error":        "" if abs_err is None else round(abs_err, 6),
                "tolerance":        TOLERANCE[key],
                "within_tolerance": outcome == OUTCOME_CORRECT,
                "source_csv":       r.source_csv,
            })

    return rows


def write_report_csv(report_rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write the per-(case, key) evaluation report CSV."""
    if not report_rows:
        print("[evaluate] Warning: no report rows to write.")
        return

    fieldnames = list(report_rows[0].keys())
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)


def write_summary_json(
    summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Write the scalar summary metrics to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Console printing
# ---------------------------------------------------------------------------

def _pct(value: float | None) -> str:
    if value is None:
        return "  N/A  "
    return f"{value * 100:5.1f}%"


def print_summary_table(
    per_metric: dict[str, dict[str, Any]],
    per_case: dict[str, dict[str, Any]],
    overall_accuracy: float | None,
    regressions: dict[str, dict[str, Any]] | None,
    results_dir: Path,
    n_gt_cases: int,
    n_batch_cases: int,
    n_matched_cases: int,
) -> None:
    """Print a compact summary table to stdout."""
    sep = "-" * 72
    print()
    print("=" * 72)
    print("  ASAS Extraction Evaluation Report")
    print(f"  Batch:        {results_dir}")
    print(f"  Run at:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  GT cases:     {n_gt_cases}  |  Batch cases: {n_batch_cases}  |  Matched: {n_matched_cases}")
    print("=" * 72)
    print()
    print(f"  {'Metric':<30} {'Acc':>7}  {'Wrong':>7}  {'Missing':>9}  {'Skipped':>8}  {'N':>4}", end="")
    if regressions:
        print(f"  {'Regr?':>6}", end="")
    print()
    print(sep)

    for key in IMPORTANT_CANONICAL_KEYS:
        s = per_metric[key]
        short_key = key.replace("_Z_SCORE", "_Z").replace("_PERCENT_CHANGE", "_%CHG")
        reg_marker = ""
        if regressions and regressions[key]["regressed"]:
            delta = regressions[key]["delta"]
            reg_marker = f"  {'v' + str(round(abs(delta)*100,1))+'%':>6}"
        elif regressions:
            reg_marker = f"  {'OK':>6}"
        print(
            f"  {short_key:<30} "
            f"{_pct(s['accuracy']):>7}  "
            f"{_pct(s['wrong_rate']):>7}  "
            f"{_pct(s['missing_rate']):>9}  "
            f"{s['skipped']:>8}  "
            f"{s['evaluated']:>4}"
            f"{reg_marker}"
        )

    print(sep)
    print(f"  {'OVERALL (mean accuracy)':<30} {_pct(overall_accuracy):>7}")
    print()

    all_correct_cases = sum(
        1 for v in per_case.values() if v.get("all_correct", False)
    )
    total_evaluated_cases = sum(
        1 for v in per_case.values() if v.get("found_in_batch", False)
    )
    case_rate = (
        round(all_correct_cases / total_evaluated_cases, 4)
        if total_evaluated_cases > 0 else None
    )
    print(f"  Per-case all-correct rate: {_pct(case_rate)}  "
          f"({all_correct_cases}/{total_evaluated_cases} cases)")
    print()

    # Cases not found in batch
    missing_from_batch = [
        case_id for case_id, v in per_case.items()
        if not v.get("found_in_batch", True)
    ]
    if missing_from_batch:
        print(f"  Cases in GT but not in batch ({len(missing_from_batch)}):")
        for c in missing_from_batch[:10]:
            print(f"    - {c}")
        if len(missing_from_batch) > 10:
            print(f"    ... and {len(missing_from_batch) - 10} more")
        print()

    if regressions:
        regressed_keys = [k for k, v in regressions.items() if v["regressed"]]
        if regressed_keys:
            print(f"  REGRESSIONS DETECTED ({len(regressed_keys)}):")
            for k in regressed_keys:
                r = regressions[k]
                print(f"    {k}: {_pct(r['baseline_accuracy'])} -> {_pct(r['current_accuracy'])} "
                      f"(delta {round((r['delta'] or 0)*100, 1)}%)")
            print()
        else:
            print("  No regressions detected vs baseline.")
            print()

    print("=" * 72)
    print()


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------

def run_evaluation(
    results_dir: Path,
    ground_truth_path: Path,
    baseline_path: Path | None,
    output_report_path: Path | None,
) -> dict[str, Any]:
    """Execute the full evaluation pipeline and return the summary dict.

    Parameters
    ----------
    results_dir:
        The batch results folder (e.g. data/results/2026 05 08 145516).
    ground_truth_path:
        Path to data/ground_truth/ground_truth.csv.
    baseline_path:
        Optional path to a prior evaluation_report.csv for regression detection.
    output_report_path:
        Where to write evaluation_report.csv.  Defaults to
        results_dir/evaluation_report.csv.

    Returns
    -------
    dict with keys: overall_accuracy, per_metric, per_case, regressions,
    report_path, summary_path.
    """
    results_dir = results_dir.expanduser().resolve()
    ground_truth_path = ground_truth_path.expanduser().resolve()

    # 1. Load ground truth
    print(f"[evaluate] Loading ground truth from: {ground_truth_path}")
    gt_df = load_ground_truth(ground_truth_path)
    gt_case_ids: set[str] = set(gt_df.index.tolist())
    print(f"[evaluate] Ground truth: {len(gt_case_ids)} cases")

    # 2. Discover case directories in the batch
    print(f"[evaluate] Scanning batch directory: {results_dir}")
    case_dirs = discover_case_dirs(results_dir)
    batch_case_ids: set[str] = {d.name for d in case_dirs}
    print(f"[evaluate] Batch case directories found: {len(batch_case_ids)}")

    # 3. Match cases: GT cases are authoritative; batch-only cases are skipped
    matched_case_ids = gt_case_ids & batch_case_ids
    gt_only_case_ids = gt_case_ids - batch_case_ids
    print(f"[evaluate] Matched: {len(matched_case_ids)}  |  "
          f"GT-only (not in batch): {len(gt_only_case_ids)}  |  "
          f"Batch-only (skipped): {len(batch_case_ids - gt_case_ids)}")

    # 4. Compare each case
    results: list[CaseResult] = []

    # Cases in GT but not in batch — count as fully missing
    for case_id in sorted(gt_only_case_ids):
        r = CaseResult(case_id=case_id, has_post_section=False, found_in_batch=False)
        for key in IMPORTANT_CANONICAL_KEYS:
            gt_val = _parse_gt_value(gt_df.loc[case_id].get(key, None))
            r.ground_truth[key] = gt_val
            r.extracted[key] = None
            r.outcomes[key] = OUTCOME_MISSING if gt_val is not None else OUTCOME_SKIPPED
            r.abs_errors[key] = None
        results.append(r)

    # Cases present in both GT and batch
    case_dir_by_name: dict[str, Path] = {d.name: d for d in case_dirs}
    for case_id in sorted(matched_case_ids):
        case_dir = case_dir_by_name[case_id]
        wide_csv, has_post = _find_best_wide_csv(case_dir)

        if wide_csv is None:
            print(f"[evaluate] WARNING: no {WIDE_CSV_FILENAME} found in {case_dir}")
            extracted: dict[str, Any] = {k: None for k in IMPORTANT_CANONICAL_KEYS}
            extracted["has_post_section"] = False
            source_csv = ""
        else:
            extracted = read_wide_csv(wide_csv)
            extracted["has_post_section"] = has_post
            source_csv = str(wide_csv.relative_to(results_dir))

        r = compare_case(
            case_id=case_id,
            extracted=extracted,
            gt_row=gt_df.loc[case_id],
        )
        r.source_csv = source_csv
        results.append(r)

    # 5. Compute metrics
    per_metric = compute_per_metric_stats(results)
    per_case   = compute_per_case_stats(results)
    overall    = compute_overall_accuracy(per_metric)

    # 6. Regression detection
    regressions: dict[str, dict[str, Any]] | None = None
    if baseline_path is not None:
        baseline_path = baseline_path.expanduser().resolve()
        print(f"[evaluate] Checking regressions against: {baseline_path}")
        regressions = detect_regressions(per_metric, baseline_path)

    # 7. Write outputs
    if output_report_path is None:
        output_report_path = results_dir / "evaluation_report.csv"

    report_rows = build_report_rows(results)
    write_report_csv(report_rows, output_report_path)
    print(f"[evaluate] Evaluation report written: {output_report_path}")

    summary_path = output_report_path.parent / "evaluation_summary.json"
    summary: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "results_dir": str(results_dir),
        "ground_truth_path": str(ground_truth_path),
        "n_gt_cases": len(gt_case_ids),
        "n_batch_cases": len(batch_case_ids),
        "n_matched_cases": len(matched_case_ids),
        "overall_accuracy": overall,
        "per_metric": per_metric,
        "per_case": per_case,
        "regressions": regressions,
        "report_csv": str(output_report_path),
        "summary_json": str(summary_path),
    }
    write_summary_json(summary, summary_path)
    print(f"[evaluate] Summary JSON written: {summary_path}")

    # 8. Print console table
    print_summary_table(
        per_metric=per_metric,
        per_case=per_case,
        overall_accuracy=overall,
        regressions=regressions,
        results_dir=results_dir,
        n_gt_cases=len(gt_case_ids),
        n_batch_cases=len(batch_case_ids),
        n_matched_cases=len(matched_case_ids),
    )

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate spirometry extraction accuracy against manually "
            "verified ground truth."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help=(
            "Path to a batch results directory "
            "(e.g. data/results/2026\\ 05\\ 08\\ 145516)."
        ),
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        required=True,
        help="Path to data/ground_truth/ground_truth.csv.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=(
            "Optional path to a prior evaluation_report.csv for regression "
            "detection.  When omitted, regression checks are skipped."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Where to write evaluation_report.csv.  Defaults to "
            "<results-dir>/evaluation_report.csv."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point.  Returns 0 on success, 1 if regressions are detected."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = run_evaluation(
            results_dir=args.results_dir,
            ground_truth_path=args.ground_truth,
            baseline_path=args.baseline,
            output_report_path=args.output,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[evaluate] ERROR: {exc}", file=sys.stderr)
        return 1

    # Return exit code 1 if any regression was detected (useful for CI gates)
    regressions = summary.get("regressions") or {}
    if any(v.get("regressed") for v in regressions.values()):
        print("[evaluate] EXIT 1: regressions detected.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
