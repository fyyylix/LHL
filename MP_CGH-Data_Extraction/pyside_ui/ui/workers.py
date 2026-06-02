"""Background QThread workers for the extraction, analyze and finalize stages."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from services.pipeline_runner import (
    analyze_case,
    extract_candidates_for_batch,
    finalize_case,
)


class ExtractionWorker(QThread):
    """Stage A: detect candidate crops for a batch off the UI thread."""

    progress_changed = Signal(str, int)
    file_status_changed = Signal(str, str)
    extraction_ready = Signal(dict)
    extraction_failed = Signal(str)

    def __init__(
        self,
        pdf_paths: list[Path],
        batch_name: str,
        template_name: str | None = None,
    ) -> None:
        super().__init__()
        self._pdf_paths = pdf_paths
        self._batch_name = batch_name
        self._template_name = template_name

    def run(self) -> None:
        try:
            result = extract_candidates_for_batch(
                pdf_paths=self._pdf_paths,
                batch_name=self._batch_name,
                progress_callback=self.progress_changed.emit,
                file_status_callback=self.file_status_changed.emit,
                template_name=self._template_name,
            )
        except Exception as exc:  # noqa: BLE001 - surface to UI
            self.extraction_failed.emit(str(exc))
            return
        self.extraction_ready.emit(result)


class AnalyzeWorker(QThread):
    """Stage B-pre: OCR each resolved case and flag low-confidence values."""

    analyzed = Signal(dict)
    all_done = Signal()
    analyze_failed = Signal(str)

    def __init__(self, jobs: list[dict]) -> None:
        """jobs: list of {case, selected_table, selected_fvl}."""
        super().__init__()
        self._jobs = jobs

    def run(self) -> None:
        try:
            for job in self._jobs:
                result = analyze_case(
                    job["case"],
                    job.get("selected_table"),
                    job.get("selected_fvl"),
                )
                self.analyzed.emit(result)
        except Exception as exc:  # noqa: BLE001 - surface to UI
            self.analyze_failed.emit(str(exc))
            return
        self.all_done.emit()


class FinalizeWorker(QThread):
    """Stage C: classify + truncation + report for one or more confirmed cases."""

    case_done = Signal(dict)
    all_done = Signal()
    finalize_failed = Signal(str)

    def __init__(self, jobs: list[dict]) -> None:
        """jobs: {case, selected_table, selected_fvl, important_values, value_overrides,
        save_template, template_name}."""
        super().__init__()
        self._jobs = jobs

    def run(self) -> None:
        try:
            for job in self._jobs:
                result = finalize_case(
                    job["case"],
                    job.get("selected_table"),
                    job.get("selected_fvl"),
                    important_values=job.get("important_values"),
                    value_overrides=job.get("value_overrides"),
                    save_template=job.get("save_template", False),
                    template_name=job.get("template_name"),
                )
                self.case_done.emit(result)
        except Exception as exc:  # noqa: BLE001 - surface to UI
            self.finalize_failed.emit(str(exc))
            return
        self.all_done.emit()
