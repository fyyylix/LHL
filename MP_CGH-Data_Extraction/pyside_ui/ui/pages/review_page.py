"""Two-phase review: (1) confirm the FVL + table crop, (2) correct low-confidence values.

Phase 1 (crop): the model/template pick is pre-highlighted; the user confirms or picks the
correct candidate. On confirm the table crop is OCR'd.
Phase 2 (values): if any key value's OCR confidence is below the configured threshold, the
user compares the crop against editable value fields (low ones highlighted) and corrects
them. Saving regenerates the report with the corrected numbers.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.workers import AnalyzeWorker, FinalizeWorker

_PAGE_VIEW_WIDTH = 460
_FVL_COLOR = QColor("#1766c2")
_TABLE_COLOR = QColor("#e2862b")
_FAINT_COLOR = QColor(120, 130, 150, 150)

# Display order + labels for the eight key values.
VALUE_LABELS: list[tuple[str, str]] = [
    ("FVC_PRE_Z_SCORE", "FVC · Pre Z"),
    ("FVC_POST_Z_SCORE", "FVC · Post Z"),
    ("FVC_POST_PERCENT_CHANGE", "FVC · %CHG"),
    ("FEV1_PRE_Z_SCORE", "FEV1 · Pre Z"),
    ("FEV1_POST_Z_SCORE", "FEV1 · Post Z"),
    ("FEV1_POST_PERCENT_CHANGE", "FEV1 · %CHG"),
    ("FEV1_FVC_PRE_Z_SCORE", "FEV1/FVC · Pre Z"),
    ("FEV1_FVC_POST_Z_SCORE", "FEV1/FVC · Post Z"),
]


def _pct(value) -> str:
    """Format a 0-1 confidence as a percentage, or '?' when unknown."""
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "?"


class ReviewPage(QWidget):
    """Review crops, then correct low-confidence values, for cases needing verification."""

    case_finalized = Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self._cases: list[dict] = []
        self._current_index: int = -1
        self._selected_fvl: dict | None = None
        self._selected_table: dict | None = None
        self._analyze_worker: AnalyzeWorker | None = None
        self._finalize_worker: FinalizeWorker | None = None
        self._value_inputs: dict[str, QLineEdit] = {}

        self._queue_list: QListWidget
        self._stack: QStackedWidget
        self._page_view: QLabel
        self._fvl_row: QHBoxLayout
        self._table_row: QHBoxLayout
        self._save_template_check: QCheckBox
        self._template_name_input: QLineEdit
        self._confirm_button: QPushButton
        self._status_label: QLabel
        self._model_pick_label: QLabel
        self._values_crop_view: QLabel
        self._values_grid: QGridLayout
        self._values_status_label: QLabel

        self._build_ui()
        self._update_empty_state()

    # ---- layout ----------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        page_frame = QFrame()
        page_frame.setObjectName("pageSurface")
        page_layout = QVBoxLayout(page_frame)
        page_layout.setContentsMargins(24, 24, 24, 24)
        page_layout.setSpacing(16)

        title_label = QLabel("Review")
        title_label.setObjectName("pageTitle")
        page_layout.addWidget(title_label)

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        content_row.addWidget(self._build_queue_panel())

        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_crop_page())   # index 0
        self._stack.addWidget(self._build_value_page())  # index 1
        content_row.addWidget(self._stack, 1)

        page_layout.addLayout(content_row, 1)
        layout.addWidget(page_frame)

    def _build_queue_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel.setFixedWidth(240)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 16, 16, 16)
        panel_layout.setSpacing(10)

        title = QLabel("Cases to Review")
        title.setObjectName("sectionTitle")
        panel_layout.addWidget(title)

        self._queue_list = QListWidget()
        self._queue_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._queue_list.currentRowChanged.connect(self._on_queue_row_changed)
        panel_layout.addWidget(self._queue_list, 1)

        return panel

    # ---- phase 1: crop selection ------------------------------------------------

    def _build_crop_page(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setSpacing(12)

        instruction = QLabel(
            "Step 1 of up to 2 — Confirm the crops the model detected, or click the correct "
            "candidate below, then continue."
        )
        instruction.setObjectName("detailText")
        instruction.setWordWrap(True)
        panel_layout.addWidget(instruction)

        legend_row = QHBoxLayout()
        legend_row.setSpacing(18)
        fvl_legend = QLabel("● Flow-volume loop")
        fvl_legend.setStyleSheet("color: #1766c2; font-weight: 600;")
        table_legend = QLabel("● Table")
        table_legend.setStyleSheet("color: #e2862b; font-weight: 600;")
        legend_row.addWidget(fvl_legend)
        legend_row.addWidget(table_legend)
        legend_row.addStretch(1)
        panel_layout.addLayout(legend_row)

        self._page_view = QLabel("No case selected")
        self._page_view.setObjectName("detailText")
        self._page_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._page_view.setMinimumWidth(_PAGE_VIEW_WIDTH)
        page_scroll = QScrollArea()
        page_scroll.setWidgetResizable(True)
        page_scroll.setWidget(self._page_view)
        page_scroll.setFrameShape(QFrame.Shape.NoFrame)

        controls = QFrame()
        controls.setObjectName("sidePanel")
        controls.setFixedWidth(320)
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(14, 14, 14, 14)
        controls_layout.setSpacing(10)

        self._model_pick_label = QLabel("")
        self._model_pick_label.setObjectName("detailText")
        self._model_pick_label.setWordWrap(True)
        controls_layout.addWidget(self._model_pick_label)

        fvl_label = QLabel("Flow-volume loop")
        fvl_label.setObjectName("fieldLabel")
        controls_layout.addWidget(fvl_label)
        controls_layout.addLayout(self._build_thumbnail_row("fvl"))

        table_label = QLabel("Table")
        table_label.setObjectName("fieldLabel")
        controls_layout.addWidget(table_label)
        controls_layout.addLayout(self._build_thumbnail_row("table"))

        controls_layout.addStretch(1)

        self._save_template_check = QCheckBox("Save as layout template")
        controls_layout.addWidget(self._save_template_check)

        self._template_name_input = QLineEdit()
        self._template_name_input.setPlaceholderText("Template name (e.g. CGH standard)")
        controls_layout.addWidget(self._template_name_input)

        self._status_label = QLabel("")
        self._status_label.setObjectName("detailText")
        self._status_label.setWordWrap(True)
        controls_layout.addWidget(self._status_label)

        self._confirm_button = QPushButton("Confirm Crops")
        self._confirm_button.clicked.connect(self._confirm_crop)
        controls_layout.addWidget(self._confirm_button)

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(page_scroll, 1)
        body.addWidget(controls)
        panel_layout.addLayout(body, 1)

        return panel

    def _build_thumbnail_row(self, kind: str) -> QHBoxLayout:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(96)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(8)
        row.addStretch(1)
        scroll.setWidget(container)

        if kind == "fvl":
            self._fvl_row = row
        else:
            self._table_row = row

        wrapper = QHBoxLayout()
        wrapper.addWidget(scroll)
        return wrapper

    # ---- phase 2: value correction ----------------------------------------------

    def _build_value_page(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setSpacing(12)

        instruction = QLabel(
            "Step 2 of 2 — Some values had low OCR confidence (highlighted). Compare them "
            "with the table crop on the left and correct any that are wrong, then generate "
            "the report."
        )
        instruction.setObjectName("detailText")
        instruction.setWordWrap(True)
        panel_layout.addWidget(instruction)

        body = QHBoxLayout()
        body.setSpacing(16)

        self._values_crop_view = QLabel("Crop unavailable")
        self._values_crop_view.setObjectName("detailText")
        self._values_crop_view.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        crop_scroll = QScrollArea()
        crop_scroll.setWidgetResizable(True)
        crop_scroll.setWidget(self._values_crop_view)
        crop_scroll.setFrameShape(QFrame.Shape.NoFrame)
        body.addWidget(crop_scroll, 1)

        right = QFrame()
        right.setObjectName("sidePanel")
        right.setFixedWidth(360)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(14, 14, 14, 14)
        right_layout.setSpacing(10)

        header = QGridLayout()
        header.addWidget(self._column_label("Value"), 0, 0)
        header.addWidget(self._column_label("Conf."), 0, 1)
        header.addWidget(self._column_label("Correct value"), 0, 2)
        right_layout.addLayout(header)

        grid_host = QWidget()
        self._values_grid = QGridLayout(grid_host)
        self._values_grid.setContentsMargins(0, 0, 0, 0)
        self._values_grid.setVerticalSpacing(6)
        grid_scroll = QScrollArea()
        grid_scroll.setWidgetResizable(True)
        grid_scroll.setWidget(grid_host)
        grid_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_layout.addWidget(grid_scroll, 1)

        self._values_status_label = QLabel("")
        self._values_status_label.setObjectName("detailText")
        self._values_status_label.setWordWrap(True)
        right_layout.addWidget(self._values_status_label)

        save_button = QPushButton("Save Corrections & Generate Report")
        save_button.clicked.connect(lambda: self._confirm_values(apply_overrides=True))
        right_layout.addWidget(save_button)

        ok_button = QPushButton("Values Look Correct")
        ok_button.setProperty("buttonRole", "secondary")
        ok_button.clicked.connect(lambda: self._confirm_values(apply_overrides=False))
        right_layout.addWidget(ok_button)

        body.addWidget(right)
        panel_layout.addLayout(body, 1)
        return panel

    def _column_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    # ---- public API ------------------------------------------------------------

    def set_cases(self, cases: list[dict]) -> None:
        """Load cases needing review. Each case carries 'review_phase' ('crop'|'values')."""
        self._cases = [case for case in cases if case.get("resolution") != "failed"]
        for case in self._cases:
            case.setdefault("review_phase", "crop")
        self._queue_list.clear()
        for case in self._cases:
            self._queue_list.addItem(QListWidgetItem(self._queue_label(case)))
        if self._cases:
            self._queue_list.setCurrentRow(0)
        self._update_empty_state()

    def add_cases(self, cases: list[dict]) -> None:
        """Append more cases (e.g. low-confidence cases discovered after analysis)."""
        new_cases = [case for case in cases if case.get("resolution") != "failed"]
        for case in new_cases:
            case.setdefault("review_phase", "values")
            self._cases.append(case)
            self._queue_list.addItem(QListWidgetItem(self._queue_label(case)))
        self._update_empty_state()
        if self._current_index < 0 and self._cases:
            self._queue_list.setCurrentRow(0)

    def _queue_label(self, case: dict) -> str:
        phase = case.get("review_phase", "crop")
        suffix = "check values" if phase == "values" else (
            "model pick" if case.get("resolution") == "model" else "needs crop"
        )
        return f"{case.get('case_id', '?')}  ({suffix})"

    # ---- case display ------------------------------------------------------------

    def _on_queue_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._cases):
            self._show_case(row)

    def _show_case(self, index: int) -> None:
        self._current_index = index
        case = self._cases[index]
        if case.get("review_phase") == "values":
            self._show_value_correction(case)
        else:
            self._show_crop_selection(case)

    def _show_crop_selection(self, case: dict) -> None:
        self._stack.setCurrentIndex(0)
        self._selected_fvl = case.get("selected_fvl")
        self._selected_table = case.get("selected_table")
        self._template_name_input.setText(case.get("template_name") or case.get("case_id", ""))
        self._status_label.setText("")
        self._confirm_button.setEnabled(True)
        self._model_pick_label.setText(self._model_pick_summary(case))
        self._populate_thumbnails(case)
        self._render_page_overlay(case)

    def _model_pick_summary(self, case: dict) -> str:
        if case.get("resolution") == "model":
            parts = []
            fvl = case.get("selected_fvl") or {}
            table = case.get("selected_table") or {}
            if fvl.get("id"):
                parts.append(f"loop {fvl['id']} ({_pct(fvl.get('confidence'))})")
            if table.get("id"):
                parts.append(f"table {table['id']} ({_pct(table.get('confidence'))})")
            return "Model pick: " + ", ".join(parts) if parts else "Model made no confident pick — please select."
        return "No model pick — please select the correct crops below."

    def _populate_thumbnails(self, case: dict) -> None:
        pool = self._candidate_pool(case)
        self._fill_thumbnail_row(self._fvl_row, pool, "fvl")
        self._fill_thumbnail_row(self._table_row, pool, "table")

    def _candidate_pool(self, case: dict) -> list[dict]:
        candidates = case.get("candidates", {})
        return candidates.get("all") or (
            candidates.get("table", []) + candidates.get("fvl", [])
        )

    def _fill_thumbnail_row(self, row: QHBoxLayout, candidates: list[dict], kind: str) -> None:
        while row.count() > 1:  # keep the trailing stretch
            item = row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        selected = self._selected_fvl if kind == "fvl" else self._selected_table
        for candidate in candidates:
            button = QPushButton()
            button.setCheckable(True)
            button.setFixedSize(QSize(78, 78))
            button.setIconSize(QSize(68, 68))
            button.setToolTip(str(candidate.get("id", "")))
            image_path = candidate.get("image")
            if image_path and Path(image_path).exists():
                button.setIcon(QIcon(QPixmap(image_path)))
            else:
                button.setText(str(candidate.get("id", "?")))
            if selected and candidate.get("id") == selected.get("id"):
                button.setChecked(True)
            button.clicked.connect(
                lambda _checked=False, c=candidate, k=kind: self._select_candidate(c, k)
            )
            row.insertWidget(row.count() - 1, button)

    def _select_candidate(self, candidate: dict, kind: str) -> None:
        if kind == "fvl":
            self._selected_fvl = candidate
            self._refresh_checked(self._fvl_row, candidate)
        else:
            self._selected_table = candidate
            self._refresh_checked(self._table_row, candidate)
        if self._current_index >= 0:
            self._render_page_overlay(self._cases[self._current_index])

    def _refresh_checked(self, row: QHBoxLayout, candidate: dict) -> None:
        for i in range(row.count()):
            widget = row.itemAt(i).widget()
            if isinstance(widget, QPushButton):
                widget.setChecked(widget.toolTip() == str(candidate.get("id", "")))

    def _render_page_overlay(self, case: dict) -> None:
        page_image = case.get("page_image")
        if not page_image or not Path(page_image).exists():
            self._page_view.setText("Page image unavailable")
            return
        source = QPixmap(page_image)
        if source.isNull():
            self._page_view.setText("Page image could not be loaded")
            return
        scaled = source.scaledToWidth(_PAGE_VIEW_WIDTH, Qt.TransformationMode.SmoothTransformation)
        painter = QPainter(scaled)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_candidates(painter, scaled, self._candidate_pool(case), _FAINT_COLOR)
        if self._selected_table:
            self._draw_box(painter, scaled, self._selected_table, _TABLE_COLOR, 3)
        if self._selected_fvl:
            self._draw_box(painter, scaled, self._selected_fvl, _FVL_COLOR, 3)
        painter.end()
        self._page_view.setPixmap(scaled)

    def _draw_candidates(self, painter, pixmap, candidates, color) -> None:
        for candidate in candidates:
            self._draw_box(painter, pixmap, candidate, color, 1)

    def _draw_box(self, painter, pixmap, candidate, color, width) -> None:
        box = candidate.get("normalized_bbox")
        if not box:
            return
        painter.setPen(QPen(color, width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(
            int(box["x"] * pixmap.width()),
            int(box["y"] * pixmap.height()),
            int(box["width"] * pixmap.width()),
            int(box["height"] * pixmap.height()),
        )

    # ---- phase 1 confirm -> analyze ---------------------------------------------

    def _confirm_crop(self) -> None:
        if self._current_index < 0 or self._analyze_worker is not None or self._finalize_worker is not None:
            return
        if not self._selected_table:
            self._status_label.setText("Select the table crop before continuing.")
            return

        case = self._cases[self._current_index]
        case["selected_table"] = self._selected_table
        case["selected_fvl"] = self._selected_fvl
        case["save_template"] = self._save_template_check.isChecked()
        case["template_name"] = self._template_name_input.text().strip() or case.get("case_id")

        self._confirm_button.setEnabled(False)
        self._status_label.setText("Reading values (OCR)...")
        job = {"case": case, "selected_table": self._selected_table, "selected_fvl": self._selected_fvl}
        worker = AnalyzeWorker([job])
        worker.analyzed.connect(self._on_analyzed)
        worker.analyze_failed.connect(self._on_finalize_failed)
        worker.finished.connect(self._release_analyze_worker)
        self._analyze_worker = worker
        worker.start()

    def _on_analyzed(self, analysis: dict) -> None:
        index = self._current_index
        if not (0 <= index < len(self._cases)):
            return
        case = self._cases[index]
        case.update(analysis)  # important_values, low_value_keys, low_confidence, ...
        if analysis.get("low_confidence"):
            case["review_phase"] = "values"
            self._queue_list.item(index).setText(self._queue_label(case))
            self._show_value_correction(case)
        else:
            self._finalize(case, value_overrides=None)

    # ---- phase 2 display + confirm ----------------------------------------------

    def _show_value_correction(self, case: dict) -> None:
        self._stack.setCurrentIndex(1)
        self._values_status_label.setText("")
        self._render_value_crop(case)
        self._build_value_rows(case)

    def _render_value_crop(self, case: dict) -> None:
        image = (case.get("selected_table") or {}).get("image")
        if image and Path(image).exists():
            pixmap = QPixmap(image)
            if not pixmap.isNull():
                self._values_crop_view.setPixmap(
                    pixmap.scaledToWidth(440, Qt.TransformationMode.SmoothTransformation)
                )
                return
        self._values_crop_view.setText("Table crop unavailable")

    def _build_value_rows(self, case: dict) -> None:
        while self._values_grid.count():
            item = self._values_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._value_inputs = {}

        important_values = case.get("important_values") or {}
        low_keys = set(case.get("low_value_keys") or [])
        for row_index, (key, label_text) in enumerate(VALUE_LABELS):
            info = important_values.get(key) or {}
            value = info.get("value")
            confidence = info.get("confidence")
            is_low = key in low_keys

            label = QLabel(label_text)
            if is_low:
                label.setStyleSheet("color: #9a6a12; font-weight: 600;")
            conf_label = QLabel(_pct(confidence) if value is not None else "—")
            if is_low:
                conf_label.setStyleSheet("color: #9a6a12; font-weight: 600;")
            field = QLineEdit("" if value is None else str(value))
            field.setFixedWidth(110)
            if is_low:
                field.setStyleSheet("background: #fff4e0; border: 1px solid #e2a14b;")

            self._values_grid.addWidget(label, row_index, 0)
            self._values_grid.addWidget(conf_label, row_index, 1)
            self._values_grid.addWidget(field, row_index, 2)
            self._value_inputs[key] = field

        low_count = len(low_keys)
        self._values_status_label.setText(
            f"{low_count} value(s) below the confidence threshold are highlighted."
            if low_count
            else "Review the values, then generate the report."
        )

    def _confirm_values(self, apply_overrides: bool) -> None:
        if self._current_index < 0 or self._finalize_worker is not None:
            return
        case = self._cases[self._current_index]
        overrides = None
        if apply_overrides:
            overrides = {}
            important_values = case.get("important_values") or {}
            for key, field in self._value_inputs.items():
                text = field.text().strip()
                original = (important_values.get(key) or {}).get("value")
                original_text = "" if original is None else str(original)
                if text != original_text:
                    overrides[key] = text
        self._finalize(case, value_overrides=overrides)

    # ---- finalize (shared) ------------------------------------------------------

    def _finalize(self, case: dict, value_overrides: dict | None) -> None:
        self._confirm_button.setEnabled(False)
        self._status_label.setText("Generating report...")
        self._values_status_label.setText("Generating report...")
        job = {
            "case": case,
            "selected_table": case.get("selected_table"),
            "selected_fvl": case.get("selected_fvl"),
            "important_values": case.get("important_values"),
            "value_overrides": value_overrides,
            "save_template": case.get("save_template", False),
            "template_name": case.get("template_name"),
        }
        worker = FinalizeWorker([job])
        worker.case_done.connect(self._on_case_finalized)
        worker.finalize_failed.connect(self._on_finalize_failed)
        worker.finished.connect(self._release_finalize_worker)
        self._finalize_worker = worker
        worker.start()

    def _on_case_finalized(self, result: dict) -> None:
        self.case_finalized.emit(result)
        index = self._current_index
        if 0 <= index < self._queue_list.count():
            item = self._queue_list.item(index)
            status = result.get("status", "completed")
            item.setText(f"{result.get('case_id', '?')}  done ({status})")
            item.setForeground(QColor("#1f7a3d") if status != "failed" else QColor("#b4232c"))
            self._cases[index]["review_phase"] = "done"

        report = (result.get("outputs") or {}).get("report_pdf")
        message = f"Done: {result.get('status')}."
        if result.get("template_saved"):
            message += " Template saved."
        if report:
            message += " Report generated."
        self._status_label.setText(message)
        self._values_status_label.setText(message)
        if report and Path(report).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(report))
        self._advance_to_next_pending()

    def _advance_to_next_pending(self) -> None:
        for row, case in enumerate(self._cases):
            if case.get("review_phase") != "done":
                self._queue_list.setCurrentRow(row)
                return
        self._status_label.setText("All cases reviewed. Reports are in Generated Reports.")
        self._values_status_label.setText("All cases reviewed.")

    def _on_finalize_failed(self, message: str) -> None:
        self._status_label.setText(f"Failed: {message}")
        self._values_status_label.setText(f"Failed: {message}")
        self._confirm_button.setEnabled(True)

    def _release_analyze_worker(self) -> None:
        if self._analyze_worker is not None:
            self._analyze_worker.deleteLater()
            self._analyze_worker = None

    def _release_finalize_worker(self) -> None:
        if self._finalize_worker is not None:
            self._finalize_worker.deleteLater()
            self._finalize_worker = None

    def _update_empty_state(self) -> None:
        has_cases = bool(self._cases)
        self._confirm_button.setEnabled(has_cases)
        if not has_cases:
            self._page_view.setText("No cases need review.")
            self._status_label.setText("")
