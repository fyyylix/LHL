"""Upload page UI with batch upload and pipeline progress display."""

import shutil
from datetime import date, datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QBrush, QDesktopServices, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QProgressBar,
    QPushButton,
    QStyledItemDelegate,
    QStyle,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from services import layout_templates
from ui.workers import AnalyzeWorker, ExtractionWorker, FinalizeWorker


class SelectionOutlineDelegate(QStyledItemDelegate):
    """Draw selected table rows with a dark blue outline only."""

    def paint(self, painter, option, index) -> None:
        """Paint the item without fill selection and add an outline."""
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        option.state &= ~QStyle.StateFlag.State_HasFocus
        option.state &= ~QStyle.StateFlag.State_Selected

        super().paint(painter, option, index)

        if not is_selected:
            return

        painter.save()
        painter.setPen(QPen(QColor("#1559b7"), 2))

        rect = option.rect.adjusted(1, 1, -1, -1)
        column = index.column()
        last_column = index.model().columnCount() - 1

        painter.drawLine(rect.topLeft(), rect.topRight())
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())

        if column == 0:
            painter.drawLine(rect.topLeft(), rect.bottomLeft())
        if column == last_column:
            painter.drawLine(rect.topRight(), rect.bottomRight())

        painter.restore()


class UploadPage(QWidget):
    """UI for managing PDF batches and extraction pipeline runs."""

    # Emitted with the list of cases that need human crop review (Stage B).
    review_requested = Signal(list)

    def __init__(self) -> None:
        """Initialize the upload page widgets."""
        super().__init__()
        self._progress_animation = QPropertyAnimation(self)
        self._batches = self._create_mock_batches()
        self._pipeline_worker: ExtractionWorker | None = None
        self._finalize_worker: FinalizeWorker | None = None
        self._analyze_worker: AnalyzeWorker | None = None
        self._running_batch_index: int | None = None
        self._analyze_batch_index: int | None = None
        self._analyze_results: list[dict] = []
        self._review_cases: list[dict] = []
        self._is_file_view = False
        self._select_mode = False
        self._current_batch_index = 0
        self._next_file_number = 10
        self._visible_batch_indexes: list[int] = []
        self._pending_remove_rows: list[int] = []
        self._pending_confirm_action = None
        self._is_rebuilding_table = False
        self._view_transition_animations: list[QPropertyAnimation] = []
        self._view_transition_overlay: QLabel | None = None

        self._page_frame: QFrame
        self._title_label: QLabel
        self._panel_title_label: QLabel
        self._progress_title_label: QLabel
        self._selected_title_label: QLabel
        self._selected_item_label: QLabel
        self._status_label: QLabel
        self._table: QTableWidget
        self._progress_bar: QProgressBar
        self._search_input: QLineEdit
        self._filter_combo: QComboBox
        self._add_file_button: QPushButton
        self._multi_select_button: QPushButton
        self._back_button: QPushButton
        self._push_up_button: QPushButton
        self._pause_button: QPushButton
        self._stop_button: QPushButton
        self._run_pipeline_button: QPushButton
        self._open_report_button: QPushButton
        self._download_report_button: QPushButton
        self._view_files_button: QPushButton
        self._remove_button: QPushButton
        self._confirm_overlay: QFrame
        self._confirm_message_label: QLabel

        self._build_ui()
        self._show_batch_view()

    def _build_ui(self) -> None:
        """Construct the upload page layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._page_frame = QFrame()
        self._page_frame.setObjectName("pageSurface")
        page_layout = QVBoxLayout(self._page_frame)
        page_layout.setContentsMargins(24, 24, 24, 24)
        page_layout.setSpacing(18)

        self._title_label = QLabel("Upload PDFs")
        self._title_label.setObjectName("pageTitle")

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        content_row.addWidget(self._build_queue_panel(), 1)
        content_row.addWidget(self._build_progress_panel())

        page_layout.addWidget(self._title_label)
        page_layout.addWidget(self._build_action_panel())
        page_layout.addLayout(content_row, 1)

        layout.addWidget(self._page_frame)
        self._build_center_confirm_overlay()

    def _build_action_panel(self) -> QFrame:
        """Create the upload action row."""
        panel = QFrame()
        panel.setObjectName("panelFrame")

        layout = QHBoxLayout(panel)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        self._back_button = QPushButton("←  Back to Batches")
        self._back_button.setProperty("buttonRole", "secondary")
        self._back_button.clicked.connect(self._show_batch_view_with_transition)

        self._add_file_button = QPushButton("Add File/Folder")
        upload_menu = QMenu(self._add_file_button)
        add_files_action = upload_menu.addAction("Add PDF Files")
        add_files_action.triggered.connect(self._add_pdf_files_from_dialog)
        add_folder_action = upload_menu.addAction("Add Folder")
        add_folder_action.triggered.connect(self._add_folder_from_dialog)
        self._add_file_button.setMenu(upload_menu)

        self._multi_select_button = QPushButton("Select")
        self._multi_select_button.setProperty("buttonRole", "secondary")
        self._multi_select_button.setCheckable(True)
        self._multi_select_button.clicked.connect(self._toggle_select_mode)

        self._filter_combo = QComboBox()
        self._filter_combo.setObjectName("queueFilterCombo")
        self._filter_combo.addItems(["All", "In Queue", "Completed"])
        self._filter_combo.setFixedWidth(168)
        self._filter_combo.setView(self._create_filter_popup_view())
        self._filter_combo.currentTextChanged.connect(self._change_batch_filter)

        self._search_input = QLineEdit()
        self._search_input.setPlaceholderText("Search file name")
        self._search_input.setMinimumWidth(260)
        self._search_input.textChanged.connect(self._search_rows)
        self._search_input.returnPressed.connect(self._search_rows)

        search_button = QPushButton("Search")
        search_button.setProperty("buttonRole", "secondary")
        search_button.clicked.connect(self._search_rows)

        layout.addWidget(self._back_button)
        layout.addWidget(self._add_file_button)
        layout.addWidget(self._multi_select_button)
        layout.addWidget(self._filter_combo)
        layout.addStretch(1)
        layout.addWidget(self._search_input)
        layout.addWidget(search_button)

        return panel

    def _create_filter_popup_view(self) -> QListView:
        """Create a clean popup view for the queue filter combo box."""
        popup_view = QListView()
        popup_view.setObjectName("queueFilterComboPopup")
        popup_view.setSpacing(3)
        popup_view.setUniformItemSizes(True)
        popup_view.setMinimumWidth(168)
        popup_view.setFrameShape(QFrame.Shape.NoFrame)
        return popup_view

    def _build_queue_panel(self) -> QFrame:
        """Create the queue table panel."""
        panel = QFrame()
        panel.setObjectName("panelFrame")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        self._panel_title_label = QLabel("Batch Queue")
        self._panel_title_label.setObjectName("sectionTitle")

        header_row = QHBoxLayout()
        header_row.setSpacing(8)

        self._table = QTableWidget(0, 3)
        self._table.setAlternatingRowColors(False)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.setItemDelegate(SelectionOutlineDelegate(self._table))
        self._table.horizontalHeader().setSectionsMovable(False)
        self._table.verticalHeader().setVisible(False)
        self._table.itemSelectionChanged.connect(self._update_progress_for_selection)
        self._table.cellClicked.connect(self._handle_table_click)
        self._table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        header_row.addWidget(self._panel_title_label)
        header_row.addStretch(1)

        self._empty_state_label = QLabel(
            'No batches yet.\n\nClick "New Batch" to upload PDFs and start.'
        )
        self._empty_state_label.setObjectName("emptyStateTitle")
        self._empty_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_state_label.setWordWrap(True)
        self._empty_state_label.setVisible(False)

        layout.addLayout(header_row)
        layout.addWidget(self._table, 1)
        layout.addWidget(self._empty_state_label, 1)

        return panel

    def _build_progress_panel(self) -> QFrame:
        """Create the selected item progress panel."""
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(300)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        self._progress_title_label = QLabel("Batch Progress")
        self._progress_title_label.setObjectName("sectionTitle")

        self._selected_title_label = QLabel("Selected Batch")
        self._selected_title_label.setObjectName("fieldLabel")

        self._selected_item_label = QLabel("No batch selected")
        self._selected_item_label.setObjectName("detailText")
        self._selected_item_label.setWordWrap(True)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(True)

        status_title_label = QLabel("Current Status")
        status_title_label.setObjectName("fieldLabel")

        self._status_label = QLabel("Idle")
        self._status_label.setObjectName("statusPill")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._run_pipeline_button = QPushButton("Run Pipeline")
        self._run_pipeline_button.clicked.connect(self._run_selected_batch_pipeline)

        self._template_button = QPushButton("Apply Template  ▾")
        self._template_button.setProperty("buttonRole", "secondary")
        self._template_menu = QMenu(self._template_button)
        self._template_menu.aboutToShow.connect(self._populate_template_menu)
        self._template_button.setMenu(self._template_menu)

        self._template_label = QLabel("Template: Auto")
        self._template_label.setObjectName("detailText")
        self._template_label.setWordWrap(True)

        self._open_report_button = QPushButton("Open Report PDF")
        self._open_report_button.setProperty("buttonRole", "secondary")
        self._open_report_button.clicked.connect(self._open_selected_report_pdf)

        self._download_report_button = QPushButton("Download Report PDF")
        self._download_report_button.setProperty("buttonRole", "secondary")
        self._download_report_button.clicked.connect(self._download_selected_report_pdf)

        self._view_files_button = QPushButton("View Files")
        self._view_files_button.setProperty("buttonRole", "secondary")
        self._view_files_button.clicked.connect(self._view_selected_batch_files)

        priority_row = QHBoxLayout()
        priority_row.setSpacing(8)

        self._push_up_button = QPushButton("Push Up")
        self._push_up_button.setProperty("buttonRole", "secondary")
        self._push_up_button.clicked.connect(self._push_selected_item_up)

        self._pause_button = QPushButton("Pause Batch")
        self._pause_button.setProperty("buttonRole", "secondary")
        self._pause_button.clicked.connect(self._show_pause_confirmation)

        self._stop_button = QPushButton("Stop Batch")
        self._stop_button.setProperty("buttonRole", "danger")
        self._stop_button.clicked.connect(self._show_stop_confirmation)

        priority_row.addWidget(self._push_up_button)
        priority_row.addWidget(self._pause_button)

        self._remove_button = QPushButton("Remove Selected Batch")
        self._remove_button.setProperty("buttonRole", "danger")
        self._remove_button.clicked.connect(self._show_remove_confirmation)

        layout.addWidget(self._progress_title_label)
        layout.addSpacing(4)
        layout.addWidget(self._selected_title_label)
        layout.addWidget(self._selected_item_label)
        layout.addWidget(self._progress_bar)
        layout.addSpacing(8)
        layout.addWidget(status_title_label)
        layout.addWidget(self._status_label)
        layout.addWidget(self._run_pipeline_button)
        layout.addWidget(self._template_button)
        layout.addWidget(self._template_label)
        layout.addWidget(self._view_files_button)
        layout.addWidget(self._open_report_button)
        layout.addWidget(self._download_report_button)
        layout.addStretch(1)
        layout.addWidget(self._remove_button)

        # Mock priority/pause/stop controls are intentionally not shown (kept as inert
        # widgets so existing enable/visibility logic has valid references).
        self._push_up_button.setVisible(False)
        self._pause_button.setVisible(False)
        self._stop_button.setVisible(False)

        return panel

    def _create_mock_batches(self) -> list[dict[str, object]]:
        """Return an empty real queue; uploads create batches."""
        return []

    def _show_batch_view(self) -> None:
        """Show the batch queue table."""
        previous_signal_state = self._table.blockSignals(True)
        self._is_rebuilding_table = True
        try:
            self._is_file_view = False
            self._table.clearSelection()
            self._title_label.setText("Upload PDFs")
            self._add_file_button.setText("New Batch")
            self._panel_title_label.setText("Batch Queue")
            self._progress_title_label.setText("Batch Progress")
            self._selected_title_label.setText("Selected Batch")
            self._remove_button.setText("Remove Selected Batch")
            self._view_files_button.setVisible(True)
            self._back_button.setVisible(False)
            self._filter_combo.setVisible(True)
            self._filter_combo.setEnabled(True)
            self._search_input.setEnabled(True)
            self._hide_remove_confirmation()
            self._search_input.clear()
            self._search_input.setPlaceholderText("Search batch or file name")
            self._apply_selection_mode_to_table()

            self._table.clear()
            headers = ["Batch Name", "Number of Files", "Status"]
            if self._select_mode:
                headers.insert(0, "")
            self._table.setColumnCount(len(headers))
            self._table.setHorizontalHeaderLabels(headers)
            self._configure_table_header()
            self._table.setRowCount(0)

            self._visible_batch_indexes = self._batch_indexes_for_filter(
                self._filter_combo.currentText()
            )

            for batch_index in self._visible_batch_indexes:
                batch = self._batches[batch_index]
                files = batch["files"]
                values = [
                    self._batch_display_name(batch),
                    str(len(files)),
                    str(batch["status"]),
                ]
                self._add_table_row(values, str(batch["status"]), batch_index)
        finally:
            self._is_rebuilding_table = False
            self._table.blockSignals(previous_signal_state)

        has_batches = bool(self._batches)
        self._empty_state_label.setVisible(not has_batches)
        self._table.setVisible(has_batches)

        if self._visible_batch_indexes:
            row_to_select = 0
            if self._current_batch_index in self._visible_batch_indexes:
                row_to_select = self._visible_batch_indexes.index(
                    self._current_batch_index
                )
            self._table.selectRow(row_to_select)
        else:
            self._clear_progress(
                "No batch selected" if has_batches else "No batches yet"
            )
        self._update_batch_action_buttons()

    def _show_batch_view_with_transition(self) -> None:
        """Animate back from the file list to the batch queue."""
        if not self._is_file_view:
            self._show_batch_view()
            return

        self._animate_view_transition(self._show_batch_view)

    def _show_file_view(self, batch_index: int) -> None:
        """Show all files in the selected batch."""
        if not self._is_valid_batch_index(batch_index):
            self._show_batch_view()
            return

        previous_signal_state = self._table.blockSignals(True)
        self._is_rebuilding_table = True
        try:
            self._is_file_view = True
            self._table.clearSelection()
            self._current_batch_index = batch_index
            batch = self._batches[batch_index]

            self._empty_state_label.setVisible(False)
            self._table.setVisible(True)
            self._title_label.setText(f"Batches  ›  {self._batch_display_name(batch)}")
            self._add_file_button.setText("Add to This Batch")
            self._panel_title_label.setText("Files in Batch")
            self._progress_title_label.setText("File Progress")
            self._selected_title_label.setText("Selected File")
            self._remove_button.setText("Remove Selected File")
            self._view_files_button.setVisible(False)
            self._back_button.setVisible(True)
            self._filter_combo.setVisible(False)
            self._filter_combo.setEnabled(True)
            self._search_input.setEnabled(True)
            self._hide_remove_confirmation()
            self._search_input.clear()
            self._search_input.setPlaceholderText("Search file name")
            self._apply_selection_mode_to_table()

            self._table.clear()
            headers = ["File Name", "Status"]
            if self._select_mode:
                headers.insert(0, "")
            self._table.setColumnCount(len(headers))
            self._table.setHorizontalHeaderLabels(headers)
            self._configure_table_header()
            self._table.setRowCount(0)

            files = batch["files"]
            for file_info in files:
                values = [str(file_info["name"]), str(file_info["status"])]
                self._add_table_row(values, str(file_info["status"]))
        finally:
            self._is_rebuilding_table = False
            self._table.blockSignals(previous_signal_state)

        if files:
            self._table.selectRow(0)
        else:
            self._clear_progress("No file selected")

    def _show_file_view_with_transition(self, batch_index: int) -> None:
        """Animate from the batch queue to a batch's file list."""
        self._animate_view_transition(lambda: self._show_file_view(batch_index))

    def _animate_view_transition(self, update_action: Callable[[], None]) -> None:
        """Crossfade a snapshot while switching the upload sub-view."""
        self._stop_view_transition()
        if not self.isVisible():
            update_action()
            return

        overlay = QLabel(self._page_frame)
        overlay.setPixmap(self._page_frame.grab())
        overlay.setGeometry(self._page_frame.rect())
        overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        overlay.show()
        overlay.raise_()
        self._view_transition_overlay = overlay

        update_action()

        overlay_effect = QGraphicsOpacityEffect(overlay)
        overlay_effect.setOpacity(1.0)
        overlay.setGraphicsEffect(overlay_effect)

        direction = 1 if self._is_file_view else -1
        fade = QPropertyAnimation(overlay_effect, b"opacity", self)
        fade.setDuration(220)
        fade.setStartValue(1.0)
        fade.setEndValue(0.0)
        fade.setEasingCurve(QEasingCurve.Type.OutCubic)

        slide = QPropertyAnimation(overlay, b"pos", self)
        slide.setDuration(220)
        slide.setStartValue(QPoint(0, 0))
        slide.setEndValue(QPoint(0, direction * 8))
        slide.setEasingCurve(QEasingCurve.Type.OutCubic)

        fade.finished.connect(self._finish_view_transition)

        self._view_transition_animations = [fade, slide]
        fade.start()
        slide.start()

    def _finish_view_transition(self) -> None:
        """Clean up after an upload sub-view transition."""
        if self._view_transition_overlay is not None:
            self._view_transition_overlay.deleteLater()
            self._view_transition_overlay = None
        self._view_transition_animations = []

    def _stop_view_transition(self) -> None:
        """Stop any running upload sub-view transition."""
        for animation in self._view_transition_animations:
            animation.stop()
        self._view_transition_animations = []
        if self._view_transition_overlay is not None:
            self._view_transition_overlay.deleteLater()
            self._view_transition_overlay = None
        if hasattr(self, "_page_frame"):
            self._page_frame.setGraphicsEffect(None)

    def _configure_table_header(self) -> None:
        """Apply table header sizing for the current view."""
        table_header = self._table.horizontalHeader()
        has_select_column = self._select_mode
        start_column = 1 if has_select_column else 0

        if has_select_column:
            table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
            self._table.setColumnWidth(0, 44)

        table_header.setSectionResizeMode(start_column, QHeaderView.ResizeMode.Stretch)

        for column_index in range(start_column + 1, self._table.columnCount()):
            table_header.setSectionResizeMode(
                column_index,
                QHeaderView.ResizeMode.ResizeToContents,
            )

    def _add_table_row(
        self,
        values: list[str],
        status: str,
        batch_index: int | None = None,
    ) -> None:
        """Add one color-coded row to the queue table."""
        row_index = self._table.rowCount()
        self._table.insertRow(row_index)

        if self._select_mode:
            values = ["\u2610"] + values

        for column_index, value in enumerate(values):
            item = QTableWidgetItem(value)
            alignment = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
            if self._select_mode and column_index == 0:
                alignment = Qt.AlignmentFlag.AlignCenter
                item.setForeground(QBrush(QColor("#1f65b7")))

            item.setTextAlignment(alignment)
            item.setBackground(self._brush_for_status(status))
            item_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            item.setFlags(item_flags)
            if batch_index is not None:
                item.setData(Qt.ItemDataRole.UserRole, batch_index)
            self._table.setItem(row_index, column_index, item)

        self._table.setRowHeight(row_index, 42)

    def _brush_for_status(self, status: str) -> QBrush:
        """Return a row background color for a mock status."""
        if status == "Completed":
            return QBrush(QColor("#e7f7ec"))
        if status == "Processing":
            return QBrush(QColor("#fff5cf"))
        if status in {"Preparing", "Extracting", "Classifying"}:
            return QBrush(QColor("#fff5cf"))
        if status == "Awaiting Review":
            return QBrush(QColor("#efe7ff"))
        if status == "Paused":
            return QBrush(QColor("#eef1ff"))
        if status in {"Stopped", "Failed"}:
            return QBrush(QColor("#ffecec"))
        return QBrush(QColor("#eaf4ff"))

    def _batch_display_name(self, batch: dict[str, object]) -> str:
        """Return the dated display name for a batch."""
        return f"{batch['date']} - {batch['name']}"

    def _batch_indexes_for_filter(self, filter_name: str) -> list[int]:
        """Return batch indexes that match the selected queue filter."""
        if filter_name == "Completed":
            return [
                index
                for index, batch in enumerate(self._batches)
                if str(batch["status"]) == "Completed"
            ]

        if filter_name == "In Queue":
            return [
                index
                for index, batch in enumerate(self._batches)
                if str(batch["status"]) in {
                    "Preparing",
                    "Processing",
                    "Extracting",
                    "Classifying",
                    "Waiting",
                    "Paused",
                }
            ]

        return list(range(len(self._batches)))

    def _batch_index_for_table_row(self, row_index: int) -> int | None:
        """Return the source batch index for a visible table row."""
        if self._is_file_view or row_index < 0 or row_index >= self._table.rowCount():
            return None

        name_item = self._table.item(row_index, self._name_column())
        if name_item is not None:
            batch_index = name_item.data(Qt.ItemDataRole.UserRole)
            if isinstance(batch_index, int) and self._is_valid_batch_index(batch_index):
                return batch_index

        if row_index < len(self._visible_batch_indexes):
            batch_index = self._visible_batch_indexes[row_index]
            if self._is_valid_batch_index(batch_index):
                return batch_index

        return None

    def _is_valid_batch_index(self, batch_index: int | None) -> bool:
        """Return True when a batch index points to an existing batch."""
        return (
            batch_index is not None
            and 0 <= batch_index < len(self._batches)
        )

    def _select_visible_batch(self, batch_index: int) -> None:
        """Select a visible batch row by its source batch index."""
        for row_index in range(self._table.rowCount()):
            if self._batch_index_for_table_row(row_index) == batch_index:
                self._table.selectRow(row_index)
                return

    def _handle_table_click(self, row_index: int, column_index: int) -> None:
        """Handle selecting a row."""
        if self._is_rebuilding_table:
            return

        if self._select_mode:
            self._sync_selection_indicators()
            self._update_progress_for_selection()
            return

        if not self._is_file_view:
            batch_index = self._batch_index_for_table_row(row_index)
            if batch_index is not None:
                self._current_batch_index = batch_index

        self._update_progress_for_selection()

    def _update_progress_for_selection(self) -> None:
        """Update the right progress panel for the selected row."""
        if self._is_rebuilding_table:
            return

        selected_rows = self._table.selectionModel().selectedRows()
        if not selected_rows:
            self._update_batch_action_buttons()
            return

        row_index = selected_rows[0].row()
        name_column = self._name_column()
        status_column = self._status_column()

        if self._is_file_view:
            file_name = self._table.item(row_index, name_column).text()
            status = self._table.item(row_index, status_column).text()
            self._selected_item_label.setText(file_name)
            target_progress = self._progress_for_status(status)
        else:
            batch_name = self._table.item(row_index, name_column).text()
            status = self._table.item(row_index, status_column).text()
            self._selected_item_label.setText(batch_name)
            batch_index = self._batch_index_for_table_row(row_index)
            if self._is_valid_batch_index(batch_index):
                self._current_batch_index = batch_index
                batch = self._batches[batch_index]
                status = str(batch.get("message", status))
                target_progress = int(batch.get("progress", self._progress_for_status(status)))
            else:
                self._clear_progress("No batch selected")
                self._update_batch_action_buttons()
                return

        self._sync_selection_indicators()
        self._status_label.setText(status)
        self._animate_progress(target_progress)
        self._update_batch_action_buttons()

    def _view_selected_batch_files(self) -> None:
        """Open the selected batch file list."""
        if self._is_file_view or self._select_mode:
            return

        selected_rows = self._table.selectionModel().selectedRows()
        if len(selected_rows) != 1:
            print("Select a batch before viewing files.")
            return

        batch_index = self._batch_index_for_table_row(selected_rows[0].row())
        if batch_index is None:
            return

        self._show_file_view_with_transition(batch_index)

    def _push_selected_item_up(self) -> None:
        """Move the selected batch or file one position earlier."""
        if self._select_mode:
            return

        if self._is_file_view:
            self._push_selected_file_up()
            return

        batch_index = self._selected_batch_index()
        if batch_index is None or batch_index == 0:
            return

        self._batches[batch_index - 1], self._batches[batch_index] = (
            self._batches[batch_index],
            self._batches[batch_index - 1],
        )
        self._current_batch_index = batch_index - 1
        self._show_batch_view()
        self._select_visible_batch(self._current_batch_index)
        print("Pushed selected batch up")

    def _push_selected_file_up(self) -> None:
        """Move the selected file one position earlier in its batch."""
        if not self._is_valid_batch_index(self._current_batch_index):
            self._show_batch_view()
            return

        selected_rows = self._table.selectionModel().selectedRows()
        if len(selected_rows) != 1:
            return

        file_row = selected_rows[0].row()
        if file_row <= 0:
            return

        batch = self._batches[self._current_batch_index]
        files = batch["files"]
        files[file_row - 1], files[file_row] = files[file_row], files[file_row - 1]
        self._show_file_view(self._current_batch_index)
        self._table.selectRow(file_row - 1)
        print("Pushed selected file up")

    def _selected_batch_row(self) -> int | None:
        """Return the selected batch row if exactly one batch is selected."""
        if self._is_file_view or self._select_mode:
            return None

        selected_rows = self._table.selectionModel().selectedRows()
        if len(selected_rows) != 1:
            return None

        return selected_rows[0].row()

    def _selected_batch_index(self) -> int | None:
        """Return the source batch index for one selected batch."""
        selected_row = self._selected_batch_row()
        if selected_row is None:
            return None

        batch_index = self._batch_index_for_table_row(selected_row)
        return batch_index if self._is_valid_batch_index(batch_index) else None

    def _update_batch_action_buttons(self) -> None:
        """Update batch-only action button visibility and enabled state."""
        show_batch_actions = not self._is_file_view and not self._select_mode
        selected_index = self._selected_batch_index()
        selected_file_row = self._selected_file_row()

        self._view_files_button.setVisible(show_batch_actions)
        self._run_pipeline_button.setVisible(show_batch_actions)
        self._template_button.setVisible(show_batch_actions)
        self._template_label.setVisible(show_batch_actions)
        self._open_report_button.setVisible(show_batch_actions)
        self._download_report_button.setVisible(show_batch_actions)
        self._remove_button.setVisible(True)
        is_running = self._pipeline_worker is not None
        self._add_file_button.setEnabled(not is_running)
        self._multi_select_button.setEnabled(not is_running)

        has_single_batch = selected_index is not None
        has_report_pdf = self._report_pdf_for_batch(selected_index) is not None
        self._view_files_button.setEnabled(has_single_batch)
        self._run_pipeline_button.setEnabled(
            has_single_batch
            and not is_running
            and self._batch_has_runnable_files(selected_index)
        )
        self._open_report_button.setEnabled(
            has_single_batch and has_report_pdf and not is_running
        )
        self._download_report_button.setEnabled(
            has_single_batch and has_report_pdf and not is_running
        )
        self._template_button.setEnabled(has_single_batch and not is_running)
        self._update_template_label()

        if self._is_file_view:
            self._push_up_button.setEnabled(
                not is_running
                and selected_file_row is not None
                and selected_file_row > 0
            )
        else:
            self._push_up_button.setEnabled(
                not is_running
                and has_single_batch
                and selected_index is not None
                and selected_index > 0
            )

        self._remove_button.setEnabled(not is_running)
        # Mock priority/pause/stop controls stay hidden (see _build_progress_panel).
        self._push_up_button.setVisible(False)
        self._pause_button.setVisible(False)
        self._stop_button.setVisible(False)

    def _selected_file_row(self) -> int | None:
        """Return the selected file row if exactly one file is selected."""
        if not self._is_file_view or self._select_mode:
            return None

        selected_rows = self._table.selectionModel().selectedRows()
        if len(selected_rows) != 1:
            return None

        return selected_rows[0].row()

    def _selected_batch_status(self) -> str | None:
        """Return the selected batch status for batch-only actions."""
        batch_index = self._selected_batch_index()
        if not self._is_valid_batch_index(batch_index):
            return None

        return str(self._batches[batch_index]["status"])

    def _batch_has_runnable_files(self, batch_index: int | None) -> bool:
        """Return True when a batch has PDF paths the pipeline can process."""
        if batch_index is None or batch_index < 0 or batch_index >= len(self._batches):
            return False

        files = self._batches[batch_index].get("files", [])
        return any(bool(file_info.get("path")) for file_info in files)

    def _report_pdf_for_batch(self, batch_index: int | None) -> Path | None:
        """Return the generated report PDF for a batch if it exists."""
        if not self._is_valid_batch_index(batch_index):
            return None

        batch = self._batches[batch_index]
        result = batch.get("result")
        report_path = batch.get("report_pdf")
        if isinstance(result, dict):
            report_path = report_path or result.get("report_pdf")

        if not report_path:
            return None

        path = Path(str(report_path))
        return path if path.exists() else None

    def _open_selected_report_pdf(self) -> None:
        """Open the selected batch report PDF in the default PDF viewer."""
        batch_index = self._selected_batch_index()
        report_pdf = self._report_pdf_for_batch(batch_index)
        if report_pdf is None:
            print("No generated report PDF is available for this batch.")
            return

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(report_pdf)))

    def _download_selected_report_pdf(self) -> None:
        """Copy the selected batch report PDF to a user-selected location."""
        batch_index = self._selected_batch_index()
        report_pdf = self._report_pdf_for_batch(batch_index)
        if report_pdf is None:
            print("No generated report PDF is available for this batch.")
            return

        default_path = str(Path.home() / "Downloads" / report_pdf.name)
        target_path_text, _ = QFileDialog.getSaveFileName(
            self,
            "Download Report PDF",
            default_path,
            "PDF Files (*.pdf)",
        )
        if not target_path_text:
            return

        target_path = Path(target_path_text)
        if target_path.suffix.lower() != ".pdf":
            target_path = target_path.with_suffix(".pdf")

        shutil.copy2(report_pdf, target_path)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target_path)))

    def _name_column(self) -> int:
        """Return the current name column index."""
        return 1 if self._select_mode else 0

    def _status_column(self) -> int:
        """Return the current status column index."""
        if self._is_file_view:
            return 2 if self._select_mode else 1
        return 3 if self._select_mode else 2

    def _sync_selection_indicators(self) -> None:
        """Update tick indicators in select mode."""
        if not self._select_mode:
            return

        selected_rows = {
            selection.row()
            for selection in self._table.selectionModel().selectedRows()
        }

        for row_index in range(self._table.rowCount()):
            item = self._table.item(row_index, 0)
            if item is None:
                continue
            item.setText("\u2611" if row_index in selected_rows else "\u2610")

    def _progress_for_status(self, status: str) -> int:
        """Return a mock progress value for a status."""
        if status == "Completed":
            return 100
        if status == "Preparing":
            return 12
        if status == "Extracting":
            return 45
        if status == "Classifying":
            return 82
        if status == "Processing":
            return 68
        if status == "Paused":
            return 68
        if status in {"Stopped", "Failed"}:
            return 0
        return 18

    def _animate_progress(self, target_value: int) -> None:
        """Run a simple progress bar animation."""
        self._progress_animation.stop()
        self._progress_animation = QPropertyAnimation(self._progress_bar, b"value")
        self._progress_animation.setDuration(650)
        self._progress_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._progress_animation.setStartValue(self._progress_bar.value())
        self._progress_animation.setEndValue(target_value)
        self._progress_animation.start()

    def _toggle_select_mode(self) -> None:
        """Toggle modern selection mode for rows."""
        if self._multi_select_button.isChecked():
            self._select_mode = True
            self._multi_select_button.setText("Done")
            self._refresh_current_view()
            return

        self._select_mode = False
        self._multi_select_button.setText("Select")
        self._refresh_current_view()

    def _apply_selection_mode_to_table(self) -> None:
        """Apply the current row selection mode to the table."""
        selection_mode = (
            QTableWidget.SelectionMode.MultiSelection
            if self._select_mode
            else QTableWidget.SelectionMode.SingleSelection
        )
        self._table.setSelectionMode(selection_mode)
        self._multi_select_button.setChecked(self._select_mode)
        self._multi_select_button.setText("Done" if self._select_mode else "Select")
        if not self._is_rebuilding_table:
            self._update_batch_action_buttons()

    def _refresh_current_view(self) -> None:
        """Rebuild the visible table after changing selection mode."""
        if self._is_file_view:
            self._show_file_view(self._current_batch_index)
            return

        self._show_batch_view()

    def _change_batch_filter(self) -> None:
        """Refresh batch rows when the queue filter changes."""
        if self._is_file_view:
            return

        self._show_batch_view()

    def _show_pause_confirmation(self) -> None:
        """Show confirmation before pausing a processing batch."""
        batch_index = self._selected_batch_index()
        if batch_index is None or self._batches[batch_index]["status"] != "Processing":
            return

        self._show_center_confirm(
            "Pause the selected processing batch?",
            lambda batch_index=batch_index: self._set_batch_status(
                batch_index,
                "Paused",
            ),
        )

    def _show_stop_confirmation(self) -> None:
        """Show confirmation before stopping a processing batch."""
        batch_index = self._selected_batch_index()
        if batch_index is None or self._batches[batch_index]["status"] != "Processing":
            return

        self._show_center_confirm(
            "Stop the selected processing batch?",
            lambda batch_index=batch_index: self._set_batch_status(
                batch_index,
                "Stopped",
            ),
        )

    def _set_batch_status(self, batch_index: int, status: str) -> None:
        """Update a batch status for the UI mockup."""
        if batch_index < 0 or batch_index >= len(self._batches):
            return

        self._batches[batch_index]["status"] = status
        self._batches[batch_index]["message"] = status
        self._batches[batch_index]["progress"] = self._progress_for_status(status)
        self._current_batch_index = batch_index
        self._show_batch_view()
        self._select_visible_batch(batch_index)
        print(f"Batch status changed to {status}")

    def _run_selected_batch_pipeline(self) -> None:
        """Start the extraction and model pipeline for the selected batch."""
        if self._pipeline_worker is not None:
            return

        batch_index = self._selected_batch_index()
        if batch_index is None:
            print("Select a batch before running the pipeline.")
            return

        pdf_paths = self._pdf_paths_for_batch(batch_index)
        if not pdf_paths:
            print("The selected batch has no PDF files to process.")
            return

        batch = self._batches[batch_index]
        batch["status"] = "Preparing"
        batch["message"] = "Preparing pipeline"
        batch["progress"] = 5
        for file_info in batch["files"]:
            if file_info.get("path"):
                file_info["status"] = "Preparing"

        self._current_batch_index = batch_index
        self._running_batch_index = batch_index
        self._refresh_pipeline_view(batch_index)

        worker = ExtractionWorker(
            pdf_paths,
            self._batch_display_name(batch),
            template_name=batch.get("template_name"),
        )
        worker.progress_changed.connect(self._handle_pipeline_progress)
        worker.file_status_changed.connect(self._handle_file_status)
        worker.extraction_ready.connect(self._handle_extraction_ready)
        worker.extraction_failed.connect(self._handle_pipeline_failed)
        worker.finished.connect(self._finish_pipeline_worker)
        self._pipeline_worker = worker
        worker.start()

    def _pdf_paths_for_batch(self, batch_index: int) -> list[Path]:
        """Return PDF paths stored on the selected batch."""
        batch = self._batches[batch_index]
        pdf_paths = []
        for file_info in batch["files"]:
            raw_path = str(file_info.get("path", ""))
            if not raw_path:
                continue
            path = Path(raw_path)
            if path.suffix.lower() == ".pdf":
                pdf_paths.append(path)
        return pdf_paths

    def _handle_pipeline_progress(self, message: str, percent: int) -> None:
        """Apply pipeline progress updates to the selected batch."""
        batch_index = self._running_batch_index
        if batch_index is None or batch_index >= len(self._batches):
            return

        batch = self._batches[batch_index]
        batch["message"] = message
        batch["progress"] = max(0, min(100, int(percent)))
        batch["status"] = self._status_for_pipeline_progress(message, int(percent))

        if batch["status"] in {"Preparing", "Extracting", "Classifying"}:
            for file_info in batch["files"]:
                if file_info.get("status") not in {"Completed", "Failed"}:
                    file_info["status"] = str(batch["status"])

        self._refresh_pipeline_view(batch_index)

    def _status_for_pipeline_progress(self, message: str, percent: int) -> str:
        """Convert service progress messages to UI row statuses."""
        if percent >= 100:
            return "Completed"

        normalized_message = message.lower()
        if "prepar" in normalized_message:
            return "Preparing"
        if "extract" in normalized_message or "pdf" in normalized_message:
            return "Extracting"
        if (
            "model" in normalized_message
            or "classif" in normalized_message
            or "fvl" in normalized_message
        ):
            return "Classifying"
        return "Processing"

    def _handle_file_status(self, path_text: str, status: str) -> None:
        """Update one file row from pipeline status callbacks."""
        batch_index = self._running_batch_index
        if batch_index is None or batch_index >= len(self._batches):
            return

        self._set_file_status(batch_index, path_text, status)
        batch = self._batches[batch_index]
        batch["status"] = self._status_for_files(batch["files"])
        if batch["status"] == "Processing":
            batch["message"] = "Processing files"
        self._refresh_pipeline_view(batch_index)

    def _handle_extraction_ready(self, result: dict) -> None:
        """Stage A done: auto-finalize template matches, route the rest to Review."""
        batch_index = self._running_batch_index
        if batch_index is None or batch_index >= len(self._batches):
            return

        batch = self._batches[batch_index]
        batch["output_dir"] = result.get("batch_root")
        batch["extraction"] = result

        cases = result.get("cases", [])
        failed = [c for c in cases if c.get("resolution") == "failed"]
        crop_cases = [c for c in cases if c.get("resolution") == "needs_review"]
        resolved = [c for c in cases if c.get("resolution") in ("template", "model")]

        for case in failed:
            self._set_file_status(batch_index, str(case.get("source_pdf", "")), "Failed")
        for case in crop_cases:
            case["review_phase"] = "crop"
            self._set_file_status(batch_index, str(case.get("source_pdf", "")), "Awaiting Review")

        self._review_cases = list(crop_cases)
        self._analyze_batch_index = batch_index
        self._analyze_results = []

        if resolved:
            # Crop is resolved; OCR each to check confidence before finalizing.
            batch["message"] = f"Analyzing {len(resolved)} case(s)…"
            batch["progress"] = 90
            jobs = [
                {
                    "case": case,
                    "selected_table": case.get("selected_table"),
                    "selected_fvl": case.get("selected_fvl"),
                }
                for case in resolved
            ]
            worker = AnalyzeWorker(jobs)
            worker.analyzed.connect(self._on_batch_analyzed)
            worker.all_done.connect(self._on_batch_analyze_done)
            worker.finished.connect(self._release_analyze_worker)
            self._analyze_worker = worker
            worker.start()
        else:
            self._dispatch_after_analysis(batch_index)
        self._refresh_pipeline_view(batch_index)

    def _on_batch_analyzed(self, analysis: dict) -> None:
        self._analyze_results.append(analysis)

    def _on_batch_analyze_done(self) -> None:
        batch_index = self._analyze_batch_index
        if batch_index is None or batch_index >= len(self._batches):
            return
        low = [a for a in self._analyze_results if a.get("low_confidence")]
        high = [a for a in self._analyze_results if not a.get("low_confidence")]

        for analysis in low:
            analysis["review_phase"] = "values"
            self._set_file_status(
                batch_index, str(analysis.get("source_pdf", "")), "Awaiting Review"
            )
        self._review_cases.extend(low)

        if high:
            jobs = [
                {
                    "case": analysis,
                    "selected_table": analysis.get("selected_table"),
                    "selected_fvl": analysis.get("selected_fvl"),
                    "important_values": analysis.get("important_values"),
                }
                for analysis in high
            ]
            self._start_finalize_jobs(batch_index, jobs)

        self._dispatch_after_analysis(batch_index)

    def _dispatch_after_analysis(self, batch_index: int) -> None:
        if batch_index >= len(self._batches):
            return
        batch = self._batches[batch_index]
        if self._review_cases:
            self.review_requested.emit(list(self._review_cases))
            batch["message"] = f"{len(self._review_cases)} to review"
            batch["progress"] = 90
        else:
            batch["message"] = "Completed"
            batch["progress"] = 100
        batch["status"] = self._status_for_files(batch["files"]) if batch["files"] else "Completed"
        self._refresh_pipeline_view(batch_index)

    def _start_finalize_jobs(self, batch_index: int, jobs: list[dict]) -> None:
        """Finalize cases (template/high-confidence) in the background, no review needed."""
        worker = FinalizeWorker(jobs)
        worker.case_done.connect(
            lambda result, idx=batch_index: self._handle_auto_case_done(idx, result)
        )
        worker.finished.connect(self._release_finalize_worker)
        self._finalize_worker = worker
        worker.start()

    def _release_analyze_worker(self) -> None:
        if self._analyze_worker is not None:
            self._analyze_worker.deleteLater()
            self._analyze_worker = None

    def _populate_template_menu(self) -> None:
        """Rebuild the Apply-Template menu from the saved layout templates."""
        self._template_menu.clear()
        auto_action = self._template_menu.addAction("Auto (match / model)")
        auto_action.triggered.connect(lambda: self._set_batch_template(None))
        templates = layout_templates.load_templates()
        if templates:
            self._template_menu.addSeparator()
        for template in templates:
            name = str(template.get("name", ""))
            action = self._template_menu.addAction(name)
            action.triggered.connect(
                lambda _checked=False, chosen=name: self._set_batch_template(chosen)
            )

    def _set_batch_template(self, template_name: str | None) -> None:
        batch_index = self._selected_batch_index()
        if batch_index is None:
            return
        self._batches[batch_index]["template_name"] = template_name
        self._update_template_label()

    def _update_template_label(self) -> None:
        batch_index = self._selected_batch_index()
        name = None
        if batch_index is not None:
            name = self._batches[batch_index].get("template_name")
        self._template_label.setText(f"Template: {name or 'Auto'}")

    def _handle_auto_case_done(self, batch_index: int, result: dict) -> None:
        """Update a template-matched case after its background finalize completes."""
        if batch_index >= len(self._batches):
            return
        status = (
            "Completed" if result.get("status") in {"completed", "partial"} else "Failed"
        )
        self._set_file_status(batch_index, str(result.get("source_pdf", "")), status)
        batch = self._batches[batch_index]
        report = (result.get("outputs") or {}).get("report_pdf")
        if report:
            batch["report_pdf"] = report
        batch["status"] = self._status_for_files(batch["files"])
        self._refresh_pipeline_view(batch_index)

    def _release_finalize_worker(self) -> None:
        if self._finalize_worker is not None:
            self._finalize_worker.deleteLater()
            self._finalize_worker = None

    def apply_finalized_case(self, result: dict) -> None:
        """Update a file's status after it is finalized on the Review page.

        Matches the finalized case back to its file by source PDF path so the batch no
        longer shows 'Awaiting Review' once the user has reviewed it.
        """
        source_pdf = str(result.get("source_pdf", ""))
        if not source_pdf:
            return
        target = Path(source_pdf)
        status = (
            "Completed" if result.get("status") in {"completed", "partial"} else "Failed"
        )
        report = (result.get("outputs") or {}).get("report_pdf")

        for batch_index, batch in enumerate(self._batches):
            for file_info in batch["files"]:
                raw_path = str(file_info.get("path", ""))
                if raw_path and self._same_path(Path(raw_path), target):
                    file_info["status"] = status
                    if report:
                        file_info["report_pdf"] = report
                        batch["report_pdf"] = report
                    batch["status"] = self._status_for_files(batch["files"])
                    if self._is_valid_batch_index(batch_index):
                        self._refresh_pipeline_view(batch_index)
                    return

    def _handle_pipeline_failed(self, error_message: str) -> None:
        """Mark the running batch as failed and show a concise reason."""
        batch_index = self._running_batch_index
        if batch_index is None or batch_index >= len(self._batches):
            return

        batch = self._batches[batch_index]
        for file_info in batch["files"]:
            if file_info.get("status") not in {"Completed", "Failed"}:
                file_info["status"] = "Failed"

        batch["status"] = "Failed"
        batch["message"] = self._short_error_message(error_message)
        batch["progress"] = 0
        self._refresh_pipeline_view(batch_index)

    def _finish_pipeline_worker(self) -> None:
        """Release the worker reference and re-enable batch controls."""
        worker = self.sender()
        if worker is self._pipeline_worker:
            self._pipeline_worker = None
            self._running_batch_index = None
        if worker is not None:
            worker.deleteLater()
        self._update_batch_action_buttons()

    def _short_error_message(self, error_message: str) -> str:
        """Return the first useful line of a pipeline error."""
        for line in error_message.splitlines():
            clean_line = line.strip()
            if clean_line:
                return clean_line[:180]
        return "Pipeline failed"

    def _set_file_status(self, batch_index: int, path_text: str, status: str) -> bool:
        """Set a file status by exact path, then by filename fallback."""
        target_path = Path(path_text)
        target_name = target_path.name.lower()
        files = self._batches[batch_index]["files"]

        for file_info in files:
            raw_path = str(file_info.get("path", ""))
            if not raw_path:
                continue
            stored_path = Path(raw_path)
            if self._same_path(stored_path, target_path):
                file_info["status"] = status
                return True

        for file_info in files:
            raw_path = str(file_info.get("path", ""))
            if raw_path and Path(raw_path).name.lower() == target_name:
                file_info["status"] = status
                return True

        return False

    def _same_path(self, left: Path, right: Path) -> bool:
        """Compare paths robustly across copied and original file callbacks."""
        try:
            return left.expanduser().resolve() == right.expanduser().resolve()
        except OSError:
            return str(left).lower() == str(right).lower()

    def _refresh_pipeline_view(self, batch_index: int) -> None:
        """Refresh the visible upload table while preserving context."""
        selected_file_row = self._selected_file_row()
        self._current_batch_index = batch_index
        if self._is_file_view:
            self._show_file_view(batch_index)
            if (
                selected_file_row is not None
                and selected_file_row < self._table.rowCount()
            ):
                self._table.selectRow(selected_file_row)
            return

        self._show_batch_view()
        self._select_visible_batch(batch_index)

    def _add_pdf_files_from_dialog(self) -> None:
        """Open the native Windows file picker for PDF files."""
        selected_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add PDF Files",
            "",
            "PDF Files (*.pdf);;All Files (*)",
        )
        self._add_selected_paths_to_batch([Path(path_text) for path_text in selected_files])

    def _add_folder_from_dialog(self) -> None:
        """Open the native Windows folder picker and import PDFs recursively."""
        selected_folder = QFileDialog.getExistingDirectory(
            self,
            "Add Folder",
            "",
            QFileDialog.Option.ShowDirsOnly,
        )
        if not selected_folder:
            return
        self._add_selected_paths_to_batch([Path(selected_folder)])

    def _add_selected_paths_to_batch(self, selected_paths: list[Path]) -> None:
        """Add selected file or folder paths to the current batch."""
        if not selected_paths:
            return

        file_infos = self._upload_file_infos_for_paths(selected_paths)
        if not file_infos:
            print("No uploadable files found in the selected path.")
            return

        batch_index = self._target_batch_index_for_add()
        if batch_index is None:
            return

        self._add_files_to_batch(batch_index, file_infos)

    def _upload_file_infos_for_paths(self, selected_paths: list[Path]) -> list[dict[str, str]]:
        """Return upload records for selected PDF files and folders."""
        file_infos: list[dict[str, str]] = []
        for selected_path in selected_paths:
            if selected_path.is_dir():
                pdf_paths = sorted(
                    path for path in selected_path.rglob("*.pdf") if path.is_file()
                )
                for path in pdf_paths:
                    file_infos.append(
                        {
                            "name": str(Path(selected_path.name) / path.relative_to(selected_path)),
                            "path": str(path),
                            "status": "Waiting",
                        }
                    )
                continue

            if selected_path.is_file() and selected_path.suffix.lower() == ".pdf":
                file_infos.append(
                    {
                        "name": selected_path.name,
                        "path": str(selected_path),
                        "status": "Waiting",
                    }
                )

        return file_infos

    def _target_batch_index_for_add(self) -> int | None:
        """Choose where uploaded files go.

        From inside a batch (file view) the files are added to that batch. From the batch
        list, every upload creates a NEW batch -- uploads never silently append to an
        existing batch.
        """
        if self._is_file_view and self._is_valid_batch_index(self._current_batch_index):
            return self._current_batch_index
        return self._create_upload_batch()

    def _create_upload_batch(self) -> int:
        """Create a real upload batch and return its index."""
        batch = {
            "name": f"Upload {datetime.now().strftime('%H:%M')}",
            "date": date.today().isoformat(),
            "status": "Waiting",
            "message": "Ready",
            "progress": 0,
            "files": [],
        }
        self._batches.insert(0, batch)
        self._current_batch_index = 0
        return 0

    def _add_files_to_batch(self, batch_index: int, file_infos: list[dict[str, str]]) -> None:
        """Add selected PDF file records to the chosen batch."""
        if not file_infos:
            return

        batch = self._batches[batch_index]
        files = batch["files"]
        first_new_row = len(files)
        for file_info in file_infos:
            files.append(file_info)

        batch["status"] = self._status_for_files(files)
        batch["message"] = "Ready"
        batch["progress"] = self._progress_for_status(str(batch["status"]))
        self._current_batch_index = batch_index

        if self._is_file_view:
            self._show_file_view(batch_index)
            self._table.selectRow(first_new_row)
        else:
            self._show_batch_view()
            self._select_visible_batch(batch_index)

        print(f"Added {len(file_infos)} file(s) to {batch['name']}")

    def _show_remove_confirmation(self) -> None:
        """Show a centered confirmation before removing rows."""
        selected_rows = self._table.selectionModel().selectedRows()
        if not selected_rows:
            print("Select an item before removing.")
            return

        if self._is_file_view:
            self._pending_remove_rows = sorted(
                [selection.row() for selection in selected_rows],
                reverse=True,
            )
        else:
            batch_indexes = [
                self._batch_index_for_table_row(selection.row())
                for selection in selected_rows
            ]
            self._pending_remove_rows = sorted(
                [index for index in batch_indexes if index is not None],
                reverse=True,
            )
        if not self._pending_remove_rows:
            print("Select an item before removing.")
            return

        item_label = "file" if self._is_file_view else "batch"
        count = len(self._pending_remove_rows)
        message = (
            f"Remove the selected {item_label}?"
            if count == 1
            else f"Remove the selected {count} {item_label}s?"
        )
        self._show_center_confirm(message, self._remove_selected_rows)

    def _hide_remove_confirmation(self) -> None:
        """Clear pending remove state and hide the confirmation overlay."""
        self._pending_remove_rows = []
        self._hide_center_confirm()

    def _remove_selected_rows(self) -> None:
        """Remove selected mock batches or files after confirmation."""
        row_indexes = self._pending_remove_rows
        if not row_indexes:
            return

        if self._is_file_view:
            if not self._is_valid_batch_index(self._current_batch_index):
                self._hide_remove_confirmation()
                self._show_batch_view()
                return

            batch = self._batches[self._current_batch_index]
            files = batch["files"]
            for row_index in row_indexes:
                if 0 <= row_index < len(files):
                    files.pop(row_index)
            batch["status"] = self._status_for_files(files)
            batch["message"] = str(batch["status"])
            batch["progress"] = self._progress_for_status(str(batch["status"]))
            self._hide_remove_confirmation()
            self._show_file_view(self._current_batch_index)
            print("Removed selected file")
            return

        for row_index in row_indexes:
            if 0 <= row_index < len(self._batches):
                self._batches.pop(row_index)

        if self._batches:
            self._current_batch_index = min(
                max(self._current_batch_index, 0),
                len(self._batches) - 1,
            )
        else:
            self._current_batch_index = 0
        self._hide_remove_confirmation()
        self._show_batch_view()
        print("Removed selected batch")

    def _status_for_files(self, files: list[dict[str, object]]) -> str:
        """Calculate batch status from its files."""
        if not files:
            return "Waiting"
        statuses = {str(file_info["status"]) for file_info in files}
        if statuses == {"Completed"}:
            return "Completed"
        if "Awaiting Review" in statuses:
            return "Awaiting Review"
        if statuses.intersection(
            {"Preparing", "Processing", "Extracting", "Classifying"}
        ):
            return "Processing"
        if "Failed" in statuses and statuses <= {"Failed", "Completed"}:
            return "Failed"
        if "Completed" in statuses:
            return "Processing"
        return "Waiting"

    def _search_rows(self) -> None:
        """Filter visible rows by file name text."""
        query = self._search_input.text().strip().lower()
        name_column = self._name_column()

        for row_index in range(self._table.rowCount()):
            if not query:
                self._table.setRowHidden(row_index, False)
                continue

            if self._is_file_view:
                file_name = self._table.item(row_index, name_column).text().lower()
                should_hide = query not in file_name
            else:
                batch_index = self._batch_index_for_table_row(row_index)
                if batch_index is None:
                    self._table.setRowHidden(row_index, True)
                    continue

                batch = self._batches[batch_index]
                files = batch["files"]
                searchable_values = [
                    str(batch["name"]),
                    str(batch["date"]),
                    str(batch["status"]),
                    *[
                        str(file_info["name"])
                        for file_info in files
                    ],
                    *[
                        str(file_info["status"])
                        for file_info in files
                    ],
                ]
                should_hide = not any(
                    query in value.lower()
                    for value in searchable_values
                )

            self._table.setRowHidden(row_index, should_hide)

    def _clear_progress(self, text: str) -> None:
        """Reset the progress panel when no row is available."""
        self._progress_bar.setValue(0)
        self._selected_item_label.setText(text)
        self._status_label.setText("Idle")

    def _build_center_confirm_overlay(self) -> None:
        """Create a centered in-page confirmation overlay."""
        self._confirm_overlay = QFrame(self)
        self._confirm_overlay.setObjectName("confirmOverlay")
        self._confirm_overlay.setVisible(False)

        overlay_layout = QVBoxLayout(self._confirm_overlay)
        overlay_layout.setContentsMargins(24, 24, 24, 24)
        overlay_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("centerConfirmCard")
        card.setFixedWidth(420)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 18, 20, 18)
        card_layout.setSpacing(14)

        self._confirm_message_label = QLabel()
        self._confirm_message_label.setObjectName("confirmText")
        self._confirm_message_label.setWordWrap(True)
        self._confirm_message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)

        cancel_button = QPushButton("Cancel")
        cancel_button.setProperty("buttonRole", "secondary")
        cancel_button.clicked.connect(self._hide_remove_confirmation)

        confirm_button = QPushButton("Confirm")
        confirm_button.setProperty("buttonRole", "danger")
        confirm_button.clicked.connect(self._run_center_confirm)

        button_row.addStretch(1)
        button_row.addWidget(cancel_button)
        button_row.addWidget(confirm_button)

        card_layout.addWidget(self._confirm_message_label)
        card_layout.addLayout(button_row)
        overlay_layout.addWidget(card)
        self._confirm_overlay.setGeometry(self.rect())

    def _show_center_confirm(self, message: str, action) -> None:
        """Show the centered confirmation overlay."""
        self._pending_confirm_action = action
        self._confirm_message_label.setText(message)
        self._confirm_overlay.setGeometry(self.rect())
        self._confirm_overlay.setVisible(True)
        self._confirm_overlay.raise_()

    def _hide_center_confirm(self) -> None:
        """Hide the centered confirmation overlay."""
        self._pending_confirm_action = None
        self._confirm_overlay.setVisible(False)

    def _run_center_confirm(self) -> None:
        """Run the pending action from the centered overlay."""
        action = self._pending_confirm_action
        self._hide_center_confirm()
        if action is not None:
            action()

    def resizeEvent(self, event) -> None:
        """Keep the centered confirmation overlay aligned with the page."""
        super().resizeEvent(event)
        if hasattr(self, "_confirm_overlay"):
            self._confirm_overlay.setGeometry(self.rect())
