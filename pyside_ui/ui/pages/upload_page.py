"""Upload page UI with mock batch and file progress display."""

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt
from PySide6.QtGui import QColor, QBrush, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QProgressBar,
    QPushButton,
    QStyledItemDelegate,
    QStyle,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTreeView,
    QVBoxLayout,
    QWidget,
)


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
    """UI for managing mock PDF batches and files."""

    def __init__(self) -> None:
        """Initialize the upload page widgets."""
        super().__init__()
        self._progress_animation = QPropertyAnimation(self)
        self._batches = self._create_mock_batches()
        self._is_file_view = False
        self._select_mode = False
        self._current_batch_index = 0
        self._next_file_number = 10
        self._visible_batch_indexes: list[int] = []
        self._pending_remove_rows: list[int] = []
        self._pending_confirm_action = None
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

        self._back_button = QPushButton("Back to Batches")
        self._back_button.setProperty("buttonRole", "secondary")
        self._back_button.clicked.connect(self._show_batch_view_with_transition)

        self._add_file_button = QPushButton("Add File/Folder")
        self._add_file_button.clicked.connect(self._add_files_or_folders_from_dialog)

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

        layout.addLayout(header_row)
        layout.addWidget(self._table, 1)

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
        layout.addStretch(1)
        layout.addLayout(priority_row)
        layout.addWidget(self._stop_button)
        layout.addWidget(self._view_files_button)
        layout.addWidget(self._remove_button)

        return panel

    def _create_mock_batches(self) -> list[dict[str, object]]:
        """Create mock batch data for the UI only."""
        batches = [
            {
                "name": "Morning Batch",
                "date": "2026-05-15",
                "status": "Completed",
                "files": [
                    {"name": "morning_001.pdf", "status": "Completed"},
                    {"name": "morning_002.pdf", "status": "Completed"},
                    {"name": "morning_003.pdf", "status": "Completed"},
                ],
            },
            {
                "name": "Clinic A Follow-up",
                "date": "2026-05-24",
                "status": "Processing",
                "files": [
                    {"name": "clinic_a_101.pdf", "status": "Completed"},
                    {"name": "clinic_a_102.pdf", "status": "Processing"},
                    {"name": "clinic_a_103.pdf", "status": "Waiting"},
                    {"name": "clinic_a_104.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "New Referrals",
                "date": "2026-05-23",
                "status": "Waiting",
                "files": [
                    {"name": "referral_201.pdf", "status": "Waiting"},
                    {"name": "referral_202.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Ward Review Queue",
                "date": "2026-05-22",
                "status": "Waiting",
                "files": [
                    {"name": "ward_review_301.pdf", "status": "Waiting"},
                    {"name": "ward_review_302.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Pre-Surgery Checks",
                "date": "2026-05-21",
                "status": "Waiting",
                "files": [
                    {"name": "pre_surgery_401.pdf", "status": "Waiting"},
                    {"name": "pre_surgery_402.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Pulmonary Clinic Batch",
                "date": "2026-05-20",
                "status": "Waiting",
                "files": [
                    {"name": "pulmonary_501.pdf", "status": "Waiting"},
                    {"name": "pulmonary_502.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Community Referral Batch",
                "date": "2026-05-19",
                "status": "Waiting",
                "files": [
                    {"name": "community_601.pdf", "status": "Waiting"},
                    {"name": "community_602.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Afternoon Walk-ins",
                "date": "2026-05-18",
                "status": "Waiting",
                "files": [
                    {"name": "walk_in_701.pdf", "status": "Waiting"},
                    {"name": "walk_in_702.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Follow-up Review Batch",
                "date": "2026-05-17",
                "status": "Waiting",
                "files": [
                    {"name": "follow_up_801.pdf", "status": "Waiting"},
                    {"name": "follow_up_802.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Occupational Health Batch",
                "date": "2026-05-16",
                "status": "Waiting",
                "files": [
                    {"name": "occupational_901.pdf", "status": "Waiting"},
                    {"name": "occupational_902.pdf", "status": "Waiting"},
                ],
            },
            {
                "name": "Evening Upload Batch",
                "date": "2026-05-14",
                "status": "Waiting",
                "files": [
                    {"name": "evening_1001.pdf", "status": "Waiting"},
                    {"name": "evening_1002.pdf", "status": "Waiting"},
                ],
            },
        ]
        return sorted(batches, key=lambda batch: str(batch["date"]), reverse=True)

    def _show_batch_view(self) -> None:
        """Show the batch queue table."""
        self._is_file_view = False
        self._title_label.setText("Upload PDFs")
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

        if self._visible_batch_indexes:
            row_to_select = 0
            if self._current_batch_index in self._visible_batch_indexes:
                row_to_select = self._visible_batch_indexes.index(
                    self._current_batch_index
                )
            self._table.selectRow(row_to_select)
        else:
            self._clear_progress("No batch selected")
        self._update_batch_action_buttons()

    def _show_batch_view_with_transition(self) -> None:
        """Animate back from the file list to the batch queue."""
        if not self._is_file_view:
            self._show_batch_view()
            return

        self._animate_view_transition(self._show_batch_view)

    def _show_file_view(self, batch_index: int) -> None:
        """Show all files in the selected batch."""
        self._is_file_view = True
        self._current_batch_index = batch_index
        batch = self._batches[batch_index]

        self._title_label.setText(self._batch_display_name(batch))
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
        if status == "Paused":
            return QBrush(QColor("#eef1ff"))
        if status == "Stopped":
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
                if str(batch["status"]) in {"Processing", "Waiting", "Paused"}
            ]

        return list(range(len(self._batches)))

    def _batch_index_for_table_row(self, row_index: int) -> int | None:
        """Return the source batch index for a visible table row."""
        if self._is_file_view or row_index < 0:
            return None

        name_item = self._table.item(row_index, self._name_column())
        if name_item is not None:
            batch_index = name_item.data(Qt.ItemDataRole.UserRole)
            if isinstance(batch_index, int):
                return batch_index

        if row_index < len(self._visible_batch_indexes):
            return self._visible_batch_indexes[row_index]

        return None

    def _select_visible_batch(self, batch_index: int) -> None:
        """Select a visible batch row by its source batch index."""
        for row_index in range(self._table.rowCount()):
            if self._batch_index_for_table_row(row_index) == batch_index:
                self._table.selectRow(row_index)
                return

    def _handle_table_click(self, row_index: int, column_index: int) -> None:
        """Handle selecting a row."""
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
        else:
            batch_name = self._table.item(row_index, name_column).text()
            status = self._table.item(row_index, status_column).text()
            self._selected_item_label.setText(batch_name)
            batch_index = self._batch_index_for_table_row(row_index)
            if batch_index is not None:
                self._current_batch_index = batch_index

        self._sync_selection_indicators()
        self._status_label.setText(status)
        self._animate_progress(self._progress_for_status(status))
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

        return self._batch_index_for_table_row(selected_row)

    def _update_batch_action_buttons(self) -> None:
        """Update batch-only action button visibility and enabled state."""
        show_batch_actions = not self._is_file_view and not self._select_mode
        selected_index = self._selected_batch_index()
        selected_file_row = self._selected_file_row()

        self._view_files_button.setVisible(show_batch_actions)
        self._push_up_button.setVisible(not self._select_mode)
        self._remove_button.setVisible(True)
        self._add_file_button.setEnabled(True)
        self._multi_select_button.setEnabled(True)

        has_single_batch = selected_index is not None
        self._view_files_button.setEnabled(has_single_batch)

        if self._is_file_view:
            self._push_up_button.setEnabled(
                selected_file_row is not None and selected_file_row > 0
            )
        else:
            self._push_up_button.setEnabled(
                has_single_batch and selected_index is not None and selected_index > 0
            )

        selected_status = self._selected_batch_status()
        show_processing_actions = show_batch_actions and selected_status == "Processing"
        self._pause_button.setVisible(show_processing_actions)
        self._stop_button.setVisible(show_processing_actions)
        self._pause_button.setEnabled(show_processing_actions)
        self._stop_button.setEnabled(show_processing_actions)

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
        if batch_index is None:
            return None

        return str(self._batches[batch_index]["status"])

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
        if status == "Processing":
            return 68
        if status == "Paused":
            return 68
        if status == "Stopped":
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
        self._current_batch_index = batch_index
        self._show_batch_view()
        self._select_visible_batch(batch_index)
        print(f"Batch status changed to {status}")

    def _add_files_or_folders_from_dialog(self) -> None:
        """Open one picker that accepts selected files and folders."""
        batch_index = self._target_batch_index_for_add()
        if batch_index is None:
            return

        dialog = QFileDialog(self, "Add Files or Folders")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, False)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setNameFilters(["PDF Files (*.pdf)", "All Files (*)"])
        dialog.setViewMode(QFileDialog.ViewMode.Detail)

        for view in [
            *dialog.findChildren(QListView),
            *dialog.findChildren(QTreeView),
        ]:
            view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

        if not dialog.exec():
            return

        selected_paths = [Path(path_text) for path_text in dialog.selectedFiles()]
        file_names = self._upload_file_names_for_paths(selected_paths)
        if not file_names:
            print("No uploadable files found in the selected path.")
            return

        self._add_files_to_batch(batch_index, file_names)

    def _upload_file_names_for_paths(self, selected_paths: list[Path]) -> list[str]:
        """Return upload names for selected files and PDF folders."""
        file_names: list[str] = []
        for selected_path in selected_paths:
            if selected_path.is_dir():
                pdf_paths = sorted(
                    path for path in selected_path.rglob("*.pdf") if path.is_file()
                )
                file_names.extend(
                    str(Path(selected_path.name) / path.relative_to(selected_path))
                    for path in pdf_paths
                )
                continue

            if selected_path.is_file():
                file_names.append(selected_path.name)

        return file_names

    def _target_batch_index_for_add(self) -> int | None:
        """Return the selected or open batch index for adding files."""
        if not self._batches:
            print("Create a batch before adding a file.")
            return None

        batch_index = self._current_batch_index
        if not self._is_file_view:
            selected_rows = self._table.selectionModel().selectedRows()
            if selected_rows:
                selected_batch_index = self._batch_index_for_table_row(
                    selected_rows[0].row()
                )
                if selected_batch_index is not None:
                    batch_index = selected_batch_index

        if 0 <= batch_index < len(self._batches):
            return batch_index

        return 0

    def _add_files_to_batch(self, batch_index: int, file_names: list[str]) -> None:
        """Add selected filenames to the chosen batch."""
        if not file_names:
            return

        batch = self._batches[batch_index]
        files = batch["files"]
        first_new_row = len(files)
        for file_name in file_names:
            files.append({"name": file_name, "status": "Waiting"})

        batch["status"] = self._status_for_files(files)
        self._current_batch_index = batch_index

        if self._is_file_view:
            self._show_file_view(batch_index)
            self._table.selectRow(first_new_row)
        else:
            self._show_batch_view()
            self._select_visible_batch(batch_index)

        print(f"Added {len(file_names)} file(s) to {batch['name']}")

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
            batch = self._batches[self._current_batch_index]
            files = batch["files"]
            for row_index in row_indexes:
                if 0 <= row_index < len(files):
                    files.pop(row_index)
            batch["status"] = self._status_for_files(files)
            self._hide_remove_confirmation()
            self._show_file_view(self._current_batch_index)
            print("Removed selected file")
            return

        for row_index in row_indexes:
            if 0 <= row_index < len(self._batches):
                self._batches.pop(row_index)

        self._current_batch_index = min(self._current_batch_index, len(self._batches) - 1)
        self._hide_remove_confirmation()
        self._show_batch_view()
        print("Removed selected batch")

    def _status_for_files(self, files: list[dict[str, str]]) -> str:
        """Calculate a mock batch status from its files."""
        if not files:
            return "Waiting"
        if all(file_info["status"] == "Completed" for file_info in files):
            return "Completed"
        if any(file_info["status"] == "Processing" for file_info in files):
            return "Processing"
        if any(file_info["status"] == "Completed" for file_info in files):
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
