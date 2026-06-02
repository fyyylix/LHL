"""Generated Reports: real, batch-grouped list of finalized report PDFs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from services import reports_store


class ReportsPage(QWidget):
    """Lists the user's generated reports grouped by upload batch."""

    def __init__(self) -> None:
        super().__init__()
        self._batches: list[dict] = []
        self._current_reports: list[dict] = []

        self._batch_list: QListWidget
        self._report_table: QTableWidget
        self._search_input: QLineEdit
        self._empty_label: QLabel
        self._batch_title: QLabel

        self._build_ui()
        self.refresh()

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

        header_row = QHBoxLayout()
        title_label = QLabel("Generated Reports")
        title_label.setObjectName("pageTitle")
        header_row.addWidget(title_label)
        header_row.addStretch(1)

        self._search_input = QLineEdit()
        self._search_input.setPlaceholderText("Search by file or result")
        self._search_input.setMinimumWidth(240)
        self._search_input.textChanged.connect(self._apply_search)
        header_row.addWidget(self._search_input)

        refresh_button = QPushButton("Refresh")
        refresh_button.setProperty("buttonRole", "secondary")
        refresh_button.clicked.connect(self.refresh)
        header_row.addWidget(refresh_button)

        page_layout.addLayout(header_row)

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        content_row.addWidget(self._build_batch_panel())
        content_row.addWidget(self._build_report_panel(), 1)
        page_layout.addLayout(content_row, 1)

        layout.addWidget(page_frame)

    def _build_batch_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(260)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 16, 16, 16)
        panel_layout.setSpacing(12)

        title = QLabel("Batches")
        title.setObjectName("sectionTitle")
        panel_layout.addWidget(title)

        self._batch_list = QListWidget()
        self._batch_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._batch_list.currentRowChanged.connect(self._on_batch_changed)
        panel_layout.addWidget(self._batch_list, 1)

        return panel

    def _build_report_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 16, 16, 16)
        panel_layout.setSpacing(12)

        self._batch_title = QLabel("Reports")
        self._batch_title.setObjectName("sectionTitle")
        panel_layout.addWidget(self._batch_title)

        self._report_table = QTableWidget(0, 4)
        self._report_table.setHorizontalHeaderLabels(["File", "Result", "Status", "Generated"])
        self._report_table.verticalHeader().setVisible(False)
        self._report_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._report_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._report_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._report_table.setAlternatingRowColors(True)
        header = self._report_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self._report_table.doubleClicked.connect(lambda _index: self._open_selected_report())
        panel_layout.addWidget(self._report_table, 1)

        self._empty_label = QLabel("No reports yet. Generate one from the Upload page.")
        self._empty_label.setObjectName("detailText")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        panel_layout.addWidget(self._empty_label)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        open_button = QPushButton("Open Report")
        open_button.clicked.connect(self._open_selected_report)
        button_row.addWidget(open_button)
        panel_layout.addLayout(button_row)

        return panel

    # ---- data ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        """Reload reports whenever the page becomes visible."""
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        """Reload the report registry from disk and repopulate."""
        previous_row = self._batch_list.currentRow() if hasattr(self, "_batch_list") else 0
        self._batches = reports_store.load_reports_grouped()
        self._batch_list.blockSignals(True)
        self._batch_list.clear()
        for batch in self._batches:
            count = len(batch.get("cases", []))
            date = str(batch.get("created_at", ""))[:10]
            item = QListWidgetItem(f"{batch.get('batch_name', '?')}\n{date} · {count} report(s)")
            self._batch_list.addItem(item)
        self._batch_list.blockSignals(False)

        if self._batches:
            row = min(max(previous_row, 0), len(self._batches) - 1)
            self._batch_list.setCurrentRow(row)
            self._on_batch_changed(row)
        else:
            self._current_reports = []
            self._batch_title.setText("Reports")
            self._populate_table([])

    def _on_batch_changed(self, row: int) -> None:
        if 0 <= row < len(self._batches):
            batch = self._batches[row]
            self._batch_title.setText(f"Reports — {batch.get('batch_name', '')}")
            self._current_reports = batch.get("cases", [])
            self._apply_search()

    def _apply_search(self) -> None:
        query = self._search_input.text().strip().lower()
        if not query:
            self._populate_table(self._current_reports)
            return
        filtered = [
            record
            for record in self._current_reports
            if query in self._case_display_name(record).lower()
            or query in str(record.get("overall_result", "")).lower()
        ]
        self._populate_table(filtered)

    def _populate_table(self, records: list[dict]) -> None:
        self._report_table.setRowCount(0)
        for record in records:
            row = self._report_table.rowCount()
            self._report_table.insertRow(row)
            self._set_cell(row, 0, self._case_display_name(record), record)
            self._set_cell(row, 1, str(record.get("overall_result", "")), record)
            self._set_cell(row, 2, str(record.get("status", "")).title(), record)
            self._set_cell(row, 3, str(record.get("created_at", "")).replace("T", " "), record)

        has_reports = self._report_table.rowCount() > 0
        self._empty_label.setVisible(not has_reports)
        self._report_table.setVisible(has_reports)
        if not self._batches:
            self._empty_label.setText("No reports yet. Generate one from the Upload page.")
        elif not has_reports:
            self._empty_label.setText("No reports match your search.")

    def _set_cell(self, row: int, column: int, text: str, record: dict) -> None:
        item = QTableWidgetItem(text)
        item.setData(Qt.ItemDataRole.UserRole, record)
        if column == 2:
            status = str(record.get("status", "")).lower()
            if status == "completed":
                item.setForeground(QColor("#1f7a3d"))
            elif status == "failed":
                item.setForeground(QColor("#b4232c"))
            else:
                item.setForeground(QColor("#9a6a12"))
        self._report_table.setItem(row, column, item)

    def _case_display_name(self, record: dict) -> str:
        source = record.get("source_pdf") or ""
        if source:
            return Path(source).name
        return str(record.get("case_id", "report"))

    def _open_selected_report(self) -> None:
        selected = self._report_table.selectionModel().selectedRows()
        if not selected:
            return
        item = self._report_table.item(selected[0].row(), 0)
        record = item.data(Qt.ItemDataRole.UserRole) if item else None
        report_pdf = (record or {}).get("report_pdf")
        if report_pdf and Path(report_pdf).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(report_pdf))
        else:
            self._empty_label.setText("Report file not found on disk.")
            self._empty_label.setVisible(True)
