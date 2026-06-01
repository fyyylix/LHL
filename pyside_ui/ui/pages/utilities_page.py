"""Utilities page UI with layout manager and OCR preview placeholder."""

from datetime import date
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class UtilitiesPage(QWidget):
    """UI for the layouts manager and preview area."""

    def __init__(self) -> None:
        """Initialize the utilities page UI."""
        super().__init__()
        self._layouts_table: QTableWidget
        self._build_ui()

    def _build_ui(self) -> None:
        """Construct the utilities page layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        page_frame = QFrame()
        page_frame.setObjectName("pageSurface")
        page_layout = QVBoxLayout(page_frame)
        page_layout.setContentsMargins(24, 24, 24, 24)
        page_layout.setSpacing(18)

        header_row = QHBoxLayout()
        header_row.setSpacing(12)

        title_label = QLabel("Layouts Manager")
        title_label.setObjectName("pageTitle")

        add_button = QPushButton("Add Layout")
        edit_button = QPushButton("Edit Layout")
        delete_button = QPushButton("Delete Layout")
        edit_button.setProperty("buttonRole", "secondary")
        delete_button.setProperty("buttonRole", "danger")

        add_button.clicked.connect(self._add_layout_from_dialog)
        edit_button.clicked.connect(lambda: print("Edit Layout clicked"))
        delete_button.clicked.connect(lambda: print("Delete Layout clicked"))

        header_row.addWidget(title_label)
        header_row.addStretch(1)
        header_row.addWidget(add_button)
        header_row.addWidget(edit_button)
        header_row.addWidget(delete_button)

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        content_row.addWidget(self._build_table_panel(), 1)
        content_row.addWidget(self._build_preview_panel())

        page_layout.addLayout(header_row)
        page_layout.addLayout(content_row, 1)

        layout.addWidget(page_frame)

    def _build_table_panel(self) -> QFrame:
        """Create the mock layouts table panel."""
        panel = QFrame()
        panel.setObjectName("panelFrame")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        panel_title = QLabel("Saved Layouts")
        panel_title.setObjectName("sectionTitle")

        self._layouts_table = QTableWidget(3, 3)
        table = self._layouts_table
        table.setHorizontalHeaderLabels(["Layout Name", "Created Date", "Last Used"])
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)

        table_header = table.horizontalHeader()
        table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        table_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        rows = [
            ("Default Layout", "2026-01-12", "2026-05-02"),
            ("Clinic A", "2025-11-07", "2026-04-21"),
            ("Clinic B", "2025-09-30", "2026-03-15"),
        ]

        for row_index, row_values in enumerate(rows):
            for column_index, value in enumerate(row_values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                table.setItem(row_index, column_index, item)
            table.setRowHeight(row_index, 42)

        table.selectRow(0)

        layout.addWidget(panel_title)
        layout.addWidget(table, 1)

        return panel

    def _add_layout_from_dialog(self) -> None:
        """Open the laptop file picker and add selected layout files."""
        dialog = QFileDialog(self, "Add Layout")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)
        dialog.setNameFilters(
            ["Layout Files (*.json *.yaml *.yml *.xml *.txt)", "All Files (*)"]
        )
        if not dialog.exec():
            return

        file_paths = dialog.selectedFiles()
        created_date = date.today().isoformat()
        first_new_row = self._layouts_table.rowCount()
        for file_path_text in file_paths:
            file_path = Path(file_path_text)
            row_index = self._layouts_table.rowCount()
            self._layouts_table.insertRow(row_index)

            row_values = [
                file_path.stem or file_path.name,
                created_date,
                "Never",
            ]
            for column_index, value in enumerate(row_values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
                )
                self._layouts_table.setItem(row_index, column_index, item)
            self._layouts_table.setRowHeight(row_index, 42)

        self._layouts_table.selectRow(first_new_row)
        print(f"Added {len(file_paths)} layout(s)")

    def _build_preview_panel(self) -> QFrame:
        """Create the OCR preview placeholder panel."""
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(330)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title_label = QLabel("OCR Preview Area")
        title_label.setObjectName("sectionTitle")

        preview_frame = QFrame()
        preview_frame.setObjectName("previewFrame")
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(16, 16, 16, 16)
        preview_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        preview_label = QLabel("Preview")
        preview_label.setObjectName("previewLabel")
        preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(preview_label)

        layout.addWidget(title_label)
        layout.addWidget(preview_frame, 1)

        return panel
