"""Settings page: app configuration (low-confidence review threshold)."""

from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from services.pipeline_runner import APP_SETTINGS_PATH, _low_confidence_threshold


class SettingsPage(QWidget):
    """App settings backed by config/app_settings.json."""

    def __init__(self) -> None:
        super().__init__()
        self._threshold_spin: QDoubleSpinBox
        self._status_label: QLabel
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        page_frame = QFrame()
        page_frame.setObjectName("pageSurface")
        page_layout = QVBoxLayout(page_frame)
        page_layout.setContentsMargins(24, 24, 24, 24)
        page_layout.setSpacing(16)

        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        page_layout.addWidget(title)

        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setSpacing(10)

        section_title = QLabel("Extraction Review")
        section_title.setObjectName("sectionTitle")
        panel_layout.addWidget(section_title)

        description = QLabel(
            "If any key extracted value has an OCR confidence below this threshold, the "
            "case is sent to Review so you can compare against the original and correct it."
        )
        description.setObjectName("detailText")
        description.setWordWrap(True)
        panel_layout.addWidget(description)

        row = QHBoxLayout()
        row.setSpacing(10)
        field_label = QLabel("Low-confidence threshold")
        field_label.setObjectName("fieldLabel")

        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(0.0, 1.0)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setDecimals(2)
        self._threshold_spin.setValue(_low_confidence_threshold())
        self._threshold_spin.setFixedWidth(100)

        save_button = QPushButton("Save")
        save_button.clicked.connect(self._save)

        self._status_label = QLabel("")
        self._status_label.setObjectName("detailText")

        row.addWidget(field_label)
        row.addWidget(self._threshold_spin)
        row.addWidget(save_button)
        row.addWidget(self._status_label)
        row.addStretch(1)
        panel_layout.addLayout(row)

        page_layout.addWidget(panel)
        page_layout.addStretch(1)
        layout.addWidget(page_frame)

    def showEvent(self, event) -> None:
        """Reflect the persisted threshold whenever the page is shown."""
        super().showEvent(event)
        self._threshold_spin.setValue(_low_confidence_threshold())
        self._status_label.setText("")

    def _save(self) -> None:
        data = {}
        if APP_SETTINGS_PATH.exists():
            try:
                data = json.loads(APP_SETTINGS_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        data["low_confidence_threshold"] = round(self._threshold_spin.value(), 2)
        APP_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        APP_SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self._status_label.setText("Saved.")
