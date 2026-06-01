"""Settings page UI placeholder."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


class SettingsPage(QWidget):
    """Simple placeholder for future settings."""

    def __init__(self) -> None:
        """Initialize the settings page UI."""
        super().__init__()
        self._build_ui()

    def _build_ui(self) -> None:
        """Construct the settings page layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        page_frame = QFrame()
        page_frame.setObjectName("pageSurface")

        page_layout = QVBoxLayout(page_frame)
        page_layout.setContentsMargins(24, 24, 24, 24)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        label = QLabel("Settings (Coming Soon)")
        label.setObjectName("emptyStateTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        page_layout.addWidget(label)
        layout.addWidget(page_frame)
