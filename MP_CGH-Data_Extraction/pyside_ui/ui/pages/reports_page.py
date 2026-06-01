"""Reports page UI with filters and a mock report viewer."""

from typing import Callable

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QDateEdit,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class ReviewSection(QFrame):
    """Reusable section widget for report review."""

    def __init__(
        self,
        title: str,
        content: str,
        confirm_callback: Callable[[str, Callable[[], None]], None],
    ) -> None:
        """Initialize the section with mock content and controls."""
        super().__init__()
        self.setObjectName("reviewSection")
        self._title = title
        self._confirm_callback = confirm_callback
        self._reject_input: QLineEdit

        self._build_ui(title, content)

    def _build_ui(self, title: str, content: str) -> None:
        """Build the review section layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title_label = QLabel(title)
        title_label.setObjectName("sectionTitle")

        content_box = QTextEdit()
        content_box.setReadOnly(True)
        content_box.setText(content)
        content_box.setMinimumHeight(88)
        content_box.setMaximumHeight(108)

        button_row = QHBoxLayout()
        button_row.setSpacing(8)

        accept_button = QPushButton("Accept")
        accept_button.setProperty("buttonRole", "success")
        accept_button.clicked.connect(self._accept_section)

        reject_button = QPushButton("Reject")
        reject_button.setProperty("buttonRole", "secondary")
        reject_button.clicked.connect(self._reject_section)

        button_row.addWidget(accept_button)
        button_row.addWidget(reject_button)
        button_row.addStretch(1)

        self._reject_input = QLineEdit()
        self._reject_input.setPlaceholderText("Reason for rejection")
        self._reject_input.setVisible(False)

        layout.addWidget(title_label)
        layout.addWidget(content_box)
        layout.addLayout(button_row)
        layout.addWidget(self._reject_input)

    def _accept_section(self) -> None:
        """Ask for centered confirmation before accepting."""
        self._confirm_callback(f"Accept {self._title}?", self._apply_accept)

    def _reject_section(self) -> None:
        """Ask for centered confirmation before rejecting."""
        self._confirm_callback(f"Reject {self._title}?", self._apply_reject)

    def _apply_accept(self) -> None:
        """Apply the mock accept action."""
        self._reject_input.setVisible(False)
        print("Section accepted")

    def _apply_reject(self) -> None:
        """Apply the mock reject action."""
        self._reject_input.setVisible(True)
        print("Section rejected")


class ReportsPage(QWidget):
    """Reports page with filters and review panels."""

    def __init__(self) -> None:
        """Initialize the reports page UI."""
        super().__init__()
        self._confirm_overlay: QFrame
        self._confirm_message_label: QLabel
        self._pending_confirm_action: Callable[[], None] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        """Construct the reports page layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        page_frame = QFrame()
        page_frame.setObjectName("pageSurface")
        page_layout = QVBoxLayout(page_frame)
        page_layout.setContentsMargins(24, 24, 24, 24)
        page_layout.setSpacing(18)

        title_label = QLabel("Generated Reports")
        title_label.setObjectName("pageTitle")

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        content_row.addWidget(self._build_batch_panel())
        content_row.addWidget(self._build_viewer_panel(), 1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)

        confirm_button = QPushButton("Confirm Review")
        confirm_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        confirm_button.clicked.connect(
            lambda: self._show_center_confirm(
                "Confirm this review?",
                self._confirm_review,
            )
        )

        bottom_row.addWidget(confirm_button)

        page_layout.addWidget(title_label)
        page_layout.addWidget(self._build_filter_panel())
        page_layout.addLayout(content_row, 1)
        page_layout.addLayout(bottom_row)

        layout.addWidget(page_frame)
        self._build_center_confirm_overlay()

    def _build_filter_panel(self) -> QFrame:
        """Create the report filters row."""
        panel = QFrame()
        panel.setObjectName("panelFrame")

        layout = QHBoxLayout(panel)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        from_label = QLabel("From")
        from_label.setObjectName("fieldLabel")
        from_date = QDateEdit()
        from_date.setCalendarPopup(True)
        from_date.setDisplayFormat("yyyy-MM-dd")
        from_date.setDate(QDate(2026, 5, 1))

        to_label = QLabel("To")
        to_label.setObjectName("fieldLabel")
        to_date = QDateEdit()
        to_date.setCalendarPopup(True)
        to_date.setDisplayFormat("yyyy-MM-dd")
        to_date.setDate(QDate(2026, 5, 12))

        search_input = QLineEdit()
        search_input.setPlaceholderText("Search report ID")
        search_input.setMinimumWidth(240)

        layout.addWidget(from_label)
        layout.addWidget(from_date)
        layout.addWidget(to_label)
        layout.addWidget(to_date)
        layout.addStretch(1)
        layout.addWidget(search_input)

        return panel

    def _build_batch_panel(self) -> QFrame:
        """Create the report batch list panel."""
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(270)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title_label = QLabel("Batches")
        title_label.setObjectName("sectionTitle")

        batch_list = QListWidget()
        batch_list.addItems(
            [
                "RPT-2405-011  Morning Batch",
                "RPT-2405-012  Clinic A Follow-up",
                "RPT-2405-013  New Referrals",
                "RPT-2405-014  Pending Review",
            ]
        )
        batch_list.setCurrentRow(0)

        layout.addWidget(title_label)
        layout.addWidget(batch_list, 1)

        return panel

    def _build_viewer_panel(self) -> QFrame:
        """Create the report viewer with review sections."""
        panel = QFrame()
        panel.setObjectName("panelFrame")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title_label = QLabel("Report Viewer")
        title_label.setObjectName("sectionTitle")

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        viewer_widget = QWidget()
        viewer_layout = QVBoxLayout(viewer_widget)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.setSpacing(12)

        viewer_layout.addWidget(
            ReviewSection(
                "Spirometry Analysis",
                "FEV1 and FVC values are within the expected mock range. "
                "No real clinical calculation is performed.",
                self._show_center_confirm,
            )
        )
        viewer_layout.addWidget(
            ReviewSection(
                "Flow Volume Loop Analysis",
                "The placeholder loop pattern is marked as acceptable for review. "
                "This text is sample report content only.",
                self._show_center_confirm,
            )
        )
        viewer_layout.addWidget(
            ReviewSection(
                "Suggested Action",
                "Proceed with routine review and confirm the generated summary "
                "after checking the mock sections above.",
                self._show_center_confirm,
            )
        )
        viewer_layout.addStretch(1)

        scroll_area.setWidget(viewer_widget)

        layout.addWidget(title_label)
        layout.addWidget(scroll_area, 1)

        return panel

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
        cancel_button.clicked.connect(self._hide_center_confirm)

        confirm_button = QPushButton("Confirm")
        confirm_button.setProperty("buttonRole", "success")
        confirm_button.clicked.connect(self._run_center_confirm)

        button_row.addStretch(1)
        button_row.addWidget(cancel_button)
        button_row.addWidget(confirm_button)

        card_layout.addWidget(self._confirm_message_label)
        card_layout.addLayout(button_row)
        overlay_layout.addWidget(card)
        self._confirm_overlay.setGeometry(self.rect())

    def _show_center_confirm(
        self,
        message: str,
        action: Callable[[], None],
    ) -> None:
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

    def _confirm_review(self) -> None:
        """Confirm the mock review after centered confirmation."""
        print("Confirm review clicked")

    def resizeEvent(self, event) -> None:
        """Keep the centered confirmation overlay aligned with the page."""
        super().resizeEvent(event)
        if hasattr(self, "_confirm_overlay"):
            self._confirm_overlay.setGeometry(self.rect())
