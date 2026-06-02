"""Main application window with sidebar navigation and stacked pages."""

from math import cos, pi, sin
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ui.pages.reports_page import ReportsPage
from ui.pages.review_page import ReviewPage
from ui.pages.settings_page import SettingsPage
from ui.pages.upload_page import UploadPage
from ui.pages.utilities_page import UtilitiesPage


class MainWindow(QMainWindow):
    """Main window with sidebar navigation and content pages."""

    def __init__(self) -> None:
        """Initialize the main window and its layout."""
        super().__init__()
        self.setWindowTitle("PDF Review Workspace")
        self.setMinimumSize(1160, 740)

        self._stacked_widget: QStackedWidget
        self._sidebar: QFrame
        self._content_frame: QFrame
        self._brand_button: QToolButton
        self._brand_title_label: QLabel
        self._brand_subtitle_label: QLabel
        self._logout_button: QToolButton
        self._nav_buttons: dict[str, QToolButton] = {}
        self._is_sidebar_expanded = False
        self._logout_overlay: QFrame | None = None
        self._logout_login_page: QWidget | None = None
        self._logout_decor_widgets: list[QFrame] = []
        self._logout_animations: list[QPropertyAnimation] = []
        self._page_transition_animations: list[QPropertyAnimation] = []
        self._page_transition_overlay: QLabel | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        """Build the main two-column application layout."""
        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._stacked_widget = self._build_pages()

        self._content_frame = QFrame()
        self._content_frame.setObjectName("contentArea")
        content_layout = QVBoxLayout(self._content_frame)
        content_layout.setContentsMargins(28, 28, 28, 28)
        content_layout.setSpacing(0)
        content_layout.addWidget(self._stacked_widget)

        main_layout.addWidget(self._build_sidebar())
        main_layout.addWidget(self._content_frame, 1)

        self.setCentralWidget(central_widget)
        self._apply_sidebar_state()
        self._set_active_page("upload")

    def _build_sidebar(self) -> QFrame:
        """Create the left navigation sidebar."""
        self._sidebar = QFrame()
        self._sidebar.setObjectName("sidebar")
        self._sidebar.setFixedWidth(248)

        layout = QVBoxLayout(self._sidebar)
        layout.setContentsMargins(18, 22, 18, 22)
        layout.setSpacing(10)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)

        self._brand_button = QToolButton()
        self._brand_button.setObjectName("brandBadge")
        self._brand_button.setIcon(self._load_brand_icon())
        self._brand_button.setIconSize(QSize(40, 38))
        self._brand_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._brand_button.setToolTip("Collapse sidebar")
        self._brand_button.setFixedSize(48, 44)
        self._brand_button.clicked.connect(self._toggle_sidebar)

        brand_text = QVBoxLayout()
        brand_text.setSpacing(1)

        self._brand_title_label = QLabel("AirVital")
        self._brand_title_label.setObjectName("sidebarTitle")

        self._brand_subtitle_label = QLabel("PDF review workspace")
        self._brand_subtitle_label.setObjectName("sidebarSubtitle")

        brand_text.addWidget(self._brand_title_label)
        brand_text.addWidget(self._brand_subtitle_label)

        brand_row.addWidget(self._brand_button)
        brand_row.addLayout(brand_text)
        layout.addLayout(brand_row)
        layout.addSpacing(18)

        layout.addWidget(
            self._create_nav_button(
                "Upload",
                "upload",
                self._make_nav_icon("upload"),
            )
        )
        layout.addWidget(
            self._create_nav_button(
                "Review Crops",
                "review",
                self._make_nav_icon("review"),
            )
        )
        layout.addWidget(
            self._create_nav_button(
                "Generated Reports",
                "reports",
                self._make_nav_icon("reports"),
            )
        )
        layout.addWidget(
            self._create_nav_button(
                "Utilities",
                "utilities",
                self._make_nav_icon("utilities"),
            )
        )

        layout.addStretch(1)

        separator = QFrame()
        separator.setObjectName("sidebarSeparator")
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(separator)

        layout.addWidget(
            self._create_nav_button(
                "Settings",
                "settings",
                self._make_nav_icon("settings"),
            )
        )
        layout.addWidget(self._create_logout_button())

        return self._sidebar

    def _load_brand_icon(self) -> QIcon:
        """Load the AirVital logo icon for the sidebar toggle."""
        logo_path = Path(__file__).resolve().parents[1] / "airvital_logo.png"
        return QIcon(str(logo_path))

    def _make_nav_icon(self, icon_name: str) -> QIcon:
        """Create a modern two-state line icon for the sidebar."""
        icon = QIcon()
        normal_color = QColor("#7c6270") if icon_name == "logout" else QColor("#5d718c")
        active_color = QColor("#b4232c") if icon_name == "logout" else QColor("#1766c2")

        icon.addPixmap(
            self._draw_nav_icon(icon_name, normal_color),
            QIcon.Mode.Normal,
            QIcon.State.Off,
        )
        icon.addPixmap(
            self._draw_nav_icon(icon_name, active_color),
            QIcon.Mode.Normal,
            QIcon.State.On,
        )
        icon.addPixmap(
            self._draw_nav_icon(icon_name, active_color),
            QIcon.Mode.Active,
            QIcon.State.Off,
        )
        return icon

    def _draw_nav_icon(self, icon_name: str, color: QColor) -> QPixmap:
        """Draw one antialiased sidebar icon pixmap."""
        pixmap = QPixmap(48, 48)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(color, 3.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if icon_name == "upload":
            self._draw_upload_icon(painter)
        elif icon_name == "review":
            self._draw_review_icon(painter, color)
        elif icon_name == "reports":
            self._draw_reports_icon(painter, color)
        elif icon_name == "utilities":
            self._draw_utilities_icon(painter, color)
        elif icon_name == "settings":
            self._draw_settings_icon(painter)
        else:
            self._draw_logout_icon(painter)

        painter.end()
        return pixmap

    def _draw_upload_icon(self, painter: QPainter) -> None:
        """Draw the upload navigation icon."""
        painter.drawRoundedRect(QRectF(11, 29, 26, 9), 4, 4)
        painter.drawLine(QPointF(24, 27), QPointF(24, 12))
        painter.drawLine(QPointF(24, 12), QPointF(17, 19))
        painter.drawLine(QPointF(24, 12), QPointF(31, 19))
        painter.drawLine(QPointF(15, 32), QPointF(15, 29))
        painter.drawLine(QPointF(33, 32), QPointF(33, 29))

    def _draw_review_icon(self, painter: QPainter, color: QColor) -> None:
        """Draw the review navigation icon (magnifier over a checkmark)."""
        painter.drawEllipse(QPointF(21, 21), 9, 9)
        painter.drawLine(QPointF(28, 28), QPointF(37, 37))
        painter.drawLine(QPointF(17, 21), QPointF(20, 24))
        painter.drawLine(QPointF(20, 24), QPointF(26, 17))

    def _draw_reports_icon(self, painter: QPainter, color: QColor) -> None:
        """Draw the reports navigation icon."""
        painter.drawRoundedRect(QRectF(13, 9, 22, 30), 5, 5)
        painter.drawLine(QPointF(19, 17), QPointF(29, 17))
        painter.drawLine(QPointF(19, 23), QPointF(27, 23))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(QRectF(18, 31, 3.6, 4.5), 1.4, 1.4)
        painter.drawRoundedRect(QRectF(24, 27, 3.6, 8.5), 1.4, 1.4)
        painter.drawRoundedRect(QRectF(30, 24, 3.6, 11.5), 1.4, 1.4)

    def _draw_utilities_icon(self, painter: QPainter, color: QColor) -> None:
        """Draw the utilities navigation icon."""
        painter.drawLine(QPointF(12, 16), QPointF(36, 16))
        painter.drawLine(QPointF(12, 24), QPointF(36, 24))
        painter.drawLine(QPointF(12, 32), QPointF(36, 32))

        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(20, 16), 4, 4)
        painter.drawEllipse(QPointF(30, 24), 4, 4)
        painter.drawEllipse(QPointF(17, 32), 4, 4)

        painter.setBrush(color)
        painter.drawEllipse(QPointF(20, 16), 2, 2)
        painter.drawEllipse(QPointF(30, 24), 2, 2)
        painter.drawEllipse(QPointF(17, 32), 2, 2)

    def _draw_settings_icon(self, painter: QPainter) -> None:
        """Draw the settings navigation icon."""
        center = QPointF(24, 24)
        painter.drawEllipse(center, 6.4, 6.4)
        painter.drawEllipse(center, 12.5, 12.5)

        for tick_index in range(8):
            angle = tick_index * pi / 4
            inner = QPointF(24 + cos(angle) * 16, 24 + sin(angle) * 16)
            outer = QPointF(24 + cos(angle) * 19, 24 + sin(angle) * 19)
            painter.drawLine(inner, outer)

    def _draw_logout_icon(self, painter: QPainter) -> None:
        """Draw the logout navigation icon."""
        painter.drawRoundedRect(QRectF(11, 10, 15, 28), 4, 4)
        painter.drawLine(QPointF(28, 24), QPointF(38, 24))
        painter.drawLine(QPointF(33, 18), QPointF(39, 24))
        painter.drawLine(QPointF(33, 30), QPointF(39, 24))
        painter.drawLine(QPointF(20, 24), QPointF(20.1, 24))

    def _create_nav_button(self, label: str, key: str, icon) -> QToolButton:
        """Create a sidebar button and connect it to a page."""
        button = QToolButton()
        button.setObjectName("navButton")
        button.setCheckable(True)
        button.setText(label)
        button.setToolTip(label)
        button.setIcon(icon)
        button.setIconSize(QSize(20, 20))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setMinimumHeight(44)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.clicked.connect(lambda checked: self._set_active_page(key))

        self._nav_buttons[key] = button
        return button

    def _create_logout_button(self) -> QToolButton:
        """Create the logout sidebar button."""
        self._logout_button = QToolButton()
        self._logout_button.setObjectName("logoutButton")
        self._logout_button.setText("Logout")
        self._logout_button.setToolTip("Logout")
        self._logout_button.setIcon(self._make_nav_icon("logout"))
        self._logout_button.setIconSize(QSize(20, 20))
        self._logout_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._logout_button.setMinimumHeight(44)
        self._logout_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self._logout_button.clicked.connect(self._confirm_logout)
        return self._logout_button

    def _build_pages(self) -> QStackedWidget:
        """Create the stacked content pages."""
        stacked_widget = QStackedWidget()
        self._upload_page = UploadPage()
        self._review_page = ReviewPage()
        self._upload_page.review_requested.connect(self._open_review)
        self._review_page.case_finalized.connect(self._upload_page.apply_finalized_case)
        stacked_widget.addWidget(self._upload_page)   # 0
        stacked_widget.addWidget(ReportsPage())       # 1
        stacked_widget.addWidget(UtilitiesPage())     # 2
        stacked_widget.addWidget(SettingsPage())      # 3
        stacked_widget.addWidget(self._review_page)   # 4
        return stacked_widget

    def _open_review(self, cases: list) -> None:
        """Receive cases needing review from the upload page and switch to Review."""
        self._review_page.set_cases(cases)
        self._set_active_page("review")

    def _confirm_logout(self) -> None:
        """Ask for confirmation before logging out."""
        if self._logout_overlay is not None and self._logout_overlay.isVisible():
            return

        response = QMessageBox.question(
            self,
            "Confirm Logout",
            "Are you sure you want to log out?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if response == QMessageBox.StandardButton.Yes:
            self._start_logout_transition()

    def _start_logout_transition(self) -> None:
        """Animate from the main workspace back to the login card."""
        if self._logout_overlay is not None and self._logout_overlay.isVisible():
            return

        self._stop_page_transition()
        self.setWindowTitle("Login")
        self._logout_button.setEnabled(False)
        self._clear_nav_checks()
        self._build_logout_overlay()
        self._position_logout_overlay()

        overlay_effect = QGraphicsOpacityEffect(self._logout_overlay)
        overlay_effect.setOpacity(0.0)
        self._logout_overlay.setGraphicsEffect(overlay_effect)

        login_effect = QGraphicsOpacityEffect(self._logout_login_page)
        login_effect.setOpacity(0.0)
        self._logout_login_page.setGraphicsEffect(login_effect)

        self._logout_overlay.show()
        self._logout_overlay.raise_()

        self._logout_animations = []
        self._fade_widget(self._sidebar, 1.0, 0.0, 360)
        self._fade_widget(self._content_frame, 1.0, 0.0, 360)
        self._fade_effect(overlay_effect, 0.0, 1.0, 520)

        for index, decor_widget in enumerate(self._logout_decor_widgets):
            decor_effect = QGraphicsOpacityEffect(decor_widget)
            decor_effect.setOpacity(0.0)
            decor_widget.setGraphicsEffect(decor_effect)
            QTimer.singleShot(
                80 + index * 80,
                lambda effect=decor_effect: self._fade_effect(effect, 0.0, 1.0, 620),
            )

        final_rect = self._logout_overlay.rect()
        start_rect = final_rect.translated(0, 18)
        self._logout_login_page.setGeometry(start_rect)
        QTimer.singleShot(
            170,
            lambda: self._fade_effect(login_effect, 0.0, 1.0, 560),
        )
        QTimer.singleShot(
            170,
            lambda: self._animate_login_card(start_rect, final_rect),
        )

    def _clear_nav_checks(self) -> None:
        """Clear selected nav state for logout transition."""
        for button in self._nav_buttons.values():
            button.setChecked(False)

    def _build_logout_overlay(self) -> None:
        """Create a full-window login overlay for logout."""
        if self._logout_overlay is not None:
            self._logout_overlay.deleteLater()

        from ui.login_page import LoginPage

        self._logout_overlay = QFrame(self.centralWidget())
        self._logout_overlay.setObjectName("logoutOverlay")
        self._logout_overlay.hide()

        self._logout_decor_widgets = []
        decor_specs = [
            ("logoutDecorLight", 92, 92),
            ("logoutDecorMedium", 56, 56),
            ("logoutDecorDeep", 42, 42),
            ("logoutDecorLight", 36, 36),
        ]

        for object_name, width, height in decor_specs:
            decor_widget = QFrame(self._logout_overlay)
            decor_widget.setObjectName(object_name)
            decor_widget.resize(width, height)
            decor_widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self._logout_decor_widgets.append(decor_widget)

        self._logout_login_page = LoginPage(self._logout_overlay)
        self._logout_login_page.show()

    def _position_logout_overlay(self) -> None:
        """Position the logout overlay and its decorative shapes."""
        if self._logout_overlay is None:
            return

        root_rect = self.centralWidget().rect()
        self._logout_overlay.setGeometry(root_rect)

        if self._logout_login_page is not None:
            self._logout_login_page.setGeometry(self._logout_overlay.rect())

        width = root_rect.width()
        height = root_rect.height()
        decor_rects = [
            QRect(int(width * 0.08), int(height * 0.15), 92, 92),
            QRect(int(width * 0.84), int(height * 0.18), 56, 56),
            QRect(int(width * 0.77), int(height * 0.76), 42, 42),
            QRect(int(width * 0.18), int(height * 0.78), 36, 36),
        ]

        for decor_widget, rect in zip(self._logout_decor_widgets, decor_rects):
            decor_widget.setGeometry(rect)
            decor_widget.raise_()

        if self._logout_login_page is not None:
            self._logout_login_page.raise_()

    def _fade_widget(
        self,
        widget: QWidget,
        start_value: float,
        end_value: float,
        duration: int,
    ) -> None:
        """Fade a widget with a retained opacity animation."""
        effect = QGraphicsOpacityEffect(widget)
        effect.setOpacity(start_value)
        widget.setGraphicsEffect(effect)
        self._fade_effect(effect, start_value, end_value, duration)

    def _fade_effect(
        self,
        effect: QGraphicsOpacityEffect,
        start_value: float,
        end_value: float,
        duration: int,
    ) -> None:
        """Fade an existing opacity effect."""
        animation = QPropertyAnimation(effect, b"opacity")
        animation.setDuration(duration)
        animation.setStartValue(start_value)
        animation.setEndValue(end_value)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._logout_animations.append(animation)
        animation.start()

    def _animate_login_card(self, start_rect: QRect, final_rect: QRect) -> None:
        """Slide the login page gently into place."""
        if self._logout_login_page is None:
            return

        animation = QPropertyAnimation(self._logout_login_page, b"geometry")
        animation.setDuration(560)
        animation.setStartValue(start_rect)
        animation.setEndValue(final_rect)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._logout_animations.append(animation)
        animation.start()

    def _set_active_page(self, page_key: str) -> None:
        """Switch pages and update the active sidebar state."""
        page_map = {
            "upload": 0,
            "reports": 1,
            "utilities": 2,
            "settings": 3,
            "review": 4,
        }
        target_key = page_key if page_key in page_map else "upload"
        target_index = page_map[target_key]
        self._set_checked_nav_button(target_key)

        if target_index == self._stacked_widget.currentIndex():
            return

        self._animate_page_transition(target_index)

    def _set_checked_nav_button(self, active_key: str) -> None:
        """Update the checked state for sidebar navigation buttons."""
        for key, button in self._nav_buttons.items():
            button.setChecked(key == active_key)

    def _animate_page_transition(self, target_index: int) -> None:
        """Crossfade a snapshot over the newly selected stacked page."""
        self._stop_page_transition()
        self._set_sidebar_actions_enabled(False)

        current_index = self._stacked_widget.currentIndex()
        overlay = QLabel(self._content_frame)
        overlay.setPixmap(self._content_frame.grab())
        overlay.setGeometry(self._content_frame.rect())
        overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        overlay.show()
        overlay.raise_()
        self._page_transition_overlay = overlay

        self._stacked_widget.setCurrentIndex(target_index)

        overlay_effect = QGraphicsOpacityEffect(overlay)
        overlay_effect.setOpacity(1.0)
        overlay.setGraphicsEffect(overlay_effect)

        direction = -1 if target_index > current_index else 1
        fade = QPropertyAnimation(overlay_effect, b"opacity", self)
        fade.setDuration(240)
        fade.setStartValue(1.0)
        fade.setEndValue(0.0)
        fade.setEasingCurve(QEasingCurve.Type.OutCubic)

        slide = QPropertyAnimation(overlay, b"pos", self)
        slide.setDuration(240)
        slide.setStartValue(QPoint(0, 0))
        slide.setEndValue(QPoint(0, direction * 8))
        slide.setEasingCurve(QEasingCurve.Type.OutCubic)

        fade.finished.connect(self._finish_page_transition)

        self._page_transition_animations = [fade, slide]
        fade.start()
        slide.start()

    def _finish_page_transition(self) -> None:
        """Clean up after a content transition animation."""
        if self._page_transition_overlay is not None:
            self._page_transition_overlay.deleteLater()
            self._page_transition_overlay = None
        self._page_transition_animations = []
        self._set_sidebar_actions_enabled(True)

    def _stop_page_transition(self) -> None:
        """Stop any running page transition and restore interaction."""
        for animation in self._page_transition_animations:
            animation.stop()
        self._page_transition_animations = []
        if self._page_transition_overlay is not None:
            self._page_transition_overlay.deleteLater()
            self._page_transition_overlay = None
        if hasattr(self, "_content_frame"):
            self._content_frame.setGraphicsEffect(None)
        if hasattr(self, "_nav_buttons") and hasattr(self, "_logout_button"):
            self._set_sidebar_actions_enabled(True)

    def _set_sidebar_actions_enabled(self, is_enabled: bool) -> None:
        """Enable or disable sidebar buttons during transitions."""
        for button in self._nav_buttons.values():
            button.setEnabled(is_enabled)
        self._logout_button.setEnabled(is_enabled)

    def _toggle_sidebar(self) -> None:
        """Expand or collapse the sidebar when the AirVital badge is clicked."""
        self._is_sidebar_expanded = not self._is_sidebar_expanded
        self._apply_sidebar_state()

    def _apply_sidebar_state(self) -> None:
        """Apply the sidebar width and nav button display mode."""
        is_expanded = self._is_sidebar_expanded
        self._sidebar.setFixedWidth(248 if is_expanded else 84)
        self._brand_title_label.setVisible(is_expanded)
        self._brand_subtitle_label.setVisible(is_expanded)
        self._brand_button.setToolTip(
            "Collapse sidebar" if is_expanded else "Expand sidebar"
        )

        button_style = (
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            if is_expanded
            else Qt.ToolButtonStyle.ToolButtonIconOnly
        )

        sidebar_buttons = [*self._nav_buttons.values(), self._logout_button]
        for button in sidebar_buttons:
            button.setToolButtonStyle(button_style)
            button.setIconSize(QSize(20, 20) if is_expanded else QSize(24, 24))

        self._brand_button.setIconSize(QSize(40, 38))

    def resizeEvent(self, event) -> None:
        """Keep the logout overlay aligned with the window."""
        super().resizeEvent(event)
        self._position_logout_overlay()
