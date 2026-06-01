"""Startup splash screen shown before the login page."""

from pathlib import Path

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRect, QTimer, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ui.login_page import LoginPage


class PaintedOpacityWidget(QWidget):
    """Widget base with directly painted opacity."""

    def __init__(self, parent: QWidget) -> None:
        """Initialize the opacity-aware paint widget."""
        super().__init__(parent)
        self._opacity = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def get_opacity(self) -> float:
        """Return the current painted opacity."""
        return self._opacity

    def set_opacity(self, opacity: float) -> None:
        """Set the current painted opacity and repaint."""
        self._opacity = max(0.0, min(1.0, opacity))
        self.update()

    opacity = Property(float, get_opacity, set_opacity)


class WaveShape(PaintedOpacityWidget):
    """Soft translucent wave shape used in the splash background."""

    def __init__(
        self,
        start_color: QColor,
        end_color: QColor,
        shape_style: str,
        parent: QWidget,
    ) -> None:
        """Initialize the painted wave shape."""
        super().__init__(parent)
        self._start_color = start_color
        self._end_color = end_color
        self._shape_style = shape_style

    def paintEvent(self, event) -> None:
        """Paint a smooth curved translucent wave."""
        super().paintEvent(event)

        painter = QPainter(self)
        if not painter.isActive():
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setOpacity(self._opacity)

        width = self.width()
        height = self.height()

        path = QPainterPath()
        if self._shape_style == "low":
            path.moveTo(0, height * 0.35)
            path.cubicTo(width * 0.28, height * 0.08, width * 0.58, height * 0.74, width, height * 0.28)
        elif self._shape_style == "right":
            path.moveTo(width * 0.08, height)
            path.cubicTo(width * 0.18, height * 0.28, width * 0.68, height * 0.02, width, height * 0.16)
        else:
            path.moveTo(0, height * 0.52)
            path.cubicTo(width * 0.35, height * 0.18, width * 0.62, height * 0.9, width, height * 0.36)

        path.lineTo(width, height)
        path.lineTo(0, height)
        path.closeSubpath()

        gradient = QLinearGradient(0, 0, width, height)
        gradient.setColorAt(0.0, self._start_color)
        gradient.setColorAt(1.0, self._end_color)

        painter.setBrush(gradient)
        painter.drawPath(path)


class FloatingShape(PaintedOpacityWidget):
    """Floating translucent rounded shape for the splash background."""

    def __init__(
        self,
        fill_color: QColor,
        border_color: QColor,
        radius: int,
        parent: QWidget,
    ) -> None:
        """Initialize the floating shape."""
        super().__init__(parent)
        self._fill_color = fill_color
        self._border_color = border_color
        self._radius = radius

    def paintEvent(self, event) -> None:
        """Paint a glass-like rounded shape."""
        super().paintEvent(event)

        painter = QPainter(self)
        if not painter.isActive():
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self._opacity)
        painter.setPen(self._border_color)
        painter.setBrush(self._fill_color)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), self._radius, self._radius)


class LogoMark(PaintedOpacityWidget):
    """AirVital logo image with directly painted opacity."""

    def __init__(self, pixmap: QPixmap, parent: QWidget) -> None:
        """Initialize the logo mark."""
        super().__init__(parent)
        self._source_pixmap = pixmap
        self._scaled_pixmap = pixmap
        self._display_size = 220

    def set_display_size(self, display_size: int) -> None:
        """Scale the logo uniformly for display."""
        self._display_size = display_size
        self._scaled_pixmap = self._source_pixmap.scaled(
            display_size,
            display_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.resize(self._scaled_pixmap.size())
        self.update()

    def pixmap_size(self):
        """Return the scaled logo pixmap size."""
        return self._scaled_pixmap.size()

    def paintEvent(self, event) -> None:
        """Paint only the logo without stretching the image."""
        super().paintEvent(event)

        painter = QPainter(self)
        if not painter.isActive():
            return

        painter.setOpacity(self._opacity)
        pixmap_size = self._scaled_pixmap.size()
        painter.drawPixmap(0, 0, pixmap_size.width(), pixmap_size.height(), self._scaled_pixmap)


class SplashScreen(QWidget):
    """Animated startup screen for the UI prototype."""

    def __init__(self) -> None:
        """Initialize the splash screen widgets and animation."""
        super().__init__()
        self.setWindowTitle("Starting")
        self.setObjectName("splashWindow")
        self.setMinimumSize(1160, 740)
        self.resize(1160, 740)

        self._login_page: LoginPage | None = None
        self._logo_pixmap = self._load_logo_pixmap()
        self._wordmark_pixmap = self._load_wordmark_pixmap()
        self._decor_widgets: list[QWidget] = []
        self._decor_final_rects: list[QRect] = []
        self._decor_animations: list[QPropertyAnimation] = []
        self._logo_mark: LogoMark
        self._wordmark_label: QLabel
        self._text_frame: QFrame
        self._text_opacity: QGraphicsOpacityEffect
        self._logo_fade_animation: QPropertyAnimation
        self._logo_move_animation: QPropertyAnimation
        self._text_fade_animation: QPropertyAnimation
        self._login_opacity: QGraphicsOpacityEffect | None = None
        self._login_fade_animation: QPropertyAnimation | None = None
        self._splash_fade_animations: list[QPropertyAnimation] = []

        self._build_ui()
        self._build_animations()

    def _build_ui(self) -> None:
        """Construct the splash screen layout."""
        self._build_background_layers()
        self._build_logo()
        self._build_text_block()
        self._position_widgets(center_logo=True)

    def _build_background_layers(self) -> None:
        """Create layered blue waves and floating rounded shapes."""
        wave_specs = [
            (QColor(0, 96, 170, 72), QColor(0, 174, 219, 30), "main"),
            (QColor(82, 187, 232, 54), QColor(0, 109, 192, 22), "low"),
            (QColor(10, 94, 168, 42), QColor(148, 222, 246, 20), "right"),
        ]

        for start_color, end_color, shape_style in wave_specs:
            self._add_decor_widget(WaveShape(start_color, end_color, shape_style, self))

        float_specs = [
            (QColor(131, 211, 242, 58), QColor(181, 232, 248, 90), 18),
            (QColor(39, 151, 219, 52), QColor(97, 188, 232, 82), 16),
            (QColor(0, 94, 170, 48), QColor(0, 112, 192, 76), 14),
            (QColor(131, 211, 242, 46), QColor(181, 232, 248, 70), 18),
            (QColor(39, 151, 219, 42), QColor(97, 188, 232, 64), 16),
        ]

        for fill_color, border_color, radius in float_specs:
            self._add_decor_widget(
                FloatingShape(fill_color, border_color, radius, self)
            )

    def _add_decor_widget(self, widget: QWidget) -> None:
        """Register a decorative widget with opacity control."""
        widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._decor_widgets.append(widget)

    def _build_logo(self) -> None:
        """Create the AirVital logo mark."""
        self._logo_mark = LogoMark(self._logo_pixmap, self)
        self._logo_mark.setObjectName("splashLogo")
        self._logo_mark.set_display_size(self._logo_display_size())

    def _build_text_block(self) -> None:
        """Create the AirVital splash text block."""
        self._text_frame = QFrame(self)
        self._text_frame.setObjectName("splashTextBlock")

        text_layout = QVBoxLayout(self._text_frame)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(0)

        self._wordmark_label = QLabel()
        self._wordmark_label.setObjectName("splashAirVitalWordmark")
        self._wordmark_label.setPixmap(self._scaled_wordmark_pixmap())
        self._wordmark_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )

        text_layout.addStretch(1)
        text_layout.addWidget(self._wordmark_label)
        text_layout.addStretch(1)

        self._text_opacity = QGraphicsOpacityEffect(self._text_frame)
        self._text_opacity.setOpacity(0.0)
        self._text_frame.setGraphicsEffect(self._text_opacity)

    def _load_logo_pixmap(self) -> QPixmap:
        """Load the AirVital logo image from the UI folder."""
        logo_path = Path(__file__).resolve().parents[1] / "airvital_logo.png"
        pixmap = QPixmap(str(logo_path))
        if pixmap.isNull():
            return QPixmap(220, 220)

        return pixmap

    def _load_wordmark_pixmap(self) -> QPixmap:
        """Load the AirVital wordmark image from the UI folder."""
        wordmark_path = Path(__file__).resolve().parents[1] / "airvital_wordmark.png"
        pixmap = QPixmap(str(wordmark_path))
        if pixmap.isNull():
            return QPixmap(420, 120)

        return pixmap

    def _set_logo_pixmap(self) -> None:
        """Scale the AirVital logo for the current window."""
        self._logo_mark.set_display_size(self._logo_display_size())

    def _wordmark_display_width(self) -> int:
        """Return the responsive wordmark width."""
        return max(300, min(450, int(self.width() * 0.38)))

    def _scaled_wordmark_pixmap(self) -> QPixmap:
        """Return the AirVital wordmark scaled for the current window."""
        return self._wordmark_pixmap.scaled(
            self._wordmark_display_width(),
            150,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def _build_animations(self) -> None:
        """Create the startup animation sequence."""
        self._logo_fade_animation = QPropertyAnimation(self._logo_mark, b"opacity")
        self._logo_fade_animation.setDuration(900)
        self._logo_fade_animation.setStartValue(0.0)
        self._logo_fade_animation.setEndValue(1.0)
        self._logo_fade_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._logo_fade_animation.finished.connect(self._move_logo_left)

        self._logo_move_animation = QPropertyAnimation(self._logo_mark, b"geometry")
        self._logo_move_animation.setDuration(850)
        self._logo_move_animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._logo_move_animation.finished.connect(self._fade_text_in)

        self._text_fade_animation = QPropertyAnimation(self._text_opacity, b"opacity")
        self._text_fade_animation.setDuration(850)
        self._text_fade_animation.setStartValue(0.0)
        self._text_fade_animation.setEndValue(1.0)
        self._text_fade_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._text_fade_animation.finished.connect(
            lambda: QTimer.singleShot(900, self._transition_to_login_page)
        )

    def start(self) -> None:
        """Start the splash animation."""
        self._position_widgets(center_logo=True)
        self._start_decor_animations()
        QTimer.singleShot(320, self._logo_fade_animation.start)

    def _start_decor_animations(self) -> None:
        """Start staggered background opacity and movement animations."""
        self._decor_animations.clear()

        for index, widget in enumerate(self._decor_widgets):
            final_rect = self._decor_final_rects[index]
            start_rect = final_rect.translated(0, 22 + (index % 3) * 8)
            widget.setGeometry(start_rect)

            opacity_animation = QPropertyAnimation(widget, b"opacity")
            opacity_animation.setDuration(1200 + index * 70)
            opacity_animation.setStartValue(0.0)
            opacity_animation.setEndValue(1.0)
            opacity_animation.setEasingCurve(QEasingCurve.Type.OutCubic)

            move_animation = QPropertyAnimation(widget, b"geometry")
            move_animation.setDuration(1500 + index * 90)
            move_animation.setStartValue(start_rect)
            move_animation.setEndValue(final_rect)
            move_animation.setEasingCurve(QEasingCurve.Type.OutCubic)

            self._decor_animations.extend([opacity_animation, move_animation])
            delay = index * 110
            QTimer.singleShot(delay, opacity_animation.start)
            QTimer.singleShot(delay, move_animation.start)

    def _move_logo_left(self) -> None:
        """Move the logo from the center to the left."""
        self._logo_move_animation.setStartValue(self._center_logo_rect())
        self._logo_move_animation.setEndValue(self._left_logo_rect())
        self._logo_move_animation.start()

    def _fade_text_in(self) -> None:
        """Fade in the secondary splash text."""
        self._position_widgets(center_logo=False)
        self._text_fade_animation.start()

    def _position_widgets(self, center_logo: bool) -> None:
        """Position the AirVital logo/text and background for the current window size."""
        self._set_logo_pixmap()
        self._position_background_layers()
        self._wordmark_label.setPixmap(self._scaled_wordmark_pixmap())
        self._logo_mark.setGeometry(
            self._center_logo_rect() if center_logo else self._left_logo_rect()
        )
        self._text_frame.setGeometry(self._text_rect())

        for widget in self._decor_widgets:
            widget.lower()

        self._logo_mark.raise_()
        self._text_frame.raise_()

    def _position_background_layers(self) -> None:
        """Position large waves and floating shapes away from the logo."""
        width = self.width()
        height = self.height()
        rects = [
            QRect(int(width * 0.56), int(height * 0.69), int(width * 0.55), int(height * 0.34)),
            QRect(int(width * -0.08), int(height * 0.82), int(width * 0.58), int(height * 0.22)),
            QRect(int(width * 0.78), int(height * 0.04), int(width * 0.28), int(height * 0.2)),
            QRect(int(width * 0.08), int(height * 0.12), 74, 74),
            QRect(int(width * 0.88), int(height * 0.34), 58, 58),
            QRect(int(width * 0.16), int(height * 0.78), 48, 48),
            QRect(int(width * 0.78), int(height * 0.18), 36, 36),
            QRect(int(width * 0.05), int(height * 0.58), 32, 32),
        ]
        self._decor_final_rects = rects

        for widget, rect in zip(self._decor_widgets, rects):
            widget.setGeometry(rect)

    def _logo_display_size(self) -> int:
        """Return the responsive uniform logo display limit."""
        return max(180, min(240, int(self.width() * 0.20)))

    def _logo_padding(self) -> int:
        """Return logo padding; kept at zero for a clean transparent mark."""
        return 0

    def _logo_container_size(self) -> tuple[int, int]:
        """Return the logo mark size."""
        pixmap_size = self._logo_mark.pixmap_size()
        padding = self._logo_padding()
        return pixmap_size.width() + padding * 2, pixmap_size.height() + padding * 2

    def _center_logo_rect(self) -> QRect:
        """Return the centered logo geometry."""
        logo_width, logo_height = self._logo_container_size()
        return QRect(
            (self.width() - logo_width) // 2,
            (self.height() - logo_height) // 2,
            logo_width,
            logo_height,
        )

    def _left_logo_rect(self) -> QRect:
        """Return the final logo geometry within a centered group."""
        pixmap_size = self._logo_mark.pixmap_size()
        logo_width, logo_height = self._logo_container_size()
        gap = 14
        text_width = self._wordmark_display_width()
        group_width = pixmap_size.width() + gap + text_width
        group_height = max(logo_height, self._text_height())
        group_left = (self.width() - group_width) // 2
        group_top = (self.height() - group_height) // 2
        left = group_left
        top = group_top + (group_height - logo_height) // 2
        return QRect(left, top, logo_width, logo_height)

    def _text_rect(self) -> QRect:
        """Return the final text block geometry."""
        logo_rect = self._left_logo_rect()
        pixmap_size = self._logo_mark.pixmap_size()
        text_height = self._text_height()
        group_height = max(pixmap_size.height(), text_height)
        group_top = (self.height() - group_height) // 2
        text_left = logo_rect.left() + pixmap_size.width() + 14
        text_top = group_top + (group_height - text_height) // 2
        return QRect(text_left, text_top, self._wordmark_display_width(), text_height)

    def _text_height(self) -> int:
        """Return the fixed text block height used for group centering."""
        return 150

    def _transition_to_login_page(self) -> None:
        """Crossfade from branding lockup to the login card."""
        self.setWindowTitle("Login")

        self._login_page = LoginPage(self)
        self._login_page.setGeometry(self.rect())

        self._login_opacity = QGraphicsOpacityEffect(self._login_page)
        self._login_opacity.setOpacity(0.0)
        self._login_page.setGraphicsEffect(self._login_opacity)
        self._login_page.show()
        self._login_page.raise_()

        self._splash_fade_animations = []
        splash_items: list[object] = [self._logo_mark, self._text_opacity]

        for item in splash_items:
            animation = QPropertyAnimation(item, b"opacity")
            animation.setDuration(620)
            animation.setStartValue(1.0)
            animation.setEndValue(0.0)
            animation.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._splash_fade_animations.append(animation)
            animation.start()

        self._login_fade_animation = QPropertyAnimation(self._login_opacity, b"opacity")
        self._login_fade_animation.setDuration(760)
        self._login_fade_animation.setStartValue(0.0)
        self._login_fade_animation.setEndValue(1.0)
        self._login_fade_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._login_fade_animation.finished.connect(self._finish_login_transition)
        QTimer.singleShot(120, self._login_fade_animation.start)

    def _finish_login_transition(self) -> None:
        """Hide branding widgets after the login crossfade finishes."""
        self._logo_mark.hide()
        self._text_frame.hide()

    def resizeEvent(self, event) -> None:
        """Keep splash content aligned when the window is resized."""
        super().resizeEvent(event)
        if hasattr(self, "_logo_mark") and hasattr(self, "_text_opacity"):
            if self._login_page is not None:
                self._login_page.setGeometry(self.rect())
                return

            is_centered = self._text_opacity.opacity() == 0.0
            self._position_widgets(center_logo=is_centered)
