"""Login page widget for the UI prototype."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.main_window import MainWindow


class LoginPage(QWidget):
    """Centered login form with mock sign-in behavior."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the login page UI."""
        super().__init__(parent)
        self.setWindowTitle("Login")
        self.setObjectName("loginWindow")
        self.setMinimumSize(1160, 740)
        self.resize(1160, 740)
        self._main_window: MainWindow | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        """Construct the login form layout."""
        root_layout = QVBoxLayout(self)
        root_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root_layout.setContentsMargins(32, 32, 32, 32)

        auth_card = QFrame()
        auth_card.setObjectName("authCard")
        auth_card.setFixedWidth(390)

        card_layout = QVBoxLayout(auth_card)
        card_layout.setContentsMargins(32, 30, 32, 30)
        card_layout.setSpacing(14)

        logo_label = QLabel()
        logo_label.setObjectName("authLogo")
        logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_label.setFixedSize(116, 104)
        logo_label.setPixmap(self._load_logo_pixmap())

        title_label = QLabel("Login")
        title_label.setObjectName("authTitle")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle_label = QLabel("PDF review workspace")
        subtitle_label.setObjectName("authSubtitle")
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        username_input = QLineEdit()
        username_input.setPlaceholderText("Username")
        username_input.setMinimumHeight(42)

        password_input = QLineEdit()
        password_input.setPlaceholderText("Password")
        password_input.setEchoMode(QLineEdit.EchoMode.Password)
        password_input.setMinimumHeight(42)

        login_button = QPushButton("Login")
        login_button.setMinimumHeight(42)
        login_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        login_button.clicked.connect(self._open_main_window)

        card_layout.addWidget(logo_label, alignment=Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(title_label)
        card_layout.addWidget(subtitle_label)
        card_layout.addSpacing(8)
        card_layout.addWidget(username_input)
        card_layout.addWidget(password_input)
        card_layout.addSpacing(4)
        card_layout.addWidget(login_button)

        root_layout.addWidget(auth_card)

    def _open_main_window(self) -> None:
        """Open the main window without validation logic."""
        self._main_window = MainWindow()
        self._main_window.show()
        self.window().close()

    def _load_logo_pixmap(self) -> QPixmap:
        """Load the AirVital logo image for the login card."""
        logo_path = Path(__file__).resolve().parents[1] / "airvital_logo.png"
        pixmap = QPixmap(str(logo_path))
        if pixmap.isNull():
            return QPixmap(116, 104)

        return pixmap.scaled(
            116,
            104,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
