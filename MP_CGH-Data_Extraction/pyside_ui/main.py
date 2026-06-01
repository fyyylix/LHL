"""Entry point for the PySide6 UI prototype."""

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ui.splash_screen import SplashScreen


def load_stylesheet(app: QApplication) -> None:
    """Load the QSS stylesheet if it exists."""
    style_path = Path(__file__).parent / "resources" / "styles.qss"
    if not style_path.exists():
        return

    app.setStyleSheet(style_path.read_text(encoding="utf-8"))


def main() -> None:
    """Start the application."""
    app = QApplication(sys.argv)
    load_stylesheet(app)

    splash_screen = SplashScreen()
    splash_screen.show()
    splash_screen.start()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
