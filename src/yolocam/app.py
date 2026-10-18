"""Entry point: logging, Qt app, dark theme, main window."""

import logging
import sys
import threading
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from . import config
from .detector import warm_up
from .ui import MainWindow


def setup_logging() -> None:
    logs = config.APP_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("ts=%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s")
    handlers = [RotatingFileHandler(logs / "yolocam.log", maxBytes=1_000_000, backupCount=3)]
    if sys.stderr:  # None in a windowed (no console) build
        handlers.append(logging.StreamHandler())
    for h in handlers:
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=handlers)


def main() -> int:
    setup_logging()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    settings = config.load()
    window = MainWindow(settings)
    window.show()
    threading.Thread(target=warm_up, args=(config.MODELS_DIR / settings.model, settings.imgsz),
                     name="warm-up", daemon=True).start()
    window.refresh_cameras()
    code = app.exec()
    config.save(window.settings)
    return code
