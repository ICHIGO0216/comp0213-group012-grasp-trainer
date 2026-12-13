"""Launch Grasp Trainer with `python main.py`."""

import logging
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QMessageBox

from controller.app_controller import AppController
from model.app_model import AppModel
from view.main_window import MainWindow


# Keep the same database and log when launching from another folder.
FOLDER = Path(__file__).resolve().parent


def on_unhandled_error(kind, error, traceback):
    """Log the traceback and point the user to app.log."""
    logging.error("Unhandled error", exc_info=(kind, error, traceback))
    QMessageBox.critical(
        None, "Grasp Trainer",
        "An unexpected error occurred. The details are in app.log.")


if __name__ == "__main__":
    logging.basicConfig(filename=FOLDER / "app.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    sys.excepthook = on_unhandled_error
    app = QApplication(sys.argv)
    app.setStyleSheet("* { font-size: 14px; }")
    view = MainWindow()
    controller = AppController(AppModel(FOLDER / "grasp_app.db"), view)
    view.show()
    sys.exit(app.exec())
