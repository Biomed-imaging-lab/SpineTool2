"""Standalone demo of SpineTool2's real S3 status indicator.

Run from the repository root after installing the two GUI files:
    python scripts/s3_gui_preview.py

Only the S3 menu performs an actual operation (after confirmation). This
preview does not modify or start SpineTool2's project-analysis algorithms.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt5.QtWidgets import QApplication, QMainWindow, QStatusBar, QMessageBox
from application.widgets.qt_s3_sync import S3SyncController


class PreviewWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SpineTool2 — проверка индикатора S3")
        self.resize(800, 240)
        bar = QStatusBar(self)
        self.setStatusBar(bar)
        self.s3_controller = S3SyncController(self, bar)
        self.s3_controller.add_menu(self.menuBar())
        bar.showMessage("Для теста выберите S3 → Синхронизировать папку…")

    def closeEvent(self, event):
        if self.s3_controller.is_busy:
            QMessageBox.information(
                self, "S3", "Дождитесь завершения синхронизации."
            )
            event.ignore()
            return
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PreviewWindow()
    window.show()
    sys.exit(app.exec_())
