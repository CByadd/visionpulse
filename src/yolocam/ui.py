"""Main window. Phase 2: live preview, Start/Stop, FPS and latency."""

import logging
from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .camera import CaptureWorker, LatestFrame, OpenCVSource
from .config import MODELS_DIR, Settings
from .detector import load_detector
from .pipeline import FrameResult, InferenceWorker

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    camera_status = Signal(str)  # emitted from the capture thread, delivered queued

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self._capture: CaptureWorker | None = None
        self._worker: InferenceWorker | None = None
        self.setWindowTitle("YoloCam")
        self.resize(1100, 680)

        self.preview = QLabel("Press Start", alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(320, 180)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview.setStyleSheet("background:#111; color:#888; font-size:18px;")
        self.start_btn = QPushButton("Start")
        self.start_btn.setCheckable(True)
        self.start_btn.toggled.connect(self._on_start_toggled)
        self.stats = QLabel("FPS –  ·  latency – ms  ·  objects 0")

        side = QVBoxLayout()
        side.addWidget(self.start_btn)
        side.addWidget(self.stats)
        side.addStretch()
        root = QHBoxLayout()
        root.addWidget(self.preview, 1)
        root.addLayout(side)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.camera_label = QLabel("Camera: idle")
        self.model_label = QLabel(f"Model: {settings.model}")
        self.statusBar().addWidget(self.camera_label)
        self.statusBar().addWidget(self.model_label)
        self.camera_status.connect(lambda s: self.camera_label.setText(f"Camera {settings.camera_index}: {s}"))

    def _on_start_toggled(self, on: bool) -> None:
        self.start() if on else self.stop()

    def start(self) -> None:
        if self._worker:
            return
        frames = LatestFrame()
        self._capture = CaptureWorker(OpenCVSource(self.settings.camera_index), frames, self.camera_status.emit)
        load = partial(load_detector, MODELS_DIR / self.settings.model, self.settings.imgsz)
        self._worker = InferenceWorker(frames, load, self.settings.confidence)
        self._worker.model_ready.connect(lambda: self.model_label.setText(f"Model: {self.settings.model} ready"))
        self._worker.result.connect(self._on_result)
        self._worker.error.connect(lambda msg: self.statusBar().showMessage(msg, 5000))
        self._worker.fatal.connect(self._on_fatal)
        self.model_label.setText(f"Model: loading {self.settings.model}…")
        self._capture.start()
        self._worker.start()
        self.start_btn.setText("Stop")

    def stop(self) -> None:
        if self._capture:
            self._capture.stop()
            self._capture = None
        if self._worker:
            self._worker.requestInterruption()
            self._worker.wait()
            self._worker = None
        self.start_btn.blockSignals(True)
        self.start_btn.setChecked(False)
        self.start_btn.blockSignals(False)
        self.start_btn.setText("Start")
        self.preview.setText("Stopped")

    def _on_fatal(self, msg: str) -> None:
        self.model_label.setText(msg)
        self.stop()

    def _on_result(self, r: FrameResult) -> None:
        if self.sender() is not self._worker:
            return  # late result from a worker we already stopped
        self.preview.setPixmap(
            QPixmap.fromImage(r.image).scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )
        self.stats.setText(f"FPS {r.fps:.1f}  ·  latency {r.latency_ms:.0f} ms  ·  objects {len(r.detections)}")
        self._worker.ack()

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
