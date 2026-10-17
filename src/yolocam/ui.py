"""Main window: live preview, Start/Stop, speech controls, FPS and latency."""

import logging
import time
from collections import Counter
from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from .camera import CaptureWorker, LatestFrame, OpenCVSource
from .config import MODELS_DIR, Settings
from .detector import load_detector
from .events import AnnouncementTracker
from .pipeline import FrameResult, InferenceWorker
from .speech import SpeechEngine

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    camera_status = Signal(str)  # emitted from the capture thread, delivered queued

    def __init__(self, settings: Settings, speech: SpeechEngine | None = None) -> None:
        super().__init__()
        self.settings = settings
        self.speech = speech or SpeechEngine(parent=self)
        self.speech.set_muted(settings.muted)
        self.tracker = AnnouncementTracker()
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
        self.describe_btn = QPushButton("Describe Scene")
        self.describe_btn.clicked.connect(self.describe_scene)
        self.mute_btn = QPushButton("Unmute" if settings.muted else "Mute")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setChecked(settings.muted)
        self.mute_btn.toggled.connect(self._on_mute_toggled)
        self.auto_box = QCheckBox("Announce new objects")
        self.auto_box.setChecked(settings.auto_announce)
        self.auto_box.toggled.connect(lambda on: setattr(self.settings, "auto_announce", on))

        side = QVBoxLayout()
        side.addWidget(self.start_btn)
        side.addWidget(self.describe_btn)
        side.addWidget(self.mute_btn)
        side.addWidget(self.auto_box)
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
        if not self.speech.available:
            self.statusBar().addWidget(QLabel("Speech unavailable"))
        self.camera_status.connect(lambda s: self.camera_label.setText(f"Camera {settings.camera_index}: {s}"))

    def _on_start_toggled(self, on: bool) -> None:
        self.start() if on else self.stop()

    def start(self) -> None:
        if self._worker:
            return
        frames = LatestFrame()
        self.tracker.reset()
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
        sentence = self.tracker.update(Counter(d.label for d in r.detections), time.monotonic())
        if sentence and self.settings.auto_announce:
            self.speech.say(sentence)

    def describe_scene(self) -> None:
        if not self._worker:
            self.speech.say("The camera is not running.", interrupt=True)
            return
        self.speech.say(self.tracker.describe_scene(time.monotonic()), interrupt=True)

    def _on_mute_toggled(self, muted: bool) -> None:
        self.settings.muted = muted
        self.speech.set_muted(muted)
        self.mute_btn.setText("Unmute" if muted else "Mute")

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
