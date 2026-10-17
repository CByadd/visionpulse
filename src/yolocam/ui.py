"""Main window: live preview plus source, detection, speech and history controls."""

import io
import logging
import threading
import time
from collections import Counter
from functools import partial
from pathlib import Path

import segno
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .camera import CaptureWorker, LatestFrame, OpenCVSource, probe_cameras
from .config import CERT_DIR, HISTORY_PATH, IMG_SIZES, MODELS_DIR, PHONE_PORT, Settings
from .detector import list_models, load_detector
from .events import AnnouncementTracker
from .history import History
from .phone import PhoneServer, PhoneSource
from .pipeline import FrameResult, InferenceWorker
from .speech import SpeechEngine

log = logging.getLogger(__name__)

_CAMERA_TEXT = {
    "connecting": "connecting…",
    "connected": "connected",
    "reconnecting": "lost, reconnecting…",
    "unavailable": "not found, retrying…",
    "stopped": "stopped",
}


PHONE_ITEM = "Phone (Wi-Fi)"


def _slider(lo: int, hi: int, value: int) -> QSlider:
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    return s


class MainWindow(QMainWindow):
    camera_status = Signal(object, str)  # (source, status), emitted from the capture thread
    cameras_found = Signal(list)  # emitted from the probe thread
    phone_status = Signal(str)  # emitted from the phone server thread

    def __init__(self, settings: Settings, speech: SpeechEngine | None = None,
                 history_path: Path = HISTORY_PATH) -> None:
        super().__init__()
        self.settings = settings
        self.speech = speech or SpeechEngine(parent=self)
        self.speech.set_muted(settings.muted)
        self.speech.set_volume(settings.volume)
        self.speech.set_rate(settings.rate)
        self.tracker = AnnouncementTracker()
        self._history_path = history_path
        self._history: History | None = None
        self._session: int | None = None
        self._fps_sum, self._fps_n = 0.0, 0
        self._capture: CaptureWorker | None = None
        self._worker: InferenceWorker | None = None
        self._phone: PhoneServer | None = None
        self.setWindowTitle("YoloCam")
        self.resize(1200, 720)

        self.preview = QLabel("Press Start", alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(320, 180)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview.setStyleSheet("background:#111; color:#888; font-size:18px; border-radius:6px;")

        self.start_btn = QPushButton("Start")
        self.start_btn.setCheckable(True)
        self.start_btn.setMinimumHeight(40)
        self.start_btn.toggled.connect(lambda on: self.start() if on else self.stop())

        # Source
        self.camera_combo = QComboBox()
        self.camera_combo.addItem(f"Camera {settings.camera_index}", settings.camera_index)
        self.camera_combo.addItem(PHONE_ITEM, "phone")
        if settings.source == "phone":
            self.camera_combo.setCurrentIndex(1)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_cameras)
        cam_row = QHBoxLayout()
        cam_row.addWidget(self.camera_combo, 1)
        cam_row.addWidget(self.refresh_btn)
        source_box = QGroupBox("Source")
        source_box.setLayout(cam_row)

        # Detection
        self.model_combo = QComboBox()
        self.model_combo.addItems(sorted(set(list_models(MODELS_DIR)) | {settings.model}))
        self.model_combo.setCurrentText(settings.model)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        self.size_combo = QComboBox()
        for size in IMG_SIZES:
            self.size_combo.addItem(str(size), size)
        self.size_combo.setCurrentText(str(settings.imgsz))
        self.size_combo.currentIndexChanged.connect(self._on_size_changed)
        self.conf_slider = _slider(5, 95, round(settings.confidence * 100))
        self.conf_label = QLabel(f"{settings.confidence:.2f}")
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        conf_row = QHBoxLayout()
        conf_row.addWidget(self.conf_slider, 1)
        conf_row.addWidget(self.conf_label)
        det_form = QFormLayout()
        det_form.addRow("Model", self.model_combo)
        det_form.addRow("Input size", self.size_combo)
        det_form.addRow("Confidence", conf_row)
        det_box = QGroupBox("Detection")
        det_box.setLayout(det_form)

        # Speech
        self.describe_btn = QPushButton("Describe Scene")
        self.describe_btn.clicked.connect(self.describe_scene)
        self.mute_btn = QPushButton("Unmute" if settings.muted else "Mute")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setChecked(settings.muted)
        self.mute_btn.toggled.connect(self._on_mute_toggled)
        self.auto_box = QCheckBox("Announce new objects")
        self.auto_box.setChecked(settings.auto_announce)
        self.auto_box.toggled.connect(lambda on: setattr(self.settings, "auto_announce", on))
        self.volume_slider = _slider(0, 100, round(settings.volume * 100))
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        self.rate_slider = _slider(-10, 10, round(settings.rate * 10))
        self.rate_slider.valueChanged.connect(self._on_rate_changed)
        speech_btns = QHBoxLayout()
        speech_btns.addWidget(self.describe_btn)
        speech_btns.addWidget(self.mute_btn)
        speech_form = QFormLayout()
        speech_form.addRow(speech_btns)
        speech_form.addRow(self.auto_box)
        speech_form.addRow("Volume", self.volume_slider)
        speech_form.addRow("Rate", self.rate_slider)
        if not self.speech.available:
            speech_form.addRow(QLabel("Speech engine unavailable"))
        speech_box = QGroupBox("Speech")
        speech_box.setLayout(speech_form)

        # History
        self.history_box = QCheckBox("Keep announcement history")
        self.history_box.setChecked(settings.history_enabled)
        self.history_box.toggled.connect(self._on_history_toggled)
        self.clear_btn = QPushButton("Clear history")
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        self.history_label = QLabel()
        hist_layout = QVBoxLayout()
        hist_layout.addWidget(self.history_box)
        hist_layout.addWidget(self.history_label)
        hist_layout.addWidget(self.clear_btn)
        hist_group = QGroupBox("History (stored only on this PC)")
        hist_group.setLayout(hist_layout)

        # Phone pairing, shown while Phone is the source
        self.qr_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.phone_url = QLabel()
        self.phone_url.setWordWrap(True)
        self.phone_url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.phone_fp = QLabel()
        self.phone_fp.setWordWrap(True)
        self.phone_fp.setStyleSheet("color:#999; font-size:10px;")
        self.phone_state = QLabel()
        phone_layout = QVBoxLayout()
        for w in (self.qr_label, self.phone_url, self.phone_state, self.phone_fp):
            phone_layout.addWidget(w)
        self.phone_box = QGroupBox("Phone camera (same Wi-Fi)")
        self.phone_box.setLayout(phone_layout)
        self.phone_box.hide()

        self.objects_label = QLabel("Objects: none")
        self.objects_label.setWordWrap(True)

        side = QVBoxLayout()
        for w in (self.start_btn, source_box, self.phone_box, det_box, speech_box, hist_group, self.objects_label):
            side.addWidget(w)
        side.addStretch()
        side_panel = QWidget()
        side_panel.setLayout(side)
        side_panel.setFixedWidth(320)
        root = QHBoxLayout()
        root.addWidget(self.preview, 1)
        root.addWidget(side_panel)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.camera_label = QLabel("Camera: idle")
        self.model_label = QLabel(f"Model: {settings.model}")
        self.perf_label = QLabel("FPS –  ·  latency – ms")
        for w in (self.camera_label, self.model_label):
            self.statusBar().addWidget(w)
        self.statusBar().addPermanentWidget(self.perf_label)

        self.camera_status.connect(self._on_camera_status)
        self.cameras_found.connect(self._on_cameras_found)
        self.phone_status.connect(self._on_phone_status)
        self._apply_source()
        if settings.history_enabled:
            self._open_history()
        self._update_history_label()

    # ---- run control -------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._worker is not None

    def start(self) -> None:
        if self.running:
            return
        if self.settings.source == "phone" and not self._phone:
            self.statusBar().showMessage("Phone server is not running. See the Phone camera panel.", 8000)
            self._sync_run_ui()
            return
        frames = LatestFrame()
        self.tracker.reset()
        self._fps_sum, self._fps_n = 0.0, 0
        source = (PhoneSource(self._phone) if self.settings.source == "phone"
                  else OpenCVSource(self.settings.camera_index))
        self._capture = CaptureWorker(source, frames, partial(self.camera_status.emit, source))
        load = partial(load_detector, MODELS_DIR / self.settings.model, self.settings.imgsz)
        self._worker = InferenceWorker(frames, load, self.settings.confidence)
        self._worker.model_ready.connect(lambda: self.model_label.setText(f"Model: {self.settings.model}"))
        self._worker.result.connect(self._on_result)
        self._worker.error.connect(lambda msg: self.statusBar().showMessage(msg, 5000))
        self._worker.fatal.connect(self._on_fatal)
        self.model_label.setText(f"Model: loading {self.settings.model}…")
        self._capture.start()
        self._worker.start()
        if self._history:
            self._session = self._history.start_session(source.name, self.settings.model)
        self._sync_run_ui()

    def stop(self) -> None:
        if self._capture:
            self._capture.stop()
            self._capture = None
        if self._worker:
            self._worker.requestInterruption()
            self._worker.wait()
            self._worker = None
        self._end_session()
        self.preview.setText("Stopped")
        self.camera_label.setText("Camera: idle")
        self._sync_run_ui()

    def _restart_if_running(self) -> None:
        if self.running:
            self.stop()
            self.start()

    def _sync_run_ui(self) -> None:
        self.start_btn.blockSignals(True)
        self.start_btn.setChecked(self.running)
        self.start_btn.blockSignals(False)
        self.start_btn.setText("Stop" if self.running else "Start")
        self.refresh_btn.setEnabled(not self.running)  # probing would fight the open camera

    # ---- worker signals ----------------------------------------------------------

    def _on_camera_status(self, source, status: str) -> None:
        if not self._capture or source is not self._capture.source:
            return  # late status from a stopped capture
        self.camera_label.setText(f"{source.name}: {_CAMERA_TEXT.get(status, status)}")
        if status in ("reconnecting", "unavailable"):
            self.preview.setText(f"{source.name} {_CAMERA_TEXT[status]}")

    def _on_fatal(self, msg: str) -> None:
        self.stop()
        self.model_label.setText(msg)

    def _on_result(self, r: FrameResult) -> None:
        if self.sender() is not self._worker:
            return  # late result from a worker we already stopped
        self.preview.setPixmap(QPixmap.fromImage(r.image).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self._worker.ack()
        self.perf_label.setText(f"FPS {r.fps:.1f}  ·  latency {r.latency_ms:.0f} ms")
        if r.fps:
            self._fps_sum += r.fps
            self._fps_n += 1
        counts = Counter(d.label for d in r.detections)
        self.objects_label.setText("Objects: " + (", ".join(f"{l} ×{n}" for l, n in counts.most_common()) or "none"))
        sentence = self.tracker.update(counts, time.monotonic())
        if sentence and self.settings.auto_announce:
            self.speech.say(sentence)
            self._record(self.tracker.last_said)

    # ---- controls ----------------------------------------------------------------

    def describe_scene(self) -> None:
        if not self.running:
            self.speech.say("The camera is not running.", interrupt=True)
            return
        self.speech.say(self.tracker.describe_scene(time.monotonic()), interrupt=True)
        self._record(self.tracker.last_said)

    def refresh_cameras(self) -> None:
        self.refresh_btn.setEnabled(False)
        threading.Thread(target=lambda: self.cameras_found.emit(probe_cameras()), name="probe", daemon=True).start()

    def _on_cameras_found(self, found: list[int]) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for i in sorted(set(found) | {self.settings.camera_index}):
            self.camera_combo.addItem(f"Camera {i}" + ("" if i in found else " (not found)"), i)
        self.camera_combo.addItem(PHONE_ITEM, "phone")
        current = "phone" if self.settings.source == "phone" else self.settings.camera_index
        self.camera_combo.setCurrentIndex(self.camera_combo.findData(current))
        self.camera_combo.blockSignals(False)
        self.refresh_btn.setEnabled(not self.running)
        if not found:
            self.statusBar().showMessage("No cameras found. Check the camera privacy setting or plug one in.", 8000)

    def _on_camera_changed(self, _index: int) -> None:
        data = self.camera_combo.currentData()
        if data is None:
            return
        if data == "phone":
            self.settings.source = "phone"
        else:
            self.settings.source, self.settings.camera_index = "camera", data
        was_running = self.running
        self.stop()
        self._apply_source()
        if was_running:
            self.start()

    def _apply_source(self) -> None:
        """Run the phone server only while Phone is the selected source."""
        want = self.settings.source == "phone"
        self.phone_box.setVisible(want)
        if want and not self._phone:
            server = None
            try:
                server = PhoneServer(CERT_DIR, port=PHONE_PORT, on_status=self.phone_status.emit)
                server.start()
            except Exception as e:
                log.exception("phone server failed")
                if server:
                    server.stop()
                self.phone_state.setText(f"Phone server failed: {e}")
                self.qr_label.clear()
                return
            self._phone = server
            buf = io.BytesIO()
            segno.make(server.url, error="m").save(buf, kind="png", scale=5, border=2)
            qr = QPixmap()
            qr.loadFromData(buf.getvalue())
            self.qr_label.setPixmap(qr)
            self.phone_url.setText(f"Scan with the phone, or open:\n{server.url}")
            self.phone_fp.setText("Certificate SHA-256 (check it matches the phone's warning page):\n"
                                  + server.fingerprint)
        elif not want and self._phone:
            self._phone.stop()
            self._phone = None

    def _on_phone_status(self, status: str) -> None:
        text = {"waiting": "Waiting for phone…", "connecting": "Phone connecting…",
                "connected": "Phone connected", "disconnected": "Phone disconnected, waiting…"}
        self.phone_state.setText(text.get(status, status))

    def _on_model_changed(self, name: str) -> None:
        self.settings.model = name
        self.model_label.setText(f"Model: {name}")
        self._restart_if_running()

    def _on_size_changed(self, _index: int) -> None:
        self.settings.imgsz = self.size_combo.currentData()
        self._restart_if_running()

    def _on_conf_changed(self, value: int) -> None:
        self.settings.confidence = value / 100
        self.conf_label.setText(f"{self.settings.confidence:.2f}")
        if self._worker:
            self._worker.confidence = self.settings.confidence

    def _on_mute_toggled(self, muted: bool) -> None:
        self.settings.muted = muted
        self.speech.set_muted(muted)
        self.mute_btn.setText("Unmute" if muted else "Mute")

    def _on_volume_changed(self, value: int) -> None:
        self.settings.volume = value / 100
        self.speech.set_volume(self.settings.volume)

    def _on_rate_changed(self, value: int) -> None:
        self.settings.rate = value / 10
        self.speech.set_rate(self.settings.rate)

    # ---- history -----------------------------------------------------------------

    def _open_history(self) -> None:
        try:
            self._history = History(self._history_path)
        except Exception as e:
            log.exception("history unavailable")
            self.statusBar().showMessage(f"History unavailable: {e}", 8000)

    def _on_history_toggled(self, on: bool) -> None:
        self.settings.history_enabled = on
        if on and not self._history:
            self._open_history()
            if self._history and self.running:
                self._session = self._history.start_session(self._capture.source.name, self.settings.model)
        elif not on and self._history:
            self._end_session()
            self._history.close()
            self._history = None
        self._update_history_label()

    def _record(self, counts: dict[str, int]) -> None:
        if self._history and self._session is not None and counts:
            self._history.record(self._session, counts)
            self._update_history_label()

    def _end_session(self) -> None:
        if self._history and self._session is not None:
            self._history.end_session(self._session, self._fps_sum / self._fps_n if self._fps_n else None)
        self._session = None

    def _on_clear_clicked(self) -> None:
        answer = QMessageBox.question(self, "Clear history", "Delete all stored announcement history?")
        if answer == QMessageBox.StandardButton.Yes:
            self.clear_history()

    def clear_history(self) -> None:
        self._end_session()
        if self._history:
            self._history.clear()
            if self.running:
                self._session = self._history.start_session(self._capture.source.name, self.settings.model)
        elif self._history_path.exists():
            old = History(self._history_path)  # history is off, but old data may remain
            old.clear()
            old.close()
        self._update_history_label()

    def _update_history_label(self) -> None:
        if self._history:
            self.history_label.setText(f"{self._history.event_count()} events stored")
        else:
            self.history_label.setText("Off")

    def closeEvent(self, event) -> None:
        self.stop()
        if self._phone:
            self._phone.stop()
            self._phone = None
        if self._history:
            self._history.close()
        super().closeEvent(event)
