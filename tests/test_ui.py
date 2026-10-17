import threading
import time

import numpy as np
import pytest

from conftest import wait_until
from yolocam import ui
from yolocam.config import Settings
from yolocam.detector import Detection
from yolocam.speech import SpeechEngine


class EndlessSource:
    instances = []

    def __init__(self, index):
        self.index, self.name = index, f"Camera {index}"
        self.opened = self.closed = False
        EndlessSource.instances.append(self)

    def open(self):
        self.opened = True
        return True

    def read(self):
        time.sleep(0.01)
        return np.zeros((48, 64, 3), np.uint8)

    def close(self):
        self.closed = True


class PersonDetector:
    def detect(self, frame, conf):
        return [Detection("person", 0.9, (1, 1, 20, 20))]


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    EndlessSource.instances = []
    monkeypatch.setattr(ui, "OpenCVSource", EndlessSource)
    monkeypatch.setattr(ui, "load_detector", lambda path, imgsz: PersonDetector())
    monkeypatch.setattr(ui, "probe_cameras", lambda: [0, 1])
    w = ui.MainWindow(Settings(history_enabled=True), SpeechEngine("mock"), history_path=tmp_path / "h.sqlite")
    yield w
    w.close()


def got_frame(qapp, w):
    return wait_until(lambda: w.perf_label.text().startswith("FPS ") and "–" not in w.perf_label.text(), 5, qapp)


def test_repeated_start_stop_leaks_nothing(qapp, window):
    baseline = threading.active_count()
    for _ in range(20):
        window.start_btn.setChecked(True)
        assert window.running
        window.stop()
        assert not window.running and window.start_btn.text() == "Start"
    assert wait_until(lambda: threading.active_count() <= baseline, 3, qapp)
    assert len(EndlessSource.instances) == 20 and all(s.closed for s in EndlessSource.instances)


def test_runs_announces_and_records_history(qapp, window):
    window.start()
    assert got_frame(qapp, window)
    assert wait_until(lambda: window.history_label.text() == "1 events stored", 5, qapp)
    assert "person ×1" in window.objects_label.text()
    window.stop()
    window.clear_history()
    assert window.history_label.text() == "0 events stored"


def test_switching_camera_restarts_on_new_source(qapp, window):
    window.refresh_cameras()
    assert wait_until(lambda: window.camera_combo.count() == 3, 3, qapp)
    window.start()
    assert got_frame(qapp, window)
    window.camera_combo.setCurrentIndex(window.camera_combo.findData(1))
    assert window.running and window.settings.camera_index == 1
    assert EndlessSource.instances[-1].index == 1 and EndlessSource.instances[0].closed
    assert wait_until(lambda: window.camera_label.text().startswith("Camera 1"), 3, qapp)


def test_confidence_applies_live(qapp, window):
    window.start()
    window.conf_slider.setValue(30)
    assert window._worker.confidence == pytest.approx(0.3) and window.settings.confidence == pytest.approx(0.3)


def test_missing_model_stops_with_message(qapp, window, monkeypatch):
    def missing(path, imgsz):
        raise FileNotFoundError("Model not found: x.pt")

    monkeypatch.setattr(ui, "load_detector", missing)
    window.start()
    assert wait_until(lambda: not window.running, 5, qapp)
    assert "Model not found" in window.model_label.text()


def test_history_off_by_default(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "OpenCVSource", EndlessSource)
    w = ui.MainWindow(Settings(), SpeechEngine("mock"), history_path=tmp_path / "h.sqlite")
    assert w.history_label.text() == "Off" and not (tmp_path / "h.sqlite").exists()
    w.close()


def test_phone_source_runs_server_only_while_selected(qapp, window, monkeypatch, tmp_path):
    from functools import partial

    from yolocam.phone import PhoneServer

    monkeypatch.setattr(ui, "PhoneServer", partial(PhoneServer, host="127.0.0.1"))
    monkeypatch.setattr(ui, "PHONE_PORT", 0)
    monkeypatch.setattr(ui, "CERT_DIR", tmp_path / "cert")
    window.camera_combo.setCurrentIndex(window.camera_combo.findData("phone"))
    assert window.settings.source == "phone" and window._phone is not None
    assert not window.phone_box.isHidden() and not window.qr_label.pixmap().isNull()
    assert window._phone.token in window.phone_url.text()
    assert wait_until(lambda: window.phone_state.text() == "Waiting for phone…", 3, qapp)
    window.start()  # no phone yet: capture keeps retrying, UI stays responsive
    assert wait_until(lambda: "Phone: not found" in window.camera_label.text(), 5, qapp)
    window.stop()
    window.camera_combo.setCurrentIndex(window.camera_combo.findData(0))
    assert window._phone is None and window.phone_box.isHidden() and window.settings.source == "camera"
