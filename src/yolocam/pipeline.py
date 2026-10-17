"""Inference loop on a QThread: newest frame -> detect -> draw -> QImage signal."""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .camera import LatestFrame
from .detector import Detection, Detector, draw

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FrameResult:
    image: QImage
    detections: list[Detection]
    fps: float
    latency_ms: float


def to_qimage(frame: np.ndarray) -> QImage:
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


class InferenceWorker(QThread):
    model_ready = Signal()
    result = Signal(object)  # FrameResult
    error = Signal(str)
    fatal = Signal(str)  # worker has exited

    def __init__(self, frames: LatestFrame, load: Callable[[], Detector], confidence: float) -> None:
        super().__init__()
        self.confidence = confidence  # read each frame, so the UI can change it live
        self._frames = frames
        self._load = load
        self._busy = threading.Event()

    def ack(self) -> None:
        """UI calls this after painting a result; until then new results are dropped."""
        self._busy.clear()

    def run(self) -> None:
        try:
            detector = self._load()
        except Exception as e:
            log.exception("model load failed")
            self.fatal.emit(f"Model failed to load: {e}")
            return
        self.model_ready.emit()
        seq, fps, last = 0, 0.0, None
        while not self.isInterruptionRequested():
            seq, frame = self._frames.get(seq, timeout=0.2)
            if frame is None:
                continue
            t0 = time.perf_counter()
            try:
                detections = detector.detect(frame, self.confidence)
            except Exception as e:
                log.exception("inference failed")
                self.error.emit(f"Inference failed: {e}")
                self.msleep(500)  # don't spin on a persistent failure
                continue
            latency_ms = (time.perf_counter() - t0) * 1000
            draw(frame, detections)  # safe in place: capture allocates a new array per read
            now = time.perf_counter()
            if last is not None:
                inst = 1 / max(now - last, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            last = now
            if not self._busy.is_set():
                self._busy.set()
                self.result.emit(FrameResult(to_qimage(frame), detections, fps, latency_ms))
