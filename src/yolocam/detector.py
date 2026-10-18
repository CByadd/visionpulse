"""Object detection behind a small interface so the model can be swapped."""

import logging
import os
import threading
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

# Must be set before ultralytics is imported. OFFLINE also disables its analytics
# (they are gated on ONLINE); AUTOINSTALL stops runtime pip installs.
os.environ["YOLO_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_VERBOSE"] = "false"

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels


class Detector(Protocol):
    def detect(self, frame: np.ndarray, conf: float) -> list[Detection]: ...


class UltralyticsDetector:
    """Any model ultralytics.YOLO loads: .pt, .onnx or an OpenVINO export folder."""

    def __init__(self, path: Path, imgsz: int = 640) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}. See README setup.")
        from ultralytics import YOLO

        self._model = YOLO(str(path))
        self._names = self._model.names
        self.imgsz = imgsz
        self._lock = threading.Lock()  # ultralytics predictors aren't thread-safe
        log.info("model loaded path=%s imgsz=%d classes=%d", path, imgsz, len(self._names))

    def detect(self, frame: np.ndarray, conf: float) -> list[Detection]:
        with self._lock:
            boxes = self._model.predict(frame, conf=conf, imgsz=self.imgsz, verbose=False)[0].boxes
        return [
            Detection(self._names[int(c)], float(p), tuple(int(v) for v in xyxy))
            for c, p, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
        ]


def list_models(folder: Path) -> list[str]:
    """Model files/folders ultralytics can load: .pt, .onnx, OpenVINO exports."""
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir()
                  if p.suffix in (".pt", ".onnx") or (p.is_dir() and p.name.endswith("_openvino_model")))


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _cached_detector(path: Path, imgsz: int) -> UltralyticsDetector:
    return UltralyticsDetector(path, imgsz)


def load_detector(path: Path, imgsz: int) -> UltralyticsDetector:
    """Keeps the last model loaded so Stop/Start doesn't reload it."""
    with _load_lock:  # warm-up and Start may ask at the same time
        return _cached_detector(path, imgsz)


def warm_up(path: Path, imgsz: int) -> None:
    """Load the model and run one inference in the background at launch. torch's
    first predict pays a large one-time import cost, and this keeps it off the first Start."""
    try:
        load_detector(path, imgsz).detect(np.zeros((64, 64, 3), np.uint8), 0.5)
        log.info("model warm path=%s", path)
    except Exception:
        log.exception("model warm-up failed path=%s", path)  # Start reports it to the user


_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
            (10, 249, 72), (23, 204, 146), (134, 219, 61), (211, 188, 0), (255, 149, 0),
            (255, 55, 82), (199, 55, 255), (236, 24, 203)]  # BGR


def draw(frame: np.ndarray, detections: list[Detection]) -> None:
    """Draw boxes and 'label 87%' tags in place."""
    for d in detections:
        color = _PALETTE[zlib.crc32(d.label.encode()) % len(_PALETTE)]
        x1, y1, x2, y2 = d.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{d.label} {d.confidence:.0%}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        ty = max(y1, th + base + 2)
        cv2.rectangle(frame, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        cv2.putText(frame, text, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
