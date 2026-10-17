"""Frame sources and the capture thread that feeds the newest frame to inference."""

import logging
import threading
from typing import Callable, Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    name: str

    def open(self) -> bool: ...
    def read(self) -> np.ndarray | None: ...
    def close(self) -> None: ...


class LatestFrame:
    """One-slot buffer: put() overwrites, so consumers never see stale frames."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0

    def put(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._cond.notify_all()

    def get(self, after_seq: int, timeout: float) -> tuple[int, np.ndarray | None]:
        """Wait for a frame newer than after_seq. Returns (after_seq, None) on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after_seq, timeout):
                return after_seq, None
            return self._seq, self._frame


class OpenCVSource:
    """Webcam or USB camera by index. DirectShow first: it opens much faster than MSMF."""

    def __init__(self, index: int, backends: tuple[int, ...] = (cv2.CAP_DSHOW, cv2.CAP_MSMF)) -> None:
        self.index = index
        self.name = f"Camera {index}"
        self._backends = backends
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        for backend in self._backends:
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._cap = cap
                log.info("camera opened index=%d backend=%s", self.index, cap.getBackendName())
                return True
            cap.release()
        return False

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read() if self._cap else (False, None)
        return frame if ok else None

    def close(self) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None


def probe_cameras(max_index: int = 5) -> list[int]:
    """Indices that open. Slow (~0.5s per index), so call off the GUI thread."""
    found = []
    for i in range(max_index):
        src = OpenCVSource(i, backends=(cv2.CAP_DSHOW,))
        if src.open():
            found.append(i)
        src.close()
    return found


def is_valid_frame(frame: object) -> bool:
    return isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0


class CaptureWorker:
    """Reads a source on its own thread into a LatestFrame, reopening it on failure."""

    def __init__(
        self,
        source: FrameSource,
        out: LatestFrame,
        on_status: Callable[[str], None] = lambda s: None,
        max_failures: int = 30,
        backoff: tuple[float, ...] = (1, 2, 4, 5),
    ) -> None:
        self.source = source
        self._out = out
        self._on_status = on_status
        self._max_failures = max_failures
        self._backoff = backoff
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"capture-{source.name}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _status(self, status: str) -> None:
        log.info("camera status source=%s status=%s", self.source.name, status)
        self._on_status(status)

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            self._status("connecting")
            try:
                opened = self.source.open()
            except Exception:
                log.exception("camera open failed source=%s", self.source.name)
                opened = False
            if opened:
                attempt = 0
                self._status("connected")
                self._read_until_failure()
            self.source.close()
            if self._stop.is_set():
                break
            self._status("reconnecting" if opened else "unavailable")
            self._stop.wait(self._backoff[min(attempt, len(self._backoff) - 1)])
            attempt += 1
        self._status("stopped")

    def _read_until_failure(self) -> None:
        failures = 0
        while not self._stop.is_set() and failures < self._max_failures:
            try:
                frame = self.source.read()
            except Exception:
                log.exception("camera read failed source=%s", self.source.name)
                frame = None
            if is_valid_frame(frame):
                self._out.put(frame)
                failures = 0
            else:
                failures += 1
                self._stop.wait(0.01)
