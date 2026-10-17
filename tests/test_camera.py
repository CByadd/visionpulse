import threading

import numpy as np

from conftest import wait_until
from yolocam.camera import CaptureWorker, LatestFrame, is_valid_frame

FRAME = np.zeros((48, 64, 3), np.uint8)


class FakeSource:
    """Each open() serves the next script; a script is a list of read() results."""

    name = "fake"

    def __init__(self, scripts, can_open=True):
        self.scripts = list(scripts)
        self.can_open = can_open
        self.opens = self.closes = 0
        self._reads = iter(())

    def open(self):
        self.opens += 1
        if not self.can_open:
            return False
        self._reads = iter(self.scripts.pop(0) if self.scripts else [])
        return True

    def read(self):
        return next(self._reads, None)

    def close(self):
        self.closes += 1


def test_latest_frame_keeps_only_newest():
    lf = LatestFrame()
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(3)]
    for f in frames:
        lf.put(f)
    seq, f = lf.get(0, timeout=0.1)
    assert seq == 3 and f is frames[-1]
    assert lf.get(seq, timeout=0.05) == (3, None)  # nothing newer


def test_latest_frame_wakes_waiter():
    lf = LatestFrame()
    threading.Timer(0.05, lf.put, [FRAME]).start()
    seq, f = lf.get(0, timeout=2)
    assert seq == 1 and f is FRAME


def test_frame_validation():
    assert is_valid_frame(FRAME)
    for bad in (None, np.zeros((4, 4), np.uint8), np.zeros((0, 4, 3), np.uint8), "x"):
        assert not is_valid_frame(bad)


def test_invalid_frames_skipped_and_reconnects_after_failures():
    src = FakeSource([[FRAME, None, np.zeros((4, 4)), FRAME], [FRAME]])
    lf, statuses = LatestFrame(), []
    w = CaptureWorker(src, lf, statuses.append, max_failures=3, backoff=(0.01,))
    w.start()
    assert wait_until(lambda: src.opens >= 2)
    w.stop()
    assert not w.is_alive()
    assert lf.get(0, 0)[0] == 3  # only the three valid frames were published
    assert "reconnecting" in statuses and statuses[-1] == "stopped"
    assert src.closes >= src.opens  # every open was released


def test_missing_camera_retries_and_stops_cleanly():
    src = FakeSource([], can_open=False)
    statuses = []
    w = CaptureWorker(src, LatestFrame(), statuses.append, backoff=(0.01,))
    w.start()
    assert wait_until(lambda: src.opens >= 3)
    w.stop()
    assert not w.is_alive() and "unavailable" in statuses and statuses[-1] == "stopped"
