import threading
import time

import numpy as np

from conftest import wait_until
from yolocam.camera import LatestFrame
from yolocam.detector import Detection
from yolocam.pipeline import InferenceWorker


class SlowDetector:
    def __init__(self, delay=0.05, fail=False):
        self.delay, self.fail, self.seen = delay, fail, []

    def detect(self, frame, conf):
        self.seen.append(int(frame[0, 0, 0]))
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        return [Detection("cup", 0.9, (1, 1, 10, 10))]


def run_worker(qapp, detector, frames, until, load=None):
    w = InferenceWorker(frames, load or (lambda: detector), 0.5)
    results, errors, fatal = [], [], []
    w.result.connect(lambda r: (results.append(r), w.ack()))
    w.error.connect(errors.append)
    w.fatal.connect(fatal.append)
    w.start()
    ok = wait_until(lambda: until(results, errors, fatal), 5, qapp)
    w.requestInterruption()
    assert w.wait(3000)
    return ok, results, errors, fatal


def test_results_and_stale_frames_dropped(qapp):
    frames, det = LatestFrame(), SlowDetector()
    stop = threading.Event()

    def produce():  # ~200 fps producer vs ~20 fps detector
        i = 0
        while not stop.is_set():
            frames.put(np.full((48, 64, 3), i % 256, np.uint8))
            i += 1
            time.sleep(0.005)

    t = threading.Thread(target=produce)
    t.start()
    ok, results, _, _ = run_worker(qapp, det, frames, lambda r, e, f: len(r) >= 5)
    stop.set()
    t.join()
    assert ok
    r = results[-1]
    assert r.image.width() == 64 and r.image.height() == 48
    assert r.detections[0].label == "cup" and r.fps > 0 and r.latency_ms >= 40
    gaps = np.diff(det.seen) % 256
    assert gaps.mean() > 3  # skipped intermediate frames instead of queueing them


def test_inference_error_reported_and_worker_survives(qapp):
    frames = LatestFrame()
    frames.put(np.zeros((8, 8, 3), np.uint8))
    ok, _, errors, _ = run_worker(qapp, SlowDetector(0, fail=True), frames, lambda r, e, f: e)
    assert ok and "Inference failed" in errors[0]


def test_model_load_failure_is_fatal(qapp):
    def bad_load():
        raise FileNotFoundError("Model not found: x")

    ok, _, _, fatal = run_worker(qapp, None, LatestFrame(), lambda r, e, f: f, load=bad_load)
    assert ok and "Model not found" in fatal[0]
