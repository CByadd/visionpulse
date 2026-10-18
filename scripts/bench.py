"""Inference benchmark: every model in models/ at each input size, on a 720p frame.

    uv run python scripts/bench.py [--frames 50]

Prints a Markdown table. Close other heavy apps first: numbers are CPU-bound.
"""

import argparse
import time

import cv2
import numpy as np
import psutil

from yolocam.config import IMG_SIZES, MODELS_DIR
from yolocam.detector import UltralyticsDetector, list_models  # sets offline env before ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=50)
    args = ap.parse_args()

    from ultralytics.utils import ASSETS

    frame = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (1280, 720))
    load = psutil.cpu_percent(interval=1)
    print(f"CPU load before run: {load:.0f}%" + ("  (busy machine: results are pessimistic)" if load > 30 else ""))
    print("\n| model | imgsz | mean ms | p95 ms | FPS |\n|---|---|---|---|---|")
    for name in list_models(MODELS_DIR):
        for size in IMG_SIZES:
            det = UltralyticsDetector(MODELS_DIR / name, size)
            for _ in range(5):  # warm-up
                det.detect(frame, 0.5)
            times = []
            for _ in range(args.frames):
                t0 = time.perf_counter()
                det.detect(frame, 0.5)
                times.append((time.perf_counter() - t0) * 1000)
            mean = float(np.mean(times))
            print(f"| {name} | {size} | {mean:.0f} | {np.percentile(times, 95):.0f} | {1000 / mean:.1f} |")


if __name__ == "__main__":
    main()
