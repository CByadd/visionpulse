import cv2
import pytest

from yolocam.config import MODELS_DIR
from yolocam.detector import Detection, UltralyticsDetector, draw

MODEL = MODELS_DIR / "yolo26n.pt"


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model not found"):
        UltralyticsDetector(tmp_path / "none.pt")


@pytest.mark.skipif(not MODEL.exists(), reason="run the model setup step first")
def test_detects_bus_and_people():
    from ultralytics.utils import ASSETS

    img = cv2.imread(str(ASSETS / "bus.jpg"))
    dets = UltralyticsDetector(MODEL).detect(img, conf=0.5)
    labels = [d.label for d in dets]
    assert "bus" in labels and labels.count("person") >= 3
    h, w = img.shape[:2]
    for d in dets:
        x1, y1, x2, y2 = d.box
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and 0.5 <= d.confidence <= 1


def test_draw_marks_frame():
    import numpy as np

    img = np.zeros((100, 100, 3), np.uint8)
    draw(img, [Detection("cup", 0.9, (10, 30, 60, 90))])
    assert img.any()


def test_warm_up_logs_instead_of_raising(tmp_path, caplog):
    from yolocam.detector import warm_up

    warm_up(tmp_path / "missing.pt", 640)
    assert "warm-up failed" in caplog.text
