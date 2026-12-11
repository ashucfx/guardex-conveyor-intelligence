import sys
from types import SimpleNamespace

import numpy as np

from src.detection.detector import YoloDetector


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def test_detector_applies_roi_offset_and_returns_confidence(monkeypatch):
    calls = {}

    class FakeYolo:
        def __init__(self, path):
            calls["path"] = path

        def predict(self, image, **kwargs):
            calls["shape"] = image.shape
            calls["kwargs"] = kwargs
            boxes = SimpleNamespace(
                xyxy=Tensor([[1, 2, 11, 12]]),
                conf=Tensor([0.8]),
                cls=Tensor([3]),
            )
            return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYolo))
    detector = YoloDetector("small.pt", confidence=0.4, iou=0.3, imgsz=320)
    result = detector.detect(np.zeros((60, 80, 3), dtype=np.uint8), (10, 20, 50, 50))
    assert result[0].box == (11, 22, 21, 32)
    assert result[0].confidence == 0.8
    assert result[0].class_id == 3
    assert calls["shape"] == (30, 40, 3)
    assert calls["kwargs"]["imgsz"] == 320
