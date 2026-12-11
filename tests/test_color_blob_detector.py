import cv2
import numpy as np

from src.detection.color_blob_detector import ColorBlobDetector


def test_color_detector_finds_colored_objects_inside_roi():
    frame = np.zeros((100, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (20, 25), (59, 64), (40, 130, 190), -1)
    cv2.circle(frame, (100, 45), 20, (170, 110, 50), -1)
    detections = ColorBlobDetector().detect(frame, (10, 10, 150, 90))
    assert len(detections) == 2
    assert detections[0].box == (20, 25, 60, 65)
    assert detections[1].class_id == 2
    assert all(0.45 < detection.confidence <= 1 for detection in detections)


def test_color_detector_ignores_neutral_belt_texture():
    frame = np.full((80, 120, 3), 70, dtype=np.uint8)
    for x in range(0, 120, 12):
        cv2.line(frame, (x, 0), (x, 79), (90, 90, 90), 1)
    assert ColorBlobDetector().detect(frame) == []
