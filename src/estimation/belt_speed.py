"""Independent belt texture flow estimator using OpenCV sparse LK flow."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BeltEstimate:
    speed_mps: float | None
    confidence: float
    reliable: bool
    reason: str


class BeltSpeedEstimator:
    def __init__(
        self,
        roi: tuple[int, int, int, int],
        metres_per_pixel: float | None,
        min_features: int = 12,
        smoothing_seconds: float = 0.7,
    ):
        self.roi = roi
        self.scale = metres_per_pixel
        self.min_features = min_features
        self.samples = deque()
        self.previous_gray = None
        self.previous_time = None
        self.smoothing_seconds = smoothing_seconds

    def update(
        self, frame: np.ndarray, timestamp: float, object_boxes=()
    ) -> BeltEstimate:
        x1, y1, x2, y2 = self.roi
        if (
            x1 < 0
            or y1 < 0
            or x2 > frame.shape[1]
            or y2 > frame.shape[0]
            or x2 <= x1
            or y2 <= y1
        ):
            return BeltEstimate(None, 0.0, False, "belt ROI outside frame")
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for bx1, by1, bx2, by2 in object_boxes:
            cv2.rectangle(
                mask,
                (max(0, bx1 - x1), max(0, by1 - y1)),
                (min(gray.shape[1] - 1, bx2 - x1), min(gray.shape[0] - 1, by2 - y1)),
                0,
                -1,
            )
        if self.scale is None:
            self.previous_gray, self.previous_time = gray, timestamp
            return BeltEstimate(None, 0.0, False, "physical calibration missing")
        if self.previous_gray is None or timestamp <= self.previous_time:
            self.previous_gray, self.previous_time = gray, timestamp
            return BeltEstimate(None, 0.0, False, "initializing")
        dt = timestamp - self.previous_time
        pts = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=250,
            qualityLevel=0.01,
            minDistance=7,
            mask=mask,
        )
        if pts is None or len(pts) < self.min_features:
            self.previous_gray, self.previous_time = gray, timestamp
            return BeltEstimate(None, 0.0, False, "insufficient belt texture")
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, pts, None)
        valid = status.ravel().astype(bool)
        delta = (
            (nxt[valid] - pts[valid]).reshape(-1, 2)
            if nxt is not None
            else np.empty((0, 2))
        )
        self.previous_gray, self.previous_time = gray, timestamp
        if len(delta) < self.min_features:
            return BeltEstimate(None, 0.0, False, "unreliable optical flow")
        dx = float(np.median(delta[:, 0]))
        mad = float(np.median(np.abs(delta[:, 0] - dx)))
        confidence = min(1.0, len(delta) / 50) * max(0.0, 1.0 - mad / 3.0)
        if confidence < 0.2:
            return BeltEstimate(None, confidence, False, "inconsistent texture flow")
        # Subpixel jitter around a stopped surface is treated as zero displacement.
        if abs(dx) < 0.15:
            dx = 0.0
        velocity = dx * self.scale / max(dt, 1e-6)
        self.samples.append((timestamp, velocity))
        while self.samples and timestamp - self.samples[0][0] > self.smoothing_seconds:
            self.samples.popleft()
        return BeltEstimate(
            float(np.median([v for _, v in self.samples])), confidence, True, "ok"
        )
