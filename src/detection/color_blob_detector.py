"""Color-calibrated detector for controlled, high-contrast conveyor scenes.

This detector is useful for the reproducible demonstration and simple color-coded
lines. It is not a replacement for a site-trained object model on arbitrary products.
"""

import cv2
import numpy as np

from src.detection.detector import Detection
from src.video.preprocessing import crop_roi


class ColorBlobDetector:
    """Find saturated orange, green and blue items by connected components."""

    # OpenCV HSV hue is [0, 179]. Simulator class colors are kept in separate bands.
    HUE_BANDS = (
        ((8, 75, 45), (32, 255, 255)),  # orange
        ((38, 55, 35), (84, 255, 255)),  # green
        ((88, 55, 35), (132, 255, 255)),  # blue
    )

    def __init__(self, min_area: int = 500, min_fill: float = 0.45):
        if min_area <= 0:
            raise ValueError("min_area must be positive")
        if not 0 < min_fill <= 1:
            raise ValueError("min_fill must be in (0, 1]")
        self.min_area = min_area
        self.min_fill = min_fill
        self.kernel = np.ones((3, 3), dtype=np.uint8)

    def detect(self, frame: np.ndarray, roi=None) -> list[Detection]:
        crop, (offset_x, offset_y) = crop_roi(
            frame, roi or (0, 0, frame.shape[1], frame.shape[0])
        )
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        detections = []
        for class_id, (lower, upper) in enumerate(self.HUE_BANDS):
            mask = cv2.inRange(
                hsv,
                np.asarray(lower, dtype=np.uint8),
                np.asarray(upper, dtype=np.uint8),
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_area:
                    continue
                x, y, width, height = cv2.boundingRect(contour)
                fill = area / max(width * height, 1)
                if fill < self.min_fill:
                    continue
                detections.append(
                    Detection(
                        (
                            x + offset_x,
                            y + offset_y,
                            x + width + offset_x,
                            y + height + offset_y,
                        ),
                        float(min(fill, 1.0)),
                        class_id,
                    )
                )
        return sorted(detections, key=lambda detection: detection.box[0])
