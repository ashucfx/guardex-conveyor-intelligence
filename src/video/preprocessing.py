"""Image-region helpers shared by the detector and motion pipeline."""

import numpy as np


def crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int]):
    """Return an image crop and its frame origin; reject empty/outside regions."""
    x1, y1, x2, y2 = (int(value) for value in roi)
    height, width = frame.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
        raise ValueError(f"ROI {roi} is outside frame dimensions {(width, height)}")
    return frame[y1:y2, x1:x2], (x1, y1)
