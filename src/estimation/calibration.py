"""Planar calibration utilities."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PlanarCalibration:
    """Pixel-to-ground homography; output coordinates are metres."""

    homography: np.ndarray | None = None

    def __post_init__(self):
        if self.homography is None:
            return
        self.homography = np.asarray(self.homography, dtype=float)
        if self.homography.shape != (3, 3) or not np.isfinite(self.homography).all():
            raise ValueError("Homography must be a finite 3 by 3 matrix.")
        if abs(np.linalg.det(self.homography)) < 1e-12:
            raise ValueError("Homography must be invertible.")

    @classmethod
    def from_correspondences(
        cls,
        image_points: list[tuple[float, float]],
        ground_points_m: list[tuple[float, float]],
        ransac_threshold_m: float = 0.01,
    ) -> "PlanarCalibration":
        """Fit image-to-belt-plane mapping robustly from at least four point pairs."""
        if len(image_points) != len(ground_points_m) or len(image_points) < 4:
            raise ValueError(
                "Provide at least four paired image and ground-plane points."
            )
        matrix, inliers = cv2.findHomography(
            np.asarray(image_points, dtype=np.float32),
            np.asarray(ground_points_m, dtype=np.float32),
            cv2.RANSAC,
            ransac_threshold_m,
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 4:
            raise ValueError(
                "Could not fit a valid planar homography from these points."
            )
        return cls(matrix)

    @property
    def calibrated(self) -> bool:
        return self.homography is not None and self.homography.shape == (3, 3)

    def project(self, point: tuple[float, float]) -> tuple[float, float] | None:
        if not self.calibrated:
            return None
        p = self.homography @ np.array([point[0], point[1], 1.0])
        if abs(p[2]) < 1e-9:
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])
