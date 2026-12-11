# Calibration

Calibrate the camera against the conveyor plane, not against object tops. For a fixed camera, mark at least four non-collinear points on the belt with surveyed coordinates and fit a pixel-to-plane homography. Prefer 6–10 well-distributed points, keep some additional measured points out of the fit, and compute their projected distance errors before accepting the mapping. Points should cover the active conveyor plane, including the counting region.

```python
from src.estimation.calibration import PlanarCalibration

calibration = PlanarCalibration.from_correspondences(
    image_points=[(120, 180), (520, 180), (560, 360), (80, 360)],
    ground_points_m=[(0.0, 0.0), (1.2, 0.0), (1.2, 1.0), (0.0, 1.0)],
)
print(calibration.homography.tolist())
```

The example coordinates are placeholders and must be replaced with surveyed points from the actual installation. The dashboard accepts the resulting 3×3 matrix as JSON. If only a known belt width is available, use a local scale near the counting line and report it as approximate; perspective means it is not valid across the full frame. Recalibrate after camera movement, zoom or lens changes.

Object reference points use bounding-box bottom centres. Belt speed uses belt texture flow in its dedicated ROI, excluding object boxes. On smooth belts or under glare, report an unreliable estimate rather than infer belt speed from object motion.
