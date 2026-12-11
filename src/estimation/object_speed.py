"""Per-track speed based on ground-plane displacement and elapsed time."""

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from .calibration import PlanarCalibration


@dataclass
class SpeedSample:
    timestamp: float
    speed_mps: float | None


class ObjectSpeedEstimator:
    def __init__(
        self,
        calibration: PlanarCalibration,
        window: int = 5,
        max_speed_mps: float = 8.0,
    ):
        self.calibration = calibration
        self.window = window
        self.max_speed_mps = max_speed_mps
        self.history: dict[int, deque] = defaultdict(lambda: deque(maxlen=window))
        self.records: dict[int, SpeedSample] = {}

    def update(
        self, track_id: int, bottom_center: tuple[float, float], timestamp: float
    ) -> float | None:
        position = self.calibration.project(bottom_center)
        if position is None:
            self.history[track_id].append((timestamp, bottom_center))
            self.records[track_id] = SpeedSample(timestamp, None)
            return None
        h = self.history[track_id]
        previous = next(
            ((t, self.calibration.project(p)) for t, p in reversed(h) if timestamp > t),
            None,
        )
        h.append((timestamp, bottom_center))
        if previous is None or previous[1] is None:
            speed = None
        else:
            dt = timestamp - previous[0]
            candidate = math.dist(position, previous[1]) / dt
            speed = candidate if candidate <= self.max_speed_mps else None
        if speed is not None:
            samples = []
            points = list(h)
            for (t0, p0), (t1, p1) in pairwise(points):
                g0, g1 = self.calibration.project(p0), self.calibration.project(p1)
                if g0 is not None and g1 is not None and t1 > t0:
                    v = math.dist(g0, g1) / (t1 - t0)
                    if v <= self.max_speed_mps:
                        samples.append(v)
            speed = median(samples + [speed]) if samples else speed
        self.records[track_id] = SpeedSample(timestamp, speed)
        return speed
