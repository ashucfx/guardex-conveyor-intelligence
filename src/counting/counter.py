"""Stateful, hysteretic virtual-line counter."""

from dataclasses import dataclass, field
from typing import Literal

Point = tuple[float, float]


def signed_distance(point: Point, line: tuple[Point, Point]) -> float:
    """Signed perpendicular distance; sign is stable for a fixed line order."""
    (x1, y1), (x2, y2) = line
    return ((x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)) / max(
        ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1e-9
    )


@dataclass
class LineCounter:
    line: tuple[Point, Point]
    deadband_px: float = 8.0
    direction: Literal["positive", "negative", "both"] = "positive"
    sides: dict[int, int] = field(default_factory=dict)
    counted: set[int] = field(default_factory=set)
    total: int = 0

    def update(self, track_id: int, point: Point) -> bool:
        """Count one crossing after stable observations on both sides."""
        d = signed_distance(point, self.line)
        side = 1 if d > self.deadband_px else (-1 if d < -self.deadband_px else 0)
        old = self.sides.get(track_id, 0)
        if side:
            self.sides[track_id] = side
        crossed = (
            old != 0 and side != 0 and old != side and track_id not in self.counted
        )
        allowed = (
            self.direction == "both"
            or (self.direction == "positive" and old < side)
            or (self.direction == "negative" and old > side)
        )
        if crossed and allowed:
            self.counted.add(track_id)
            self.total += 1
            return True
        return False

    def reset(self) -> None:
        self.sides.clear()
        self.counted.clear()
        self.total = 0
