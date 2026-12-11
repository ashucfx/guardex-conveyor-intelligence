"""Greedy IoU tracker fallback; suitable for baseline/simulation, not crowded production scenes."""

from dataclasses import dataclass


@dataclass
class Track:
    track_id: int
    box: tuple[int, int, int, int]
    confidence: float
    last_seen: float
    missed: bool = False


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max(
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1
    )


class IoUTracker:
    def __init__(self, max_lost_seconds=1.0, match_iou=0.2):
        self.max_lost = max_lost_seconds
        self.match_iou = match_iou
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, timestamp):
        pairs = sorted(
            (
                (iou(t.box, d.box), tid, j)
                for tid, t in self.tracks.items()
                for j, d in enumerate(detections)
            ),
            reverse=True,
        )
        used_t = set()
        used_d = set()
        for track in self.tracks.values():
            track.missed = True
        for score, tid, j in pairs:
            if score < self.match_iou:
                break
            if tid in used_t or j in used_d:
                continue
            d = detections[j]
            self.tracks[tid] = Track(tid, d.box, d.confidence, timestamp, False)
            used_t.add(tid)
            used_d.add(j)
        for j, d in enumerate(detections):
            if j not in used_d:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = Track(tid, d.box, d.confidence, timestamp, False)
        self.tracks = {
            k: v
            for k, v in self.tracks.items()
            if timestamp - v.last_seen <= self.max_lost
        }
        return list(self.tracks.values())
