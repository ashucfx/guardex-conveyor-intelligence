from dataclasses import dataclass

from src.tracking.tracker import IoUTracker


@dataclass
class D:
    box: tuple
    confidence: float = 0.9


def test_persistent_id_and_temporary_loss():
    t = IoUTracker(max_lost_seconds=1)
    first = t.update([D((0, 0, 20, 20))], 0)[0]
    lost = t.update([], 0.2)[0]
    assert lost.track_id == first.track_id and lost.missed
    found = t.update([D((1, 0, 21, 20))], 0.4)[0]
    assert found.track_id == first.track_id and not found.missed


def test_expired_track_is_removed():
    t = IoUTracker(max_lost_seconds=0.5)
    t.update([D((0, 0, 10, 10))], 0)
    assert t.update([], 1) == []
