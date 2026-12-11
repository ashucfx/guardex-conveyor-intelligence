from src.counting.counter import LineCounter


def test_counts_one_crossing_after_deadband():
    c = LineCounter(((10, 0), (10, 40)), deadband_px=2, direction="negative")
    assert not c.update(1, (0, 10))
    assert not c.update(1, (9, 10))
    assert c.update(1, (13, 10))
    assert not c.update(1, (9, 10))
    assert c.total == 1


def test_separate_ids_count_when_touching_or_close():
    c = LineCounter(((10, 0), (10, 40)), deadband_px=1, direction="negative")
    c.update(1, (0, 8))
    c.update(2, (0, 20))
    assert c.update(1, (12, 8))
    assert c.update(2, (12, 20))
    assert c.total == 2


def test_direction_and_reset():
    c = LineCounter(((10, 0), (10, 40)), deadband_px=1, direction="negative")
    c.update(3, (12, 4))
    assert not c.update(3, (0, 4))
    c.reset()
    assert c.total == 0
