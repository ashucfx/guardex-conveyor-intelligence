import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")
from src.estimation.belt_speed import BeltSpeedEstimator


def test_missing_scale_reports_unreliable():
    import numpy as np

    estimator = BeltSpeedEstimator((0, 0, 40, 40), None)
    result = estimator.update(np.zeros((40, 40, 3), dtype=np.uint8), 0)
    assert not result.reliable and result.speed_mps is None


def test_independent_texture_flow_recovers_known_belt_velocity():
    import numpy as np

    rng = np.random.default_rng(13)
    frame = rng.integers(0, 255, (160, 240, 3), dtype=np.uint8)
    estimator = BeltSpeedEstimator((0, 0, 240, 160), metres_per_pixel=0.001)
    estimator.update(frame, 0.0)
    estimate = estimator.update(np.roll(frame, 2, axis=1), 0.1)
    assert estimate.reliable
    assert estimate.speed_mps == pytest.approx(0.02, abs=0.003)


def test_stationary_textured_belt_reports_near_zero():
    import numpy as np

    rng = np.random.default_rng(8)
    frame = rng.integers(0, 255, (160, 240, 3), dtype=np.uint8)
    estimator = BeltSpeedEstimator((0, 0, 240, 160), metres_per_pixel=0.002)
    estimator.update(frame, 0.0)
    estimate = estimator.update(frame, 0.1)
    assert estimate.reliable
    assert estimate.speed_mps == pytest.approx(0.0, abs=0.001)


def test_smooth_belt_reports_unreliable():
    import numpy as np

    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    estimator = BeltSpeedEstimator((0, 0, 240, 160), metres_per_pixel=0.001)
    estimator.update(frame, 0.0)
    estimate = estimator.update(np.roll(frame, 2, axis=1), 0.1)
    assert not estimate.reliable
    assert estimate.speed_mps is None
