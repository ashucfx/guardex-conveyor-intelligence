import pytest

np = pytest.importorskip("numpy")
from src.estimation.calibration import PlanarCalibration
from src.estimation.object_speed import ObjectSpeedEstimator


def test_speed_uses_elapsed_time_and_calibration():
    calibration = PlanarCalibration(np.diag([0.01, 0.01, 1.0]))
    estimator = ObjectSpeedEstimator(calibration)
    assert estimator.update(1, (0, 0), 0) is None
    assert estimator.update(1, (10, 0), 0.5) == pytest.approx(0.2)


def test_missing_calibration_withholds_metric_speed():
    estimator = ObjectSpeedEstimator(PlanarCalibration())
    assert estimator.update(1, (0, 0), 0) is None
    assert estimator.records[1].speed_mps is None


def test_homography_fits_surveyed_plane_points():
    calibration = PlanarCalibration.from_correspondences(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [(0, 0), (2, 0), (2, 2), (0, 2)],
    )
    assert calibration.project((50, 50)) == pytest.approx((1, 1))


def test_singular_homography_is_rejected():
    with pytest.raises(ValueError, match="invertible"):
        PlanarCalibration(np.zeros((3, 3)))
