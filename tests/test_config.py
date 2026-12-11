from pathlib import Path

import pytest

from src.detection.model_config import DetectionConfig
from src.utils.config import load_config
from src.video.preprocessing import crop_roi


def test_default_yaml_loads_as_mapping():
    config = load_config(Path("configs/default.yaml"))
    assert config["detection"]["confidence"] == 0.35


def test_invalid_config_root_type(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- item\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(path)


def test_roi_crop_returns_origin_and_rejects_outside_area():
    np = pytest.importorskip("numpy")
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    crop, origin = crop_roi(frame, (2, 3, 12, 9))
    assert crop.shape == (6, 10, 3) and origin == (2, 3)
    with pytest.raises(ValueError):
        crop_roi(frame, (-1, 0, 2, 2))


def test_detection_threshold_validation():
    with pytest.raises(ValueError):
        DetectionConfig(confidence=1.0)
