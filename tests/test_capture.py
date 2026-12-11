import pytest

pytest.importorskip("cv2")
from src.video.capture import VideoSource


def test_invalid_video_source_fails_cleanly(tmp_path):
    with pytest.raises(OSError, match="Unable to open video source"):
        VideoSource(str(tmp_path / "missing.mp4")).open()


def test_releases_source_after_context_exit(tmp_path):
    source = VideoSource(str(tmp_path / "missing.mp4"))
    with pytest.raises(OSError):
        source.open()
    assert source.capture is None
