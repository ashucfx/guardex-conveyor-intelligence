"""File and camera frame acquisition with monotonic timestamps."""

import time

import cv2


class VideoSource:
    def __init__(self, source: str | int):
        self.source = (
            int(source) if isinstance(source, str) and source.isdigit() else source
        )
        self.capture = None
        self.frame_index = 0
        self.last_timestamp = -1.0
        self.fps = 0.0
        self.is_camera = isinstance(self.source, int)

    def open(self):
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            self.release()
            raise OSError(f"Unable to open video source: {self.source}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.fps or self.fps < 1 or self.fps > 240:
            self.fps = 30.0
        return self

    def read(self):
        """Read one frame and return a monotonic source-relative timestamp."""
        if self.capture is None:
            raise RuntimeError("Call open() before read().")
        ok, frame = self.capture.read()
        if not ok:
            return None, None
        if self.is_camera:
            timestamp = time.monotonic()
        else:
            pos_ms = self.capture.get(cv2.CAP_PROP_POS_MSEC)
            candidate = pos_ms / 1000.0
            fallback = self.frame_index / self.fps
            timestamp = candidate if candidate > self.last_timestamp else fallback
        if timestamp <= self.last_timestamp:
            timestamp = self.last_timestamp + 1.0 / self.fps
        self.last_timestamp = timestamp
        self.frame_index += 1
        return frame, timestamp

    def frames(self):
        if self.capture is None:
            raise RuntimeError("Call open() before frames().")
        while True:
            frame, timestamp = self.read()
            if frame is None:
                break
            yield frame, timestamp

    def release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *_):
        self.release()
