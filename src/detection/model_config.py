"""Validated settings for a compact YOLO detector."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    confidence: float = 0.35
    iou: float = 0.45
    image_size: int = 640
    classes: tuple[int, ...] | None = None

    def __post_init__(self):
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        if not 0 < self.iou < 1:
            raise ValueError("iou must be between 0 and 1")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32 pixels")
