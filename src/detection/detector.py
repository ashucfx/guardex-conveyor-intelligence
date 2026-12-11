"""Optional Ultralytics detector adapter."""

from dataclasses import dataclass

from src.video.preprocessing import crop_roi


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    class_id: int


class YoloDetector:
    def __init__(
        self,
        model_path="yolov8n.pt",
        confidence=0.35,
        iou=0.45,
        imgsz=640,
        classes=None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Install the optional detection extra: pip install -e .[detection]"
            ) from exc
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz
        self.classes = classes

    def detect(self, frame, roi=None):
        crop, (x1, y1) = crop_roi(frame, roi or (0, 0, frame.shape[1], frame.shape[0]))
        result = self.model.predict(
            crop,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=self.classes,
            verbose=False,
        )[0]
        return [
            Detection(
                (int(b[0]) + x1, int(b[1]) + y1, int(b[2]) + x1, int(b[3]) + y1),
                float(c),
                int(k),
            )
            for b, c, k in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            )
        ]
