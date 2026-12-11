"""Measure actual detector throughput for a selected video and local model."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.detector import YoloDetector
from src.video.capture import VideoSource


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"))
    args = parser.parse_args()
    detector = YoloDetector(args.model, confidence=args.confidence)
    try:
        import psutil

        process = psutil.Process()
        peak_memory_mb = process.memory_info().rss / (1024 * 1024)
    except ImportError:
        process = None
        peak_memory_mb = None
    try:
        import torch

        torch_device = "CUDA" if torch.cuda.is_available() else "CPU"
    except ImportError:
        torch_device = "unknown"
    count = 0
    detections = 0
    elapsed = 0.0
    with VideoSource(str(args.video)) as source:
        width = int(source.capture.get(3))
        height = int(source.capture.get(4))
        fps = source.fps
        while count < args.max_frames:
            frame, _ = source.read()
            if frame is None:
                break
            started = time.perf_counter()
            items = detector.detect(frame)
            elapsed += time.perf_counter() - started
            detections += len(items)
            count += 1
            if process is not None:
                peak_memory_mb = max(
                    peak_memory_mb, process.memory_info().rss / (1024 * 1024)
                )
    report = {
        "video": str(args.video),
        "model": args.model,
        "confidence_threshold": args.confidence,
        "frames": count,
        "resolution": [width, height],
        "source_fps": fps,
        "inference_seconds": elapsed,
        "inference_fps": count / elapsed if elapsed else None,
        "detections": detections,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "torch_device": torch_device,
        "peak_process_rss_mb": peak_memory_mb,
        "memory_note": "Peak process RSS, including Python and model runtime.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
