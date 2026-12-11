"""Run the image-derived color detector and measurements over a video clip.

The script does not read simulator truth. Generated result videos stay in outputs/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.counting.counter import LineCounter
from src.detection.color_blob_detector import ColorBlobDetector
from src.estimation.belt_speed import BeltSpeedEstimator
from src.estimation.calibration import PlanarCalibration
from src.estimation.object_speed import ObjectSpeedEstimator
from src.tracking.tracker import IoUTracker
from src.video.capture import VideoSource
from src.visualization.overlay import draw_overlay


def run_demo(
    source_path: Path,
    output_path: Path,
    summary_path: Path,
    max_frames: int | None = None,
    metres_per_pixel: float | None = None,
):
    source_name = source_path.as_posix()
    is_generated_demo = source_name in {"data/demo.mp4", "./data/demo.mp4"}
    scale = (
        metres_per_pixel
        if metres_per_pixel is not None
        else (0.0025 if is_generated_demo else None)
    )
    calibration = (
        PlanarCalibration(np.diag([scale, scale, 1.0]))
        if scale
        else PlanarCalibration()
    )
    detector = ColorBlobDetector()
    tracker = IoUTracker()
    counter = LineCounter(((320, 100), (320, 440)), direction="negative")
    object_speed = ObjectSpeedEstimator(calibration)
    belt_speed = BeltSpeedEstimator((80, 120, 560, 390), scale)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    frames = 0
    detection_total = 0
    reliable_belt_frames = 0
    belt_values = []
    speed_values = []
    elapsed_total = 0.0
    start_all = time.perf_counter()
    try:
        with VideoSource(source_name) as source:
            while max_frames is None or frames < max_frames:
                frame, timestamp = source.read()
                if frame is None:
                    break
                height, width = frame.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        source.fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise OSError(f"Could not create demo output: {output_path}")
                started = time.perf_counter()
                detections = detector.detect(frame, (80, 120, 560, 390))
                detection_total += len(detections)
                tracks = tracker.update(detections, timestamp)
                visible = [track for track in tracks if not track.missed]
                speeds = {}
                for track in visible:
                    point = ((track.box[0] + track.box[2]) / 2, track.box[3])
                    counter.update(track.track_id, point)
                    value = object_speed.update(track.track_id, point, timestamp)
                    speeds[track.track_id] = value
                    if value is not None:
                        speed_values.append(value)
                belt = belt_speed.update(
                    frame, timestamp, [track.box for track in visible]
                )
                if belt.reliable:
                    reliable_belt_frames += 1
                    belt_values.append(belt.speed_mps)
                inference_fps = 1 / max(time.perf_counter() - started, 1e-6)
                elapsed_total += time.perf_counter() - started
                draw_overlay(
                    frame,
                    visible,
                    speeds,
                    counter.line,
                    belt_speed.roi,
                )
                belt_label = (
                    f"{belt.speed_mps:.3f} m/s"
                    if belt.reliable
                    else f"unreliable ({belt.reason})"
                )
                cv2.rectangle(frame, (0, 0), (width, 48), (20, 27, 32), -1)
                cv2.putText(
                    frame,
                    f"COUNT {counter.total}   BELT {belt_label}   FPS {inference_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 235, 238),
                    1,
                )
                writer.write(frame)
                frames += 1
    finally:
        if writer is not None:
            writer.release()
    elapsed = time.perf_counter() - start_all
    report = {
        "source": str(source_path),
        "detector": "HSV color segmentation (controlled demo)",
        "frames": frames,
        "detected_objects_per_frame_sum": detection_total,
        "unique_objects_passed": counter.total,
        "final_tracker_id_count": tracker.next_id - 1,
        "object_speed_samples": len(speed_values),
        "average_measured_object_speed_mps": (
            float(np.mean(speed_values)) if speed_values else None
        ),
        "belt_reliable_frames": reliable_belt_frames,
        "belt_confidence_availability": reliable_belt_frames / frames if frames else 0,
        "average_measured_belt_speed_mps": (
            float(np.mean(belt_values)) if belt_values else None
        ),
        "measurement_pipeline_fps": frames / elapsed_total if elapsed_total else None,
        "wall_clock_seconds": elapsed,
        "output_video": str(output_path),
        "calibration": f"configured {scale} m/px" if scale else "unavailable",
        "ground_truth_used": False,
    }
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path, nargs="?", default=Path("data/demo.mp4"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/guardex_live_demo.mp4")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("outputs/guardex_live_demo.json")
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--metres-per-pixel", type=float, default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run_demo(
                args.video,
                args.output,
                args.summary,
                args.max_frames,
                args.metres_per_pixel,
            ),
            indent=2,
        )
    )
