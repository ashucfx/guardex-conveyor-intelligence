"""Evaluate motion/count components using simulator truth as oracle annotations.

This is evaluation-only. Ground-truth boxes are used instead of running the detector;
the truth JSON is never imported by the application or production measurement path.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.counting.counter import LineCounter
from src.detection.color_blob_detector import ColorBlobDetector
from src.detection.detector import Detection
from src.estimation.belt_speed import BeltSpeedEstimator
from src.estimation.calibration import PlanarCalibration
from src.estimation.object_speed import ObjectSpeedEstimator
from src.tracking.tracker import IoUTracker, iou
from src.video.capture import VideoSource


def error_metrics(errors):
    values = np.asarray(errors, dtype=float)
    if not len(values):
        return {"count": 0, "mae": None, "rmse": None}
    return {
        "count": len(values),
        "mae": float(np.mean(np.abs(values))),
        "rmse": float(np.sqrt(np.mean(values**2))),
    }


def evaluate(
    video_path: Path,
    truth_path: Path,
    output_path: Path,
    detector_mode: str = "oracle",
):
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    rows_by_frame = {}
    for row in truth["objects"]:
        rows_by_frame.setdefault(row["frame"], []).append(row)
    crossings = {row["id"] for row in truth["crossings"]}
    scale = float(truth["metres_per_pixel"])
    tracker = IoUTracker()
    counter = LineCounter(((320, 100), (320, 440)), direction="negative")
    calibration = PlanarCalibration(np.diag([scale, scale, 1.0]))
    object_speed = ObjectSpeedEstimator(calibration)
    belt_speed = BeltSpeedEstimator((80, 120, 560, 390), scale)
    color_detector = ColorBlobDetector() if detector_mode == "color" else None
    count_event_ids = []
    true_positive_boxes = 0
    predicted_boxes = 0
    true_boxes = 0
    object_errors = []
    belt_errors = []
    track_ids_by_truth = {}
    id_switches = 0
    started = time.perf_counter()
    frame_count = 0
    with VideoSource(str(video_path)) as source:
        while True:
            frame, timestamp = source.read()
            if frame is None:
                break
            n = frame_count
            rows = [
                row
                for row in rows_by_frame.get(n, [])
                if 80 <= (row["box"][0] + row["box"][2]) / 2 <= 560
                and 120 <= (row["box"][1] + row["box"][3]) / 2 <= 390
            ]
            if detector_mode == "color":
                detections = color_detector.detect(frame, (80, 120, 560, 390))
            else:
                detections = [Detection(tuple(row["box"]), 1.0, 0) for row in rows]
            predicted_boxes += len(detections)
            true_boxes += len(rows)
            unmatched_truth = set(range(len(rows)))
            for detection in detections:
                candidates = sorted(
                    (
                        (iou(detection.box, rows[index]["box"]), index)
                        for index in unmatched_truth
                    ),
                    reverse=True,
                )
                if candidates and candidates[0][0] >= 0.5:
                    true_positive_boxes += 1
                    unmatched_truth.remove(candidates[0][1])
            tracks = tracker.update(detections, timestamp)
            current_boxes = [detection.box for detection in detections]
            belt = belt_speed.update(frame, timestamp, current_boxes)
            expected_belt = truth["frames"][n]["belt_velocity_mps"]
            if belt.reliable:
                belt_errors.append(belt.speed_mps - expected_belt)
            for track in tracks:
                if track.missed:
                    continue
                point = ((track.box[0] + track.box[2]) / 2, track.box[3])
                speed = object_speed.update(track.track_id, point, timestamp)
                match = max(
                    rows, key=lambda row: iou(track.box, row["box"]), default=None
                )
                if match is not None and iou(track.box, match["box"]) < 0.5:
                    match = None
                if speed is not None and match is not None:
                    object_errors.append(speed - match["velocity_mps"])
                if counter.update(track.track_id, point):
                    count_event_ids.append(match["id"] if match is not None else None)
                if match is None:
                    continue
                object_id = match["id"]
                old_track = track_ids_by_truth.get(object_id)
                if old_track is not None and old_track != track.track_id:
                    id_switches += 1
                track_ids_by_truth[object_id] = track.track_id
            frame_count += 1
    elapsed = time.perf_counter() - started
    true_events = len(truth["crossings"])
    tp = sum(1 for value in count_event_ids if value in crossings)
    precision = tp / len(count_event_ids) if count_event_ids else 0.0
    recall = tp / true_events if true_events else 1.0
    report = {
        "scenario": truth["scenario"],
        "detector_mode": detector_mode,
        "validation": (
            "synthetic image detector evaluation; truth used only for scoring"
            if detector_mode == "color"
            else "synthetic oracle-box evaluation; not detector/application accuracy"
        ),
        "detection": {
            "true_objects": true_boxes,
            "predicted_objects": predicted_boxes,
            "true_positives_iou_0_5": true_positive_boxes,
            "precision": true_positive_boxes / predicted_boxes
            if predicted_boxes
            else 0.0,
            "recall": true_positive_boxes / true_boxes if true_boxes else 1.0,
        },
        "frames": frame_count,
        "counting": {
            "true_events": true_events,
            "predicted_events": len(count_event_ids),
            "true_positive_by_object_id": tp,
            "precision": precision,
            "recall": recall,
            "duplicate_events": max(
                0, len(count_event_ids) - len(set(count_event_ids))
            ),
        },
        "tracking": {
            "observed_truth_ids": len(track_ids_by_truth),
            "id_switches": id_switches,
        },
        "object_speed_mps": error_metrics(object_errors),
        "belt_speed_mps": {
            "reliable_frames": len(belt_errors),
            "availability": len(belt_errors) / frame_count if frame_count else 0,
            **error_metrics(belt_errors),
        },
        "evaluation_fps": frame_count / elapsed if elapsed else None,
        "elapsed_seconds": elapsed,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--detector", choices=["oracle", "color"], default="oracle")
    parser.add_argument(
        "--output", type=Path, default=Path("docs/synthetic_evaluation.json")
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.video, args.truth, args.output, args.detector), indent=2
        )
    )
