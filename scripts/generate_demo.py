"""Generate deterministic CCTV-style simulation and separate ground truth."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def generate(
    output: Path, truth_path: Path, frames=360, fps=30, seed=7, scenario="normal"
):
    rng = np.random.default_rng(seed)
    w, h = 640, 480
    out = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not out.isOpened():
        raise OSError(f"Cannot write video: {output}")
    gaps = (
        [45, 45, 45, 45]
        if scenario in {"touching", "object_overlap"}
        else [60] * 4
        if scenario == "crossing_burst"
        else [int(rng.integers(130, 245)) for _ in range(4)]
        if scenario == "irregular"
        else [185] * 4
    )
    objects = []
    start_x = -70
    for i in range(5):
        objects.append(
            {
                "id": i,
                "x": start_x,
                "y": int(rng.integers(205, 325)),
                "shape": i % 3,
                "factor": float(rng.uniform(0.6, 1.0))
                if scenario == "different_speeds"
                else 1.0,
            }
        )
        if i < len(gaps):
            start_x -= gaps[i]
    if scenario == "empty":
        objects = []
    next_id = 5
    metres_per_pixel = 0.0025
    truth = {
        "fps": fps,
        "seed": seed,
        "scenario": scenario,
        "metres_per_pixel": metres_per_pixel,
        "objects": [],
        "frames": [],
        "crossings": [],
    }
    texture = rng.normal(0, 15, (h, w, 1)).clip(-45, 45).astype(np.int16)
    belt_travel = 0.0
    try:
        for n in range(frames):
            belt = np.zeros((h, w, 3), np.uint8)
            belt[:] = (65, 68, 70)
            cv2.rectangle(belt, (40, 120), (600, 390), (78, 80, 81), -1)
            if scenario in {"stationary_belt", "belt_stop"}:
                px_per_frame = 0.0
            elif scenario == "acceleration":
                px_per_frame = min(6.0, 1.0 + n / 90)
            elif scenario == "deceleration":
                px_per_frame = max(0.0, 6.0 - n / 45)
            elif scenario == "stop_restart":
                px_per_frame = 0.0 if 120 <= n < 220 else 4.0
            elif scenario == "demo":
                px_per_frame = (
                    4.0
                    if n < 100
                    else max(0.0, 4.0 - (n - 100) / 20)
                    if n < 180
                    else 0.0
                    if n < 240
                    else min(4.0, (n - 240) / 20)
                )
            else:
                px_per_frame = 4.0
            belt_travel += px_per_frame
            offset = int(belt_travel) % 36
            rib_color = (79, 80, 81) if scenario == "low_texture" else (91, 92, 91)
            for x in range(-36 + offset, 640, 36):
                cv2.line(belt, (x, 120), (x - 30, 390), rib_color, 2)
            moving_texture = np.roll(texture, int(belt_travel) % w, axis=1)
            belt = np.clip(belt.astype(np.int16) + moving_texture, 0, 255).astype(
                np.uint8
            )
            cv2.rectangle(belt, (25, 105), (615, 405), (25, 27, 28), 12)
            for obj in objects:
                previous_x = obj["x"]
                object_velocity = (
                    0.0
                    if scenario
                    in {"stationary_objects", "moving_belt_stationary_object"}
                    else px_per_frame * obj["factor"]
                )
                obj["x"] += object_velocity
                x = int(obj["x"])
                y = obj["y"]
                if x > 640:
                    truth.setdefault("exits", []).append(
                        {"frame": n, "timestamp_s": n / fps, "id": obj["id"]}
                    )
                    obj["x"] = -90
                    obj["id"] = next_id
                    next_id += 1
                    x = -90
                if previous_x <= 0 < obj["x"]:
                    truth.setdefault("entries", []).append(
                        {"frame": n, "timestamp_s": n / fps, "id": obj["id"]}
                    )
                if -80 < x < 640:
                    ww = 68 if obj["shape"] == 0 else 48
                    center_offset = 25.0 if obj["shape"] == 1 else ww / 2
                    if previous_x + center_offset < 320 <= obj["x"] + center_offset:
                        truth["crossings"].append(
                            {
                                "frame": n,
                                "timestamp_s": n / fps,
                                "id": obj["id"],
                                "direction": "left_to_right",
                            }
                        )
                    color = [(40, 130, 190), (170, 110, 50), (100, 160, 95)][
                        obj["shape"]
                    ]
                    if obj["shape"] == 1:
                        cv2.circle(belt, (x + 25, y + 22), 23, color, -1)
                    else:
                        cv2.rectangle(belt, (x, y), (x + ww, y + 42), color, -1)
                    # Periodic partial occlusion and illumination variation exercise robustness.
                    if scenario == "occlusion" and 100 <= n % 180 < 120:
                        cv2.rectangle(
                            belt, (x + ww // 2, y), (x + ww, y + 42), (78, 80, 81), -1
                        )
                    truth["objects"].append(
                        {
                            "frame": n,
                            "timestamp_s": n / fps,
                            "id": obj["id"],
                            "box": [x, y, x + ww, y + 42],
                            "velocity_px_per_frame": object_velocity,
                            "velocity_mps": object_velocity * fps * metres_per_pixel,
                        }
                    )
            if scenario == "lighting":
                gain = 0.72 + 0.28 * (0.5 + 0.5 * np.sin(n / 24))
                belt = np.clip(belt.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            truth["frames"].append(
                {
                    "frame": n,
                    "belt_velocity_px_per_frame": px_per_frame,
                    "belt_velocity_mps": px_per_frame * fps * metres_per_pixel,
                    "stopped": px_per_frame == 0,
                }
            )
            cv2.putText(
                belt,
                "CAM 04  |  LINE 2",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (190, 190, 190),
                1,
            )
            out.write(belt)
    finally:
        out.release()
    truth["total_unique_objects"] = len({event["id"] for event in truth["crossings"]})
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/demo.mp4"))
    p.add_argument("--truth", type=Path, default=Path("data/demo_truth.json"))
    p.add_argument("--frames", type=int, default=360)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--scenario",
        choices=[
            "demo",
            "normal",
            "equal_spacing",
            "acceleration",
            "deceleration",
            "stop_restart",
            "stationary_belt",
            "belt_stop",
            "occlusion",
            "lighting",
            "touching",
            "object_overlap",
            "crossing_burst",
            "irregular",
            "different_speeds",
            "stationary_objects",
            "moving_belt_stationary_object",
            "empty",
            "low_texture",
        ],
        default="normal",
    )
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    generate(a.output, a.truth, a.frames, a.fps, scenario=a.scenario)
