import json

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")
from scripts.evaluate_simulation import evaluate
from scripts.generate_demo import generate


@pytest.mark.parametrize(
    "scenario",
    [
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
)
def test_simulation_profile_has_separate_truth(tmp_path, scenario):
    video = tmp_path / f"{scenario}.mp4"
    truth = tmp_path / f"{scenario}.json"
    generate(video, truth, frames=3, fps=10, scenario=scenario)
    data = json.loads(truth.read_text(encoding="utf-8"))
    assert video.exists() and video.stat().st_size > 0
    assert data["scenario"] == scenario
    assert len(data["frames"]) == 3
    assert "total_unique_objects" in data
    assert all("velocity_mps" in item for item in data["objects"])


def test_demo_evaluator_reports_count_and_speed_metrics(tmp_path):
    video = tmp_path / "demo.mp4"
    truth = tmp_path / "demo_truth.json"
    generate(video, truth, frames=360, fps=30, scenario="demo")
    report = evaluate(video, truth, tmp_path / "report.json")
    assert report["counting"]["precision"] == 1.0
    assert report["counting"]["recall"] == 1.0
    assert report["counting"]["duplicate_events"] == 0
    assert report["object_speed_mps"]["mae"] < 0.05
    assert report["belt_speed_mps"]["availability"] > 0.9
