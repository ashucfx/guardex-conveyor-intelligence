"""Guardex Conveyor Intelligence live Streamlit dashboard."""

import json
import time

import cv2
import numpy as np
import streamlit as st

from src.counting.counter import LineCounter
from src.detection.detector import YoloDetector
from src.estimation.belt_speed import BeltSpeedEstimator
from src.estimation.calibration import PlanarCalibration
from src.estimation.object_speed import ObjectSpeedEstimator
from src.tracking.tracker import IoUTracker
from src.video.capture import VideoSource
from src.visualization.overlay import draw_overlay

st.set_page_config(page_title="Guardex | Conveyor Monitor", layout="wide")
st.title("GUARDEX  /  CONVEYOR INTELLIGENCE")
st.caption("REAL-TIME MONITORING  •  PHYSICAL SPEED REQUIRES SITE CALIBRATION")

with st.sidebar:
    st.subheader("Input and setup")
    source_name = st.text_input("Video file or camera index", "data/demo.mp4")
    model_name = st.text_input("YOLO model", "yolov8n.pt")
    confidence = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)
    belt_scale = st.number_input(
        "Metres per pixel at belt ROI",
        min_value=0.0,
        value=0.0,
        step=0.0001,
        format="%.4f",
    )
    line_x = st.slider("Counting line X", 0, 639, 320)
    roi_text = st.text_input("Belt ROI x1,y1,x2,y2", "80,120,560,390")
    homography_text = st.text_area("Pixel-to-ground homography (JSON, optional)", "")
    start = st.button("Start processing", type="primary")
    stop = st.button("Stop processing")
    reset = st.button("Reset object counter")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if stop:
    if st.session_state.pipeline:
        st.session_state.pipeline["video"].release()
    st.session_state.pipeline = None
    st.rerun()

if start:
    try:
        roi = tuple(int(v.strip()) for v in roi_text.split(","))
        if len(roi) != 4 or not (0 <= roi[0] < roi[2] and 0 <= roi[1] < roi[3]):
            raise ValueError(
                "Belt ROI must be x1,y1,x2,y2 with increasing coordinates."
            )
        matrix = (
            np.asarray(json.loads(homography_text), dtype=float)
            if homography_text.strip()
            else None
        )
        if matrix is not None and matrix.shape != (3, 3):
            raise ValueError("Homography must be a 3 by 3 JSON array.")
        detector = YoloDetector(model_name, confidence=confidence)
        video = VideoSource(source_name).open()
        st.session_state.pipeline = {
            "video": video,
            "detector": detector,
            "tracker": IoUTracker(),
            "counter": LineCounter(
                ((line_x, 100), (line_x, 440)), direction="negative"
            ),
            "object_speed": ObjectSpeedEstimator(PlanarCalibration(matrix)),
            "belt_speed": BeltSpeedEstimator(roi, belt_scale or None),
            "started": time.monotonic(),
        }
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"Unable to start processing: {exc}")

if reset and st.session_state.pipeline:
    st.session_state.pipeline["counter"].reset()


@st.fragment(run_every="100ms")
def render_monitor():
    state = st.session_state.pipeline
    if state is None:
        st.info(
            "Select a source and press Start. Use Stop to release the camera or video file."
        )
        return
    started = time.perf_counter()
    frame, timestamp = state["video"].read()
    if frame is None:
        state["video"].release()
        st.session_state.pipeline = None
        st.warning("End of video or camera read failure. Source released.")
        return
    belt_roi = state["belt_speed"].roi
    detections = state["detector"].detect(frame, belt_roi)
    tracks = state["tracker"].update(detections, timestamp)
    visible = [track for track in tracks if not track.missed]
    speeds = {}
    for track in visible:
        x1, _, x2, y2 = track.box
        anchor = ((x1 + x2) / 2, y2)
        state["counter"].update(track.track_id, anchor)
        speed = state["object_speed"].update(track.track_id, anchor, timestamp)
        speeds[track.track_id] = speed
    line = state["counter"].line
    roi = state["belt_speed"].roi
    draw_overlay(frame, visible, speeds, line, roi)
    estimate = state["belt_speed"].update(
        frame, timestamp, [track.box for track in visible]
    )
    fps = 1 / max(time.perf_counter() - started, 1e-6)
    recent_speeds = [
        state["object_speed"].records[t.track_id].speed_mps
        for t in visible
        if t.track_id in state["object_speed"].records
        and state["object_speed"].records[t.track_id].speed_mps is not None
    ]
    average_speed = sum(recent_speeds) / len(recent_speeds) if recent_speeds else None
    average_confidence = (
        sum(t.confidence for t in visible) / len(visible) if visible else None
    )
    metrics = st.columns(7)
    metrics[0].metric("Objects passed", state["counter"].total)
    metrics[1].metric("Active tracks", len(visible))
    metrics[2].metric(
        "Belt speed",
        f"{estimate.speed_mps:.3f} m/s" if estimate.reliable else "Unreliable",
    )
    metrics[3].metric("Belt confidence", f"{estimate.confidence:.2f}")
    metrics[4].metric(
        "Avg object speed",
        f"{average_speed:.2f} m/s" if average_speed is not None else "Uncalibrated",
    )
    metrics[5].metric(
        "Detection confidence",
        f"{average_confidence:.2f}"
        if average_confidence is not None
        else "No detections",
    )
    metrics[6].metric("Processing FPS", f"{fps:.1f}")
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
    st.caption(
        f"Source: active · tracking: {len(visible)} detections · belt flow: {estimate.reason} · calibrated object speed is shown per ID"
    )


render_monitor()
