# Guardex Conveyor Intelligence

Modular CCTV conveyor monitoring prototype for unique object counting and independent object and belt motion measurement. The application reports physical speed only when the camera geometry is calibrated. A synthetic clip is not a substitute for validation on site footage.

**GitHub:** [ashucfx/guardex-conveyor-intelligence](https://github.com/ashucfx/guardex-conveyor-intelligence)

## Features

- Timestamped camera/file input, ROI-limited YOLO detection and persistent baseline IoU tracking.
- Hysteretic virtual-line crossing counter with per-ID duplicate suppression.
- Homography-based ground-plane object speed component.
- Independent belt texture optical flow with object masking, confidence and unreliable states.
- Reproducible CCTV-style simulation with ground truth stored separately.

## Demo preview and screenshots

The image below is an unannotated frame from the reproducible simulator; it is not a screenshot of inferred measurements. Generate the combined run/decelerate/stop/restart footage with `python scripts/generate_demo.py --scenario demo --frames 360`.

![Frame from the generated 640 by 480 CCTV simulation](docs/demo_preview.jpg)

[Download the generated demo clip](data/demo.mp4). The application server started, but browser inspection stopped after the existing assessment browser displayed a warning against switching windows. No screenshot of the live application is included.

## Architecture

```mermaid
flowchart LR
 V[Video]-->D[ROI detector]-->T[Tracker]
 T-->C[Line counter]
 T-->O[Calibrated object speed]
 V-->B[Masked belt optical flow]
 K[Camera calibration]-->O
 K-->B
 C-->U[Streamlit dashboard]
 O-->U
 B-->U
```

## Stack

- 🐍 Python 3.11–3.13 · 👁️ OpenCV · 🎯 YOLOv8n (optional weights) · 🔄 IoU baseline tracker · 📐 NumPy · 📊 Streamlit · 🧪 Pytest

## Install and run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .[detection,test]
python scripts/generate_demo.py
streamlit run app.py
```

YOLO weights are loaded by Ultralytics and may be downloaded on first launch. To use a camera, enter its index (usually `0`) in the sidebar. Invalid sources are surfaced in the UI. Configure the belt ROI and counting line in the code/config before deployment.

## Measurements and calibration

The counter changes state only after a tracked bottom-centre exits a configurable line deadband, and stores counted IDs. Object speed projects the bottom-centre through a pixel-to-ground homography and divides displacement by elapsed timestamps; missing calibration yields no m/s value. Supply surveyed belt-plane correspondences to `PlanarCalibration.from_correspondences`, validate against held-out points, then paste the resulting matrix into the sidebar. See [calibration notes](docs/calibration.md).

Belt speed is measured independently from sparse Lucas–Kanade flow in a dedicated ROI, with current tracked boxes masked. It is converted using a local plane scale and smoothed over time. Low texture, inconsistent flow or absent calibration returns an unreliable state. Moving belts with repeated texture can create aliasing, so verify scale and direction against an independent encoder before operational use.

## Simulation, testing and benchmarks

`python scripts/generate_demo.py --frames 360 --scenario demo` writes `data/demo.mp4` and a separate `data/demo_truth.json`; profiles cover 19 conditions including acceleration, deceleration, stoppage, touching/irregular spacing, occlusion, lighting, object slip and low texture. Generated media is ignored by Git. Truth is used only in evaluation and never read by the app. The current suite reports 40 passing tests. Run `python scripts/evaluate_simulation.py data/demo.mp4 data/demo_truth.json` to create oracle-box synthetic metrics. The measured belt-flow microbenchmark and scenario accuracy are documented in [testing results](docs/testing.md); full detector FPS and real-footage accuracy have not been measured. `python scripts/benchmark.py data/demo.mp4 --model yolov8n.pt` records inference throughput when detector dependencies and weights are available. Synthetic and real footage results must be reported separately.

## Performance and edge deployment

The benchmark script records observed inference FPS, input resolution, Python/platform and detector workload to JSON. No hardware inventory or benchmark could be collected in this environment. CPU-only deployment, camera driver compatibility, thermal behavior, long-running memory use and dropped-frame behavior remain to be measured on the target edge device. Use an exported compact model only after measuring accuracy against site data.

## Limitations and next steps

The included IoU tracker is a lightweight baseline, not ByteTrack; touching objects and longer occlusions can cause ID switches. The bundled simulator and dashboard do not constitute validation on real CCTV. Homography requires known belt-plane control points. Next steps are a ByteTrack integration, detector fine-tuning or model selection on site objects, precision/recall and MAE/RMSE evaluation, live footage validation, deployable calibration tooling and target-device benchmarking.

## Repository layout

`src/` separates acquisition, detection, tracking, counting and estimation. `configs/default.yaml` holds initial settings. `scripts/` contains simulation tools; `docs/` records architecture and calibration. No application screenshot or real benchmark is included yet.

## License

MIT. See [LICENSE](LICENSE).
