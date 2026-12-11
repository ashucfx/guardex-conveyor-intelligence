# Validation and current results

Synthetic ground truth is stored in JSON beside generated videos and must never enter the live measurement pipeline. Evaluate counts by unique crossing events, object speeds against timestamped velocities, and belt speed against independently configured belt velocity. Report MAE/RMSE alongside confidence availability. Separate synthetic results from real footage.

## Current execution record

- `python -m pytest -q`: 40 passed, one third-party pytest-asyncio deprecation warning.
- `python -m compileall -q app.py src scripts tests`: passed.
- `git diff --check`: passed.
- Simulator scenarios: 19 parameterized profiles are covered by generated video plus separate truth JSON tests.
- Generated demonstration: 640×480, 30 FPS, 360 frames (12 s), MP4 size 5,664,348 bytes; OpenCV read the first frame successfully. This is synthetic footage.
- Demo-scene oracle-box evaluation: count precision 1.000 and recall 1.000 (3/3 known crossing events, 0 duplicates); tracker 0 ID switches over 6 observed truth IDs; object-speed MAE 0.01035 m/s and RMSE 0.01777 m/s over 1,182 samples; belt-speed MAE 0.01703 m/s and RMSE 0.02915 m/s over 359 reliable frames (99.72% availability). Oracle boxes and truth masks are used only in this evaluation; these are not detector accuracy or application results.
- Oracle-box evaluation throughput: 128.63 FPS for the measurement/tracking/counting and belt-flow path on the same host. Detector inference and Streamlit overhead are excluded.
- Actual YOLOv8n detector benchmark: 60 frames at 640×480, confidence threshold 0.20, CPU-only Torch on an Intel64 Family 6 Model 197 host with 14 logical CPUs; 6.46 s detector time, 9.29 FPS, 0 detections, 421.5 MB peak process RSS. The 30 FPS clip exceeds this measured rate. The generic COCO weights did not recognize the simulated package shapes, so this is a negative detection result, not successful object monitoring.
- Belt optical-flow microbenchmark: 150 updates at 320×240 in 0.7415 s (202.29 updates/s) on an Intel64 Family 6 Model 197 host, 14 logical CPUs, Windows AMD64, Python 3.15.0, OpenCV 5.1.0 and NumPy 2.5.5. The input was a deterministic random texture shifted 1 px/update; scale was 0.001 m/px. Final measured output was 0.030002 m/s at 0.9997 confidence against a 0.030 m/s synthetic truth. This is a component microbenchmark, not full application or detector FPS.
- Real-footage count accuracy, speed MAE/RMSE or precision/recall has not been established. Streamlit server startup succeeded, but localhost HTTP access timed out and the browser inspection was stopped at the assessment warning, so no app screenshot or full live UI measurement is recorded.

The passing tests cover counter hysteresis/direction/reset, tracker ID retention/expiry, calibration and speed behavior, independent belt flow including stationary and low-texture inputs, invalid video handling, simulator generation profiles, and an oracle-box synthetic evaluation. They do not establish detector or application-level counting precision or real-footage speed accuracy. Run the full suite under Python 3.11–3.13 and use multiple real CCTV clips before publishing accuracy figures.
