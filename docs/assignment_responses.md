# Assignment response notes

## Short plan of action

1. Inspect repository, runtime, dependencies and hardware before selecting implementation choices.
2. Separate acquisition, detection, tracking, counting, object speed and independent belt motion measurement.
3. Calibrate image coordinates to the conveyor plane; withhold metres per second when calibration is unavailable.
4. Build deterministic simulation scenarios with a separate ground-truth file.
5. Test component behavior, then evaluate event counts and both speed signals against ground truth.
6. Benchmark on named hardware and validate with site footage before making deployment claims.

## Technical approach talking points

- The task is to measure three independent things from a fixed CCTV view: unique package crossings, each package's ground-plane velocity, and belt surface velocity. Tracking object motion alone cannot establish belt motion because objects may slide or stop while the belt continues.
- The architecture separates measurement responsibilities. A detector proposes boxes; a tracker assigns temporal IDs; a stateful deadband crossing counter counts each ID once; object speed projects the bottom-centre through a homography and divides displacement by capture time. The demo uses explicit HSV color bands so its controlled objects can be detected without using the simulator annotations.
- Belt speed uses a dedicated conveyor ROI and sparse Lucas–Kanade flow, masking current object boxes. Feature count and spatial consistency determine whether an estimate is reportable. Low texture or missing metric scale returns an unreliable state.
- A planar homography is the preferred calibration where surveyed belt-plane points are available. A single local scale can support a bounded belt ROI but is less accurate under perspective. Camera movement invalidates calibration.
- The simulator records timestamps, boxes, velocities, line crossings and belt state in a separate JSON artifact. The live app does not load that truth file.
- The present code is a prototype. Its IoU tracker is not ByteTrack, the homography has not been validated against a real camera, and the system has not run end-to-end in this environment. Those gaps must be addressed before claiming assignment acceptance.

## Current constraints

Only Python 3.15 is available here; project metadata targets Python 3.11–3.13. OpenCV, NumPy, Streamlit, Ultralytics and the official YOLOv8n weights were installed/downloaded for testing. The model loaded on CPU but detected none of the simulated packages in 60 frames at confidence 0.20. The Streamlit server started, but local HTTP access timed out and browser inspection was stopped after an assessment warning against switching windows. Git metadata writes required elevated access; completed milestones have been pushed and verified on the connected public repository. No real footage has been evaluated.
