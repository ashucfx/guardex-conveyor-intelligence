# Architecture

Frames carry capture timestamps through preprocessing, inference and measurement. The detector emits ROI-relative detections; the tracker owns persistent IDs and histories; counting consumes tracked reference points; object speed uses calibrated ground-plane displacement; belt speed uses a separate masked texture-flow estimator. The dashboard only presents measurement outputs and their confidence.

```mermaid
flowchart LR
  V[Video source] --> P[ROI preprocessing]
  P --> D[Detector] --> T[Tracker]
  T --> C[Crossing counter]
  T --> O[Object speed]
  P --> B[Independent belt optical flow]
  K[Calibration] --> O
  K --> B
  C --> U[Dashboard and overlay]
  O --> U
  B --> U
```

Metric speed is withheld when calibration is missing. Belt motion confidence is based on valid inlier flow features and temporal consistency; this is a diagnostic, not a certified accuracy score.
