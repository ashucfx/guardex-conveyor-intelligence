"""Draw detections, track state and configured machine regions."""

import cv2


def draw_overlay(frame, tracks, speeds, counting_line, belt_roi):
    """Annotate a frame in place and return it."""
    for track in tracks:
        x1, y1, x2, y2 = track.box
        value = speeds.get(track.track_id)
        label = (
            f"ID {track.track_id}  {track.confidence:.2f}  {value:.2f} m/s"
            if value is not None
            else f"ID {track.track_id}  {track.confidence:.2f}  -- m/s"
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 140), 2)
        cv2.putText(
            frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 140), 1
        )
    cv2.line(frame, counting_line[0], counting_line[1], (0, 180, 255), 2)
    cv2.rectangle(frame, belt_roi[:2], belt_roi[2:], (255, 180, 0), 1)
    return frame
