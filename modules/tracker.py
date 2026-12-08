import math
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort


class MotionTracker:
    def __init__(self):
        self.tracker = DeepSort(max_age=20, n_init=2)
        self.prev_positions = {}

    def update(self, detections, frame):
        tracks = self.tracker.update_tracks(detections, frame=frame)
        active_tracks = []
        speeds = []
        angles = []

        current_positions = {}

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            current_positions[track_id] = (cx, cy)

            speed = 0.0
            angle = 0.0
            if track_id in self.prev_positions:
                px, py = self.prev_positions[track_id]
                dx = cx - px
                dy = cy - py
                speed = math.hypot(dx, dy)
                angle = math.atan2(dy, dx)
                speeds.append(speed)
                angles.append(angle)

            active_tracks.append({
                "id": track_id,
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy),
                "speed": speed,
                "angle": angle,
            })

        self.prev_positions = current_positions

        motion_stats = {
            "avg_speed": float(np.mean(speeds)) if speeds else 0.0,
            "max_speed": float(np.max(speeds)) if speeds else 0.0,
            "speed_std": float(np.std(speeds)) if speeds else 0.0,
            "direction_std": float(np.std(angles)) if len(angles) > 1 else 0.0,
        }
        return active_tracks, motion_stats
