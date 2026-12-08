import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from config import (
    MODEL_PATH,
    SPEED_SPIKE_THRESHOLD,
    CHAOS_ANGLE_STD_THRESHOLD,
    HIGH_DENSITY_CELL_THRESHOLD,
)


class CrowdAnomalyDetector:
    def __init__(self):
        if os.path.exists(MODEL_PATH):
            self.model = joblib.load(MODEL_PATH)
        else:
            self.model = self._build_default_model()

    def _build_default_model(self):
        rng = np.random.RandomState(42)
        normal_data = np.column_stack([
            rng.uniform(1.0, 12.0, 500),
            rng.uniform(0.5, 5.0, 500),
            rng.uniform(0.1, 1.1, 500),
            rng.randint(0, 4, 500),
            rng.randint(-1, 2, 500),
        ])
        clf = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        clf.fit(normal_data)
        return clf

    def predict(self, motion_stats: dict, density_stats: dict):
        features = np.array([[
            motion_stats["avg_speed"],
            motion_stats["speed_std"],
            motion_stats["direction_std"],
            density_stats["max_cell_count"],
            density_stats["density_spike"],
        ]])

        pred = self.model.predict(features)[0]
        score = float(self.model.decision_function(features)[0])

        reasons = []
        if motion_stats["max_speed"] > SPEED_SPIKE_THRESHOLD:
            reasons.append("Sudden Running / Panic Sprint")
        if motion_stats["direction_std"] > CHAOS_ANGLE_STD_THRESHOLD and density_stats["total_count"] >= 4:
            reasons.append("Chaotic / Opposite Crowd Flow")
        if density_stats["max_cell_count"] >= HIGH_DENSITY_CELL_THRESHOLD:
            reasons.append("Critical Crowd Congestion (Stampede Risk)")

        is_anomaly = (pred == -1 and len(reasons) > 0) or (len(reasons) >= 2)
        hazard_label = " + ".join(reasons) if reasons else ("Unusual Crowd Dynamics" if pred == -1 else "Normal")

        return {
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": round(score, 4),
            "hazard_type": hazard_label,
        }
