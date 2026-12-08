import time
from config import ALERT_COOLDOWN_SECONDS
from database import log_alert


class AlertManager:
    def __init__(self):
        self.last_alert_time = 0.0

    def evaluate_and_alert(self, anomaly_result: dict, density_stats: dict):
        if not anomaly_result["is_anomaly"]:
            return None

        now = time.time()
        if now - self.last_alert_time < ALERT_COOLDOWN_SECONDS:
            return None

        self.last_alert_time = now
        severity = "CRITICAL" if density_stats["high_risk_cells"] >= 2 else "HIGH"
        alert_msg = f"[{severity}] {anomaly_result['hazard_type']} (Count: {density_stats['total_count']})"

        log_alert(
            anomaly_type=anomaly_result["hazard_type"],
            severity=severity,
            alert_type=alert_msg,
        )
        return alert_msg
