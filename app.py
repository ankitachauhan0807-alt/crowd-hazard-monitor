import time
import threading
import cv2
from flask import Flask, render_template, Response, jsonify

from config import VIDEO_SOURCE
from database import init_db, get_recent_alerts
from modules.video_processor import VideoProcessor
from modules.detector import PersonDetector
from modules.tracker import MotionTracker
from modules.density_heatmap import DensityHeatmapGenerator
from modules.anomaly_detector import CrowdAnomalyDetector
from modules.alert_manager import AlertManager

app = Flask(__name__)
init_db()

video_proc = VideoProcessor(VIDEO_SOURCE)
detector = PersonDetector()
tracker = MotionTracker()
heatmap_gen = DensityHeatmapGenerator()
anomaly_detector = CrowdAnomalyDetector()
alert_manager = AlertManager()

lock = threading.Lock()
latest_annotated_frame = None
latest_heatmap_frame = None
latest_telemetry = {
    "fps": 0.0,
    "crowd_count": 0,
    "max_zone_density": 0,
    "high_risk_zones": 0,
    "avg_speed": 0.0,
    "flow_chaos": 0.0,
    "status": "NORMAL",
    "hazard_type": "None",
    "alerts": [],
}


def processing_loop():
    global latest_annotated_frame, latest_heatmap_frame, latest_telemetry

    while True:
        start_t = time.time()
        frame = video_proc.read_preprocessed_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        detections = detector.detect(frame)
        tracks, motion_stats = tracker.update(detections, frame)
        heatmap_img, density_stats = heatmap_gen.compute(frame, tracks)
        anomaly_res = anomaly_detector.predict(motion_stats, density_stats)
        alert_manager.evaluate_and_alert(anomaly_res, density_stats)

        annotated = frame.copy()
        for t in tracks:
            x1, y1, x2, y2 = t["bbox"]
            color = (0, 0, 255) if anomaly_res["is_anomaly"] else (0, 220, 100)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"ID:{t['id']} | {t['speed']:.1f}px/f",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

        fps = 1.0 / max(time.time() - start_t, 1e-5)

        with lock:
            latest_annotated_frame = annotated
            latest_heatmap_frame = heatmap_img
            latest_telemetry = {
                "fps": round(fps, 1),
                "crowd_count": density_stats["total_count"],
                "max_zone_density": density_stats["max_cell_count"],
                "high_risk_zones": density_stats["high_risk_cells"],
                "avg_speed": round(motion_stats["avg_speed"], 2),
                "flow_chaos": round(motion_stats["direction_std"], 2),
                "status": "HAZARD DETECTED" if anomaly_res["is_anomaly"] else "NORMAL",
                "hazard_type": anomaly_res["hazard_type"],
                "alerts": get_recent_alerts(8),
            }


def generate_mjpeg(stream_type="live"):
    while True:
        with lock:
            img = latest_annotated_frame if stream_type == "live" else latest_heatmap_frame
        if img is None:
            time.sleep(0.03)
            continue

        ret, buffer = cv2.imencode(".jpg", img)
        if not ret:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )
        time.sleep(0.02)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_mjpeg("live"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/heatmap_feed")
def heatmap_feed():
    return Response(
        generate_mjpeg("heatmap"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/telemetry")
def telemetry():
    with lock:
        return jsonify(latest_telemetry)


if __name__ == "__main__":
    worker = threading.Thread(target=processing_loop, daemon=True)
    worker.start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
