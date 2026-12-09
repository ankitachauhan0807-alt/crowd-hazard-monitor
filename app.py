import os
import time
import threading
import uuid
from pathlib import Path

import cv2
from flask import Flask, render_template, Response, jsonify, request
from werkzeug.utils import secure_filename

from config import FRAME_WIDTH, FRAME_HEIGHT, UPLOAD_FOLDER, MAX_CONTENT_LENGTH
from database import init_db, get_recent_alerts
from modules.video_processor import VideoProcessor
from modules.tracker import MotionTracker
from modules.density_heatmap import DensityHeatmapGenerator
from modules.anomaly_detector import CrowdAnomalyDetector
from modules.alert_manager import AlertManager

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
Path(UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)

init_db()

lock = threading.Lock()
source_lock = threading.Lock()
active_video_path = None
latest_annotated_frame = None
latest_heatmap_frame = None
latest_telemetry = {
    "fps": 0.0, "crowd_count": 0, "max_zone_density": 0,
    "high_risk_zones": 0, "avg_speed": 0.0, "flow_chaos": 0.0,
    "status": "WAITING FOR VIDEO", "hazard_type": "Upload a crowd video to start",
    "alerts": [], "message": "Upload an MP4, AVI, or MOV video to begin analysis."
}
worker_started = False
worker_start_lock = threading.Lock()


def update_status(status, message, hazard_type=None):
    with lock:
        latest_telemetry["status"] = status
        latest_telemetry["message"] = message
        if hazard_type is not None:
            latest_telemetry["hazard_type"] = hazard_type


def processing_loop():
    """One background worker processes the currently uploaded video."""
    global latest_annotated_frame, latest_heatmap_frame

    video_proc = None
    loaded_path = None
    detector = tracker = heatmap_gen = anomaly_detector = alert_manager = None

    while True:
        with source_lock:
            requested_path = active_video_path

        if not requested_path:
            time.sleep(0.5)
            continue

        if requested_path != loaded_path:
            if video_proc:
                video_proc.release()
            try:
                update_status("LOADING MODEL", "Loading YOLOv8 and initializing analysis...")
                video_proc = VideoProcessor(requested_path)
                from modules.detector import PersonDetector
                detector = PersonDetector()
                tracker = MotionTracker()
                heatmap_gen = DensityHeatmapGenerator()
                anomaly_detector = CrowdAnomalyDetector()
                alert_manager = AlertManager()
                loaded_path = requested_path
                update_status("PROCESSING", "Video analysis is running.")
            except Exception as exc:
                video_proc = None
                loaded_path = None
                update_status("ERROR", str(exc), "Processing initialization failed")
                time.sleep(2)
                continue

        try:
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
            for track in tracks:
                x1, y1, x2, y2 = track["bbox"]
                color = (0, 0, 255) if anomaly_res["is_anomaly"] else (0, 220, 100)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated, f'ID:{track["id"]} | {track["speed"]:.1f}px/f',
                    (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1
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
                    "message": "Video analysis is running.",
                    "alerts": get_recent_alerts(8),
                }
        except Exception as exc:
            update_status("ERROR", f"Video processing error: {exc}", "Processing error")
            time.sleep(1)


def start_worker():
    global worker_started
    with worker_start_lock:
        if not worker_started:
            thread = threading.Thread(target=processing_loop, daemon=True, name="crowd-analysis-worker")
            thread.start()
            worker_started = True


@app.route("/")
def index():
    start_worker()
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"ok": True, "service": "crowd-hazard-prediction"})


@app.route("/upload", methods=["POST"])
def upload_video():
    global active_video_path
    start_worker()

    if "video" not in request.files:
        return jsonify({"success": False, "message": "Please choose a video file."}), 400

    file = request.files["video"]
    if not file.filename:
        return jsonify({"success": False, "message": "No file selected."}), 400

    original_name = secure_filename(file.filename)
    extension = Path(original_name).suffix.lower()
    if extension not in {".mp4", ".avi", ".mov", ".mkv"}:
        return jsonify({"success": False, "message": "Supported formats: MP4, AVI, MOV, MKV."}), 400

    saved_name = f"{uuid.uuid4().hex}{extension}"
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
    file.save(saved_path)

    with source_lock:
        active_video_path = saved_path

    global latest_annotated_frame, latest_heatmap_frame
    with lock:
        latest_annotated_frame = None
        latest_heatmap_frame = None

    with lock:
        latest_telemetry.update({
            "status": "QUEUED",
            "hazard_type": "Video uploaded",
            "message": f"{original_name} uploaded. Analysis is starting.",
            "crowd_count": 0, "high_risk_zones": 0, "fps": 0.0,
            "avg_speed": 0.0, "flow_chaos": 0.0
        })

    return jsonify({"success": True, "message": f"{original_name} uploaded. Analysis is starting."})


def generate_mjpeg(stream_type="live"):
    while True:
        with lock:
            img = latest_annotated_frame if stream_type == "live" else latest_heatmap_frame

        if img is None:
            time.sleep(0.2)
            continue

        ok, buffer = cv2.imencode(".jpg", img)
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                   buffer.tobytes() + b"\r\n")
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg("live"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/heatmap_feed")
def heatmap_feed():
    return Response(generate_mjpeg("heatmap"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/telemetry")
def telemetry():
    with lock:
        data = dict(latest_telemetry)
        data["alerts"] = list(latest_telemetry.get("alerts", []))
    if not data["alerts"]:
        data["alerts"] = get_recent_alerts(8)
    return jsonify(data)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"success": False, "message": "Video is too large. Maximum upload size is 200 MB."}), 413


if __name__ == "__main__":
    start_worker()
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
