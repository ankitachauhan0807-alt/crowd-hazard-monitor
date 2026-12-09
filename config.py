import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Render cannot access your laptop webcam. Upload a video through the dashboard.
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# Ultralytics automatically downloads the official YOLOv8n weights on first use.
YOLO_MODEL_NAME = os.getenv("YOLO_MODEL_NAME", "yolov8n.pt")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))

GRID_ROWS = 6
GRID_COLS = 8
HIGH_DENSITY_CELL_THRESHOLD = 5

MODEL_PATH = str(BASE_DIR / "models" / "isolation_forest.pkl")
SPEED_SPIKE_THRESHOLD = 35.0
CHAOS_ANGLE_STD_THRESHOLD = 1.8
ALERT_COOLDOWN_SECONDS = 10

# SQLite is stored on the service filesystem. Render's free filesystem is ephemeral.
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "crowd_safety.db"))

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "/tmp/crowd_hazard_uploads")
MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MB
