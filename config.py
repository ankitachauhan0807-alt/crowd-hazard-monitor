import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if os.getenv("RENDER"):
    VIDEO_SOURCE = None
else:
    source = os.getenv("VIDEO_SOURCE", "0")
    if source.lower() == "none":
        VIDEO_SOURCE = None
    elif source.isdigit():
        VIDEO_SOURCE = int(source)
    else:
        VIDEO_SOURCE = source

# Video Source: 0 for webcam/CCTV stream, or path to a recorded video file
  # Replace with "sample_videos/crowd.mp4" to test with a video file
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# YOLO Detection Settings
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")
CONFIDENCE_THRESHOLD = 0.4

# Grid Density Settings (Divides frame into GRID_ROWS x GRID_COLS zones)
GRID_ROWS = 6
GRID_COLS = 8
HIGH_DENSITY_CELL_THRESHOLD = 5  # People per grid cell considered overcrowded

# Anomaly & Hazard Thresholds
MODEL_PATH = os.path.join(BASE_DIR, "models", "isolation_forest.pkl")
SPEED_SPIKE_THRESHOLD = 35.0     # Pixels/frame threshold indicating sudden running
CHAOS_ANGLE_STD_THRESHOLD = 1.8  # High directional variance (radians) -> panic/opposite flow
ALERT_COOLDOWN_SECONDS = 10      # Prevent duplicate alert spam

# Database Path
DB_PATH = os.path.join(BASE_DIR, "crowd_safety.db")