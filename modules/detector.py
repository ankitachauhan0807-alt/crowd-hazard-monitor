from ultralytics import YOLO
from config import YOLO_MODEL_PATH, CONFIDENCE_THRESHOLD


class PersonDetector:
    def __init__(self):
        self.model = YOLO(YOLO_MODEL_PATH)

    def detect(self, frame):
        results = self.model(frame, classes=[0], conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], conf, "person"))

        return detections
