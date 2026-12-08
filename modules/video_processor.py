import cv2
from config import FRAME_WIDTH, FRAME_HEIGHT


class VideoProcessor:
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

    def read_preprocessed_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret:
                return None

        resized = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        denoised = cv2.GaussianBlur(resized, (3, 3), 0)
        return denoised

    def release(self):
        self.cap.release()
