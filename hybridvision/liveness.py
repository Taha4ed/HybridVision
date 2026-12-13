from collections import deque
from pathlib import Path

import cv2
import numpy as np


WINDOW = 5
LIVE_LIMIT = 0.90
SPOOF_LIMIT = 0.20
MODEL = Path(__file__).with_name("MiniFASNetV2.onnx")


class Liveness:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(MODEL, dtype=np.uint8))

    def score(self, frame, box):
        x, y, width, height = box
        frame_height, frame_width = frame.shape[:2]
        scale = min(2.7, (frame_width - 1) / width, (frame_height - 1) / height)
        cx, cy = x + width / 2, y + height / 2
        x1 = max(0, int(cx - width * scale / 2))
        y1 = max(0, int(cy - height * scale / 2))
        x2 = min(frame_width, int(cx + width * scale / 2) + 1)
        y2 = min(frame_height, int(cy + height * scale / 2) + 1)
        # The ONNX export expects unscaled BGR pixels and returns three logits.
        self.net.setInput(cv2.dnn.blobFromImage(frame[y1:y2, x1:x2], size=(80, 80)))
        logits = self.net.forward().reshape(-1)
        if logits.size != 3 or not np.isfinite(logits).all():
            raise ValueError("Invalid liveness score.")
        weights = np.exp(logits - logits.max())
        return float(weights[1] / weights.sum())


class LiveDecision:
    def __init__(self):
        self.scores = deque(maxlen=WINDOW)

    def reset(self):
        self.scores.clear()

    def update(self, score):
        self.scores.append(score)
        if len(self.scores) < WINDOW:
            return "loading", None
        median = float(np.median(self.scores))
        if max(score, median) <= SPOOF_LIMIT:
            return "suspect", median
        if min(score, median) >= LIVE_LIMIT:
            return "likely_live", median
        return "uncertain", median
