from collections import deque
from contextlib import closing
import sqlite3

import cv2
import numpy as np


WINDOW = 5
BLUR_LIMIT = 55.0
CONTINUITY_LIMIT = 0.45


def load_profile(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        count, latest, owner = db.execute(
            "SELECT count(*), max(id), min(person) FROM sessions"
        ).fetchone()
        rows = db.execute(
            "SELECT pose, vector, trained_until FROM prototypes ORDER BY pose"
        ).fetchall()
    if count < 2 or [row[0] for row in rows] != list(range(5)):
        raise ValueError("Complete two enrollment sessions.")
    if any(trained_until != latest for _, _, trained_until in rows):
        raise ValueError("Update the enrollment profile.")
    centers = np.stack([np.frombuffer(data, np.float32) for _, data, _ in rows])
    if centers.shape != (5, 128) or not np.isfinite(centers).all():
        raise ValueError("Update the enrollment profile.")
    return owner, centers


def sharpness(frame, box):
    x, y, w, h = box
    face = frame[y:y+h, x:x+w]
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def overlap(first, second):
    x, y, w, h = first
    a, b, c, d = second
    intersection = max(0, min(x+w, a+c) - max(x, a)) * max(0, min(y+h, b+d) - max(y, b))
    return intersection / (w*h + c*d - intersection)


class Scores:
    def __init__(self, threshold):
        self.threshold = threshold
        self.history = deque(maxlen=WINDOW)
        self.reset()

    def reset_v3(self):
        self.history.clear()
        self.box = self.anchor = self.previous = None

    def reset(self):
        self.reset_v3()
        self.v2_count = 0

    def v2(self, score):
        self.v2_count = self.v2_count + 1 if score >= self.threshold else 0
        return self.v2_count >= 3

    def v3(self, score, vector, box):
        if self.box is not None and (
            overlap(box, self.box) < 0.30
            or min(vector @ self.anchor, vector @ self.previous) < CONTINUITY_LIMIT
        ):
            self.reset_v3()
        if self.anchor is None:
            self.anchor = vector
        self.previous = vector
        self.box = box
        self.history.append(score)
        if len(self.history) < WINDOW:
            return None, False
        median = float(np.median(self.history))
        return median, min(median, score) >= self.threshold
