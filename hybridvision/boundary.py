from collections import deque
from time import monotonic

import cv2
import numpy as np


def screen_boundary(frame, face):
    """Return a visible quadrilateral enclosing the face, if one is found."""
    x, y, w, h = face
    height, width = frame.shape[:2]
    left, top = max(0, x - w), max(0, y - h)
    right, bottom = min(width, x + 2*w), min(height, y + 2*h)
    roi = frame[top:bottom, left:right]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        if not 1.15*w*h <= cv2.contourArea(contour) <= 6*w*h:
            continue
        corners = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        polygon = corners.reshape(4, 2) + (left, top)
        sides = np.roll(polygon, -1, axis=0) - polygon
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 0.5 * min(w, h):
            continue
        adjacent = np.roll(sides, -1, axis=0)
        cosines = np.abs((sides * adjacent).sum(axis=1) / (lengths * np.roll(lengths, -1)))
        if cosines.max() > 0.45:
            continue
        polygon = polygon.astype(np.int32)
        face_corners = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
        if all(cv2.pointPolygonTest(polygon, point, False) >= 0 for point in face_corners):
            candidates.append(polygon)
    return min(candidates, key=cv2.contourArea, default=None)


class BoundaryHistory:
    def __init__(self):
        self.hits = deque()

    def reset(self):
        self.hits.clear()

    def update(self, boundary, now=None):
        now = monotonic() if now is None else now
        while self.hits and now - self.hits[0][0] > 1.0:
            self.hits.popleft()
        if boundary is not None:
            rectangle = cv2.boundingRect(boundary)
            if self.hits and not similar_rectangle(self.hits[-1][1], rectangle):
                self.reset()
            self.hits.append((now, rectangle))
        return len(self.hits) >= 3 and self.hits[-1][0] - self.hits[0][0] >= 0.15


def similar_rectangle(first, second):
    x, y, w, h = first
    a, b, c, d = second
    intersection = max(0, min(x+w, a+c) - max(x, a)) * max(0, min(y+h, b+d) - max(y, b))
    return intersection / (w*h + c*d - intersection) >= 0.55
