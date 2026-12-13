from pathlib import Path
import os



import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.45  # Initial threshold for evaluation.


def models():
    folder = Path(os.path.relpath(ROOT / "models"))
    detector = cv2.FaceDetectorYN.create(str(folder / "face_detection_yunet_2023mar.onnx"),
                                         "", (320, 320), 0.85)
    recognizer = cv2.FaceRecognizerSF.create(str(folder / "face_recognition_sface_2021dec.onnx"), "")
    return detector, recognizer


def pose(face):
    eye1, eye2, nose, mouth1, mouth2 = face[4:14].reshape(5, 2)
    across = eye2 - eye1
    down = (mouth1 + mouth2 - eye1 - eye2) / 2
    offset = nose - (eye1 + eye2) / 2
    return np.array([offset @ axis / max(axis @ axis, 1) for axis in (across, down)])


def in_position(step, position, center):
    if step == 0:
        return abs(position[0]) < 0.16
    x, y = position - center
    # The subject's right is on the left in the unmirrored frame.
    return (x < -0.14, x > 0.14, y > 0.08, y < -0.08)[step - 1]


def feature(model, frame, face):
    vector = model.feature(model.alignCrop(frame, face)).flatten()
    return vector / max(np.linalg.norm(vector), 1e-9)
