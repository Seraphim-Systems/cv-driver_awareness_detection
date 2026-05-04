"""
MediaPipe Face Mesh wrapper — Tasks API (mediapipe 0.10+).
Exposes subsets of the 468 face landmarks needed for fatigue detection.
"""
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

import config

# ── Landmark index subsets ──────────────────────────────────────────────────
# Left eye (from subject's perspective → right side in image for front cam)
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# Right eye
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# 6-point subsets for EAR calculation (p1..p6 standard formulation)
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]

# Mouth landmarks for MAR
MOUTH_MAR = [61, 291, 39, 181, 0, 17, 269, 405]

# 3D model reference points (used for solvePnP head pose)
# Indices into the 468-point Face Mesh
FACE_POSE_LANDMARKS = [1, 33, 61, 199, 263, 291]


class FaceMeshDetector:
    """
    Wraps MediaPipe Face Mesh.

    Returns a dict per frame:
    {
        "landmarks_px"  : np.ndarray (468, 2) – pixel coordinates
        "landmarks_norm": np.ndarray (468, 3) – normalised x,y,z
        "left_eye_ear"  : np.ndarray (6, 2)
        "right_eye_ear" : np.ndarray (6, 2)
        "mouth_mar"     : np.ndarray (8, 2)
        "pose_pts"      : np.ndarray (6, 2)
        "raw"           : mediapipe result object (for drawing)
    }
    Returns None if no face is detected.
    """

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=config.FACE_LANDMARKER_MODEL,
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def process(self, bgr_frame) -> dict | None:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]
        norm = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        px = (norm[:, :2] * np.array([w, h])).astype(np.int32)

        return {
            "landmarks_px": px,
            "landmarks_norm": norm,
            "left_eye_ear": px[LEFT_EYE_EAR],
            "right_eye_ear": px[RIGHT_EYE_EAR],
            "mouth_mar": px[MOUTH_MAR],
            "pose_pts": px[FACE_POSE_LANDMARKS],
            "raw": lm,
        }

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FaceCounter:
    """
    Lightweight face-count detector.

    Uses the same face_landmarker.task model but configured to detect up to
    ``max_faces`` faces simultaneously.  Call ``count(bgr_frame)`` to get the
    number of faces visible in the current frame.
    """

    def __init__(self, max_faces: int = 4,
                 min_detection_confidence: float = 0.2,
                 min_tracking_confidence: float = 0.2) -> None:
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.FACE_LANDMARKER_MODEL),
            running_mode=RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        Detect faces and return a list of bounding boxes.

        Each box is (x0, y0, x1, y1) in pixel coordinates, derived from the
        min/max of the face landmarks.
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        boxes = []
        if result.face_landmarks:
            for face_lm in result.face_landmarks:
                xs = [p.x for p in face_lm]
                ys = [p.y for p in face_lm]
                x0 = max(0,     int(min(xs) * w))
                y0 = max(0,     int(min(ys) * h))
                x1 = min(w - 1, int(max(xs) * w))
                y1 = min(h - 1, int(max(ys) * h))
                boxes.append((x0, y0, x1, y1))
        return boxes

    def count(self, bgr_frame: np.ndarray) -> int:
        """Return the number of faces detected in *bgr_frame*."""
        return len(self.detect(bgr_frame))

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
