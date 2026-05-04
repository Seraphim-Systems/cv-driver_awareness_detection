"""
MediaPipe Hands wrapper — Tasks API (mediapipe 0.10+).
Returns per-frame hand landmark data in a structured format.
"""
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

import config


class HandDetector:
    """
    Wraps MediaPipe HandLandmarker (Tasks API) and exposes normalised landmark arrays.

    Usage
    -----
    detector = HandDetector()
    result = detector.process(bgr_frame)
    # result is a list of dicts, one per detected hand:
    # {
    #   "landmarks": np.ndarray shape (21, 3),   # x, y, z  normalised [0,1]
    #   "handedness": "Left" | "Right"
    # }
    """

    def __init__(self, max_hands: int = 2, min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.6):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=config.HAND_LANDMARKER_MODEL,
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, bgr_frame) -> list[dict]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        hands = []
        if result.hand_landmarks:
            for i, hand_lms in enumerate(result.hand_landmarks):
                coords = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32
                )
                handedness = (
                    result.handedness[i][0].category_name
                    if result.handedness else "Right"
                )
                hands.append({
                    "landmarks": coords,
                    "handedness": handedness,
                    "raw": hand_lms,
                })
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
