"""
Deep learning fatigue pipeline.

Runs the trained eye and yawn CNN classifiers on face crops
extracted from MediaPipe landmarks, then fuses the probabilities.

Output
------
{
  "eye_prob"     : float  – probability of eye being CLOSED  [0, 1]
  "yawn_prob"    : float  – probability of yawning           [0, 1]
  "eye_closed"   : bool
  "yawn"         : bool
  "fatigue_score": float  [0, 1]
}
Returns None if the model weights haven't been loaded yet.
"""

import os
import cv2
import numpy as np
import torch
from collections import deque
from torchvision import transforms

import config
from src.models import load_binary_model, BinaryMobileNetV2

# Normalisation stats matching ImageNet pretrain (used in fine-tuning too)
_NORM_MEAN = [0.485, 0.456, 0.406]
_NORM_STD = [0.229, 0.224, 0.225]

_TRANSFORM = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((config.DL_IMAGE_SIZE, config.DL_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_NORM_MEAN, std=_NORM_STD),
    ]
)


def _crop_region(
    frame: np.ndarray, pts: np.ndarray, pad: float = 0.3
) -> np.ndarray | None:
    """
    Crop a rectangular region around a set of landmark pixels with padding.
    Returns None if the region is out of bounds.
    """
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    h_crop, w_crop = y2 - y1, x2 - x1
    x1 = max(0, int(x1 - pad * w_crop))
    y1 = max(0, int(y1 - pad * h_crop))
    x2 = min(frame.shape[1], int(x2 + pad * w_crop))
    y2 = min(frame.shape[0], int(y2 + pad * h_crop))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


class DLPipeline:
    def __init__(
        self,
        eye_model: BinaryMobileNetV2 | None = None,
        yawn_model: BinaryMobileNetV2 | None = None,
        device: torch.device | None = None,
    ):
        """Deep learning pipeline with constructor injection.

        If models are not provided, they will be loaded from disk using the
        central `load_binary_model` factory.
        """
        self._device = device or torch.device(config.DL_DEVICE)
        self._eye_model: BinaryMobileNetV2 | None = eye_model
        self._yawn_model: BinaryMobileNetV2 | None = yawn_model
        # Rolling buffers to smooth noisy per-frame probabilities
        self._eye_buf: deque[float] = deque(maxlen=config.DL_SMOOTH_FRAMES)
        self._yawn_buf: deque[float] = deque(maxlen=config.DL_SMOOTH_FRAMES)
        self._load_models()

    def _load_models(self) -> None:
        """Load models from disk only if not supplied via constructor injection."""
        if self._eye_model is None:
            self._eye_model = load_binary_model(config.EYE_MODEL_PATH, self._device)

        if self._yawn_model is None:
            self._yawn_model = load_binary_model(config.YAWN_MODEL_PATH, self._device)

    def models_ready(self) -> bool:
        return self._eye_model is not None and self._yawn_model is not None

    def process(self, bgr_frame: np.ndarray, face_data: dict) -> dict | None:
        """
        Parameters
        ----------
        bgr_frame : original BGR frame
        face_data : dict from FaceMeshDetector.process()

        Returns None if models not loaded.
        """
        if not self.models_ready():
            return None

        from src.fatigue.landmarks import LEFT_EYE, RIGHT_EYE, MOUTH_MAR

        lm_px = face_data["landmarks_px"]

        # --- Eye crop: average left+right eye region ---
        left_crop = _crop_region(bgr_frame, lm_px[LEFT_EYE])
        right_crop = _crop_region(bgr_frame, lm_px[RIGHT_EYE])
        mouth_crop = _crop_region(bgr_frame, face_data["mouth_mar"], pad=0.2)

        eye_prob = (
            self._run_model(self._eye_model, left_crop)
            if left_crop is not None
            else None
        )
        eye_prob_r = (
            self._run_model(self._eye_model, right_crop)
            if right_crop is not None
            else None
        )

        if eye_prob is not None and eye_prob_r is not None:
            eye_prob = (eye_prob + eye_prob_r) / 2.0
        elif eye_prob_r is not None:
            eye_prob = eye_prob_r

        # Model trained class 0=closed, class 1=open → predict_proba returns P(open)
        # Invert so eye_prob = P(closed)
        eye_prob = (1.0 - eye_prob) if eye_prob is not None else 0.0

        _yawn_raw = (
            self._run_model(self._yawn_model, mouth_crop)
            if mouth_crop is not None
            else None
        )
        # Model appears to return P(not_yawning); invert so yawn_prob = P(yawning)
        yawn_prob = (1.0 - _yawn_raw) if _yawn_raw is not None else 0.0

        # Smooth probabilities over recent frames to avoid single-frame spikes
        self._eye_buf.append(eye_prob)
        self._yawn_buf.append(yawn_prob)
        eye_prob = sum(self._eye_buf) / len(self._eye_buf)
        yawn_prob = sum(self._yawn_buf) / len(self._yawn_buf)

        eye_closed = eye_prob >= config.DL_CONFIDENCE_THRESHOLD
        yawn = yawn_prob >= config.DL_CONFIDENCE_THRESHOLD

        # Simple fatigue score from DL
        fatigue_score = 0.6 * eye_prob + 0.4 * yawn_prob

        return {
            "eye_prob": float(eye_prob),
            "yawn_prob": float(yawn_prob),
            "eye_closed": eye_closed,
            "yawn": yawn,
            "fatigue_score": float(fatigue_score),
        }

    @torch.no_grad()
    def _run_model(self, model: BinaryMobileNetV2, crop: np.ndarray) -> float | None:
        if crop is None or crop.size == 0:
            return None
        tensor = _TRANSFORM(crop).unsqueeze(0).to(self._device)
        prob = model.predict_proba(tensor)
        return float(prob.item())

    def reload(self) -> None:
        """Re-load weights from disk (call after training completes)."""
        self._eye_model = None
        self._yawn_model = None
        self._eye_buf.clear()
        self._yawn_buf.clear()
        self._load_models()
