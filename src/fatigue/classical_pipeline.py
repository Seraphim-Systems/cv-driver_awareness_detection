"""
Classical fatigue detection pipeline.

Combines EAR, PERCLOS, MAR, and head pose into a single fatigue score [0, 1].

Score composition
-----------------
  eye_score   = PERCLOS value  (0–1)
  micro_score = 1.0 if microsleep, else 0.0
  yawn_score  = 1.0 if MAR sustained > threshold, else 0.0
  pose_score  = 1.0 if head pose abnormal, else 0.0

  raw_score     = 0.50 * eye_score
                + 0.20 * micro_score
                + 0.15 * yawn_score
                + 0.15 * pose_score

  fatigue_score = rolling mean of raw_score over last FATIGUE_SMOOTH_FRAMES frames
"""

from collections import deque

import config
from src.fatigue.ear import average_ear
from src.fatigue.mar import compute_mar
from src.fatigue.head_pose import estimate_pose
from src.fatigue.perclos import PerclosTracker


class ClassicalPipeline:
    def __init__(self, fps: float = 30.0, perclos: PerclosTracker | None = None):
        # Allow PerclosTracker injection for testing and flexibility
        self._perclos = perclos if perclos is not None else PerclosTracker(fps)
        self._head_pose_counter = 0
        self._yawn_counter = 0
        # Scale frame-count thresholds by fps so timing is consistent
        # (config values are calibrated for 30 fps; WebSocket runs at 10 fps)
        _fps_scale = fps / 30.0
        self._head_pose_frames = max(3, int(config.HEAD_POSE_FRAMES * _fps_scale))
        self._yawn_frames = max(2, int(config.YAWN_FRAMES * _fps_scale))
        # Short rolling window to smooth the final fatigue score (~3 s regardless of fps)
        self._score_buffer: deque[float] = deque(maxlen=max(5, int(config.FATIGUE_SMOOTH_FRAMES * _fps_scale)))

    def process(self, face_data: dict, frame_w: int, frame_h: int) -> dict:
        """
        Parameters
        ----------
        face_data : dict returned by FaceMeshDetector.process()
        frame_w, frame_h : frame dimensions

        Returns
        -------
        dict with keys:
          "ear"           – float
          "mar"           – float
          "pitch"         – float | None
          "yaw"           – float | None
          "roll"          – float | None
          "perclos"       – float
          "microsleep"    – bool
          "yawn"          – bool
          "head_abnormal" – bool
          "fatigue_score" – float [0, 1]
        """
        ear = average_ear(face_data["left_eye_ear"], face_data["right_eye_ear"])
        mar = compute_mar(face_data["mouth_mar"])
        pose = estimate_pose(face_data["pose_pts"], frame_w, frame_h)

        perclos_result = self._perclos.update(ear)
        perclos = perclos_result["perclos"]
        microsleep = perclos_result["microsleep"]

        # Yawn: require sustained MAR above threshold (avoids one-frame mouth opens)
        if mar > config.MAR_THRESHOLD:
            self._yawn_counter += 1
        else:
            self._yawn_counter = max(0, self._yawn_counter - 1)
        yawn = self._yawn_counter >= self._yawn_frames

        # Head pose abnormality
        head_abnormal = False
        pitch = yaw_angle = roll = None
        if pose is not None:
            pitch, yaw_angle, roll = pose
            abnormal_now = (
                abs(pitch) > config.HEAD_PITCH_THRESHOLD
                or abs(yaw_angle) > config.HEAD_YAW_THRESHOLD
                or abs(roll) > config.HEAD_ROLL_THRESHOLD
            )
            if abnormal_now:
                self._head_pose_counter += 1
            else:
                self._head_pose_counter = 0
            head_abnormal = self._head_pose_counter >= self._head_pose_frames

        # Weighted raw fatigue score
        eye_component = min(perclos / config.PERCLOS_THRESHOLD, 1.0) * 0.50
        micro_component = 1.0 * 0.20 if microsleep else 0.0
        yawn_component = 1.0 * 0.15 if yawn else 0.0
        pose_component = 1.0 * 0.15 if head_abnormal else 0.0
        raw_score = eye_component + micro_component + yawn_component + pose_component

        # Smooth fatigue score to prevent single-frame spikes triggering an alert
        self._score_buffer.append(raw_score)
        fatigue_score = sum(self._score_buffer) / len(self._score_buffer)

        return {
            "ear": ear,
            "mar": mar,
            "pitch": pitch,
            "yaw": yaw_angle,
            "roll": roll,
            "perclos": perclos,
            "microsleep": microsleep,
            "yawn": yawn,
            "head_abnormal": head_abnormal,
            "fatigue_score": fatigue_score,
        }

    def reset(self) -> None:
        self._perclos.reset()
        self._head_pose_counter = 0
        self._yawn_counter = 0
        self._score_buffer.clear()
