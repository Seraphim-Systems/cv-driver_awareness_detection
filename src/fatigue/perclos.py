"""
PERCLOS – Percentage of Eye Closure over a rolling time window.

PERCLOS = (frames where EAR < threshold) / (total frames in window)

A PERCLOS value above the configured threshold indicates drowsiness.
Also tracks microsleep: a single continuous closure exceeding MICROSLEEP_FRAMES.
"""
from collections import deque
import config


class PerclosTracker:
    def __init__(self, fps: float = 30.0):
        self._fps = fps
        self._window_size = int(config.PERCLOS_WINDOW_SEC * fps)
        self._buffer: deque[bool] = deque(maxlen=self._window_size)
        self._consecutive_closed = 0
        # Scale microsleep threshold by fps so timing is consistent (config designed for 30 fps)
        self._microsleep_frames = max(3, int(config.MICROSLEEP_FRAMES * fps / 30.0))

    def update(self, ear: float) -> dict:
        """
        Feed the current-frame EAR.

        Returns
        -------
        dict with keys:
          "perclos"         – float [0, 1]
          "microsleep"      – bool  (long single closure detected)
          "consecutive"     – int   (current run of closed frames)
        """
        closed = ear < config.EAR_THRESHOLD
        self._buffer.append(closed)

        if closed:
            self._consecutive_closed += 1
        else:
            self._consecutive_closed = 0

        perclos = sum(self._buffer) / len(self._buffer) if self._buffer else 0.0
        microsleep = self._consecutive_closed >= self._microsleep_frames

        return {
            "perclos": perclos,
            "microsleep": microsleep,
            "consecutive": self._consecutive_closed,
        }

    def reset(self) -> None:
        self._buffer.clear()
        self._consecutive_closed = 0
