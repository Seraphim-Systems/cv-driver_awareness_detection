"""
Camera capture abstraction.
Wraps OpenCV VideoCapture with configurable resolution and FPS.
"""
import cv2
import config


class VideoCapture:
    def __init__(self, source: int | str = None):
        self._source = source if source is not None else config.CAMERA_INDEX
        self._cap = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {self._source}")

    def read(self) -> tuple[bool, "cv2.Mat"]:
        """Return (success, BGR frame)."""
        if self._cap is None:
            raise RuntimeError("Camera not opened. Call open() first.")
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.release()

    @property
    def fps(self) -> float:
        if self._cap is None:
            return config.TARGET_FPS
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else config.TARGET_FPS

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return (width, height)."""
        if self._cap is None:
            return config.FRAME_WIDTH, config.FRAME_HEIGHT
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
