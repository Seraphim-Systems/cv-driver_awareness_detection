import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class AudioService:
    """Simple pygame-based audio service.

    Keeps pygame init isolated so callers don't need to handle errors.
    """

    def __init__(self) -> None:
        self._sound = None
        self._channel = None
        self._available = self._init_pygame()

    def _init_pygame(self) -> bool:
        try:
            import pygame

            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            return True
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("Audio init failed: %s", exc)
            return False

    def load(self, path: str) -> bool:
        if not self._available:
            return False
        if not os.path.exists(path):
            logger.warning("Audio file not found: %s", path)
            return False
        import pygame

        try:
            self._sound = pygame.mixer.Sound(path)
            self._channel = pygame.mixer.find_channel()
            return True
        except Exception as exc:
            logger.warning("Failed to load sound: %s", exc)
            return False

    def play_loop(self) -> None:
        if self._sound is None or self._channel is None:
            return
        if not self._channel.get_busy():
            self._channel.play(self._sound, loops=-1)

    def stop(self) -> None:
        if self._channel is None:
            return
        if self._channel.get_busy():
            self._channel.stop()

    @property
    def available(self) -> bool:
        return self._available
