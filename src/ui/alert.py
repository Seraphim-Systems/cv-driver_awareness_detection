"""
Audio alert module.
Loops the alert sound while fatigue is detected; stops when cleared.
"""
import os
import logging

import config

logger = logging.getLogger(__name__)


class AudioAlert:
    def __init__(self):
        self._channel = None
        self._sound = None
        self._sound_available: bool = self._init_sound()

    def _init_sound(self) -> bool:
        if not os.path.exists(config.ALERT_SOUND_FILE):
            logger.warning(
                "Alert sound file not found at %s. Audio alerts disabled.",
                config.ALERT_SOUND_FILE,
            )
            return False
        try:
            import pygame
            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._sound = pygame.mixer.Sound(config.ALERT_SOUND_FILE)
            self._channel = pygame.mixer.find_channel()
            return True
        except Exception as exc:
            logger.warning("Audio alert init failed: %s. Audio alerts disabled.", exc)
            return False

    def update(self, fatigue_detected: bool) -> None:
        """Call every frame. Starts looping when fatigue detected, stops when cleared."""
        if not self._sound_available:
            return
        if fatigue_detected:
            if self._channel and not self._channel.get_busy():
                self._channel.play(self._sound, loops=-1)
        else:
            if self._channel and self._channel.get_busy():
                self._channel.stop()

    # Keep a trigger() shim so nothing else breaks
    def trigger(self) -> bool:
        self.update(True)
        return True
