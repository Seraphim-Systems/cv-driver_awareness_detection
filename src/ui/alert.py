"""
Audio alert module.
Loops the alert sound while fatigue is detected; stops when cleared.
"""

import logging

import config
from src.ui.audio import AudioService

logger = logging.getLogger(__name__)


class AudioAlert:
    """Thin wrapper around `AudioService` preserving the old public API.

    The service is loaded lazily; if the audio file is missing or pygame fails
    to initialise, audio calls become no-ops and warnings are logged.
    """

    def __init__(self) -> None:
        self._svc = AudioService()
        if self._svc.available:
            self._sound_loaded = self._svc.load(config.ALERT_SOUND_FILE)
        else:
            self._sound_loaded = False

    def update(self, fatigue_detected: bool) -> None:
        if not self._sound_loaded:
            return
        if fatigue_detected:
            self._svc.play_loop()
        else:
            self._svc.stop()

    # Keep a trigger() shim so nothing else breaks
    def trigger(self) -> bool:
        self.update(True)
        return True
