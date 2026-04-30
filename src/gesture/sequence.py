"""
Gesture sequence validator.

Tracks the progress of a multi-gesture activation sequence.
A gesture must be held for GESTURE_HOLD_FRAMES consecutive frames before it
is registered, preventing accidental triggers from brief hand shapes.

Usage
-----
seq = SequenceValidator()

# each frame, call:
event = seq.update(gesture_label)   # gesture_label is str | None

if event == SequenceEvent.COMPLETED:
    # activate the system
    ...
elif event == SequenceEvent.FAILED:
    # wrong gesture or timeout — sequence reset
    ...
"""

import time
from enum import Enum, auto

import config


class SequenceEvent(Enum):
    NONE = auto()
    STEP_OK = auto()    # one correct gesture registered
    COMPLETED = auto()  # full sequence completed
    FAILED = auto()     # wrong gesture or timeout


# Consecutive frames of a wrong gesture before the sequence resets.
_WRONG_DEBOUNCE = 5

# Consecutive frames of no detection (hand lost) before hold-count resets.
_NONE_DEBOUNCE = 4

# Frames of grace after a STEP_OK during which wrong gestures are ignored.
# Gives the user time to physically move from one hand-shape to the next.
_TRANSITION_GRACE = 25


class SequenceValidator:
    def __init__(self):
        self._sequence: list[str] = config.GESTURE_SEQUENCE
        self._hold_frames: int = config.GESTURE_HOLD_FRAMES
        self._timeout: float = config.GESTURE_TIMEOUT_SEC
        self._reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, gesture: str | None) -> SequenceEvent:
        """
        Feed the current-frame gesture label (or None if no hand detected).
        Returns a SequenceEvent.
        """
        # Timeout check (only while sequence is in progress)
        if self._started and (time.monotonic() - self._start_time) > self._timeout:
            self._reset()
            return SequenceEvent.FAILED

        expected = self._sequence[self._step]

        if gesture == expected:
            # Correct gesture — clear all debounce counters and accumulate
            self._wrong_count = 0
            self._none_count = 0
            self._transition_frames = 0
            self._hold_count += 1

            if self._hold_count == 1 and self._step == 0:
                self._started = True
                self._start_time = time.monotonic()

            if self._hold_count >= self._hold_frames:
                self._step += 1
                self._hold_count = 0
                self._wrong_count = 0
                # Grant grace period so the user can physically switch gestures
                self._transition_frames = _TRANSITION_GRACE
                if self._step >= len(self._sequence):
                    self._reset()
                    return SequenceEvent.COMPLETED
                return SequenceEvent.STEP_OK

        elif gesture is None:
            # Hand not detected — tolerate brief dropouts
            if self._started:
                self._none_count += 1
                if self._none_count >= _NONE_DEBOUNCE:
                    self._hold_count = 0
                    self._none_count = 0
        else:
            # Definitively wrong gesture
            self._none_count = 0
            if self._transition_frames > 0:
                # Still in grace period after last step — ignore wrong gestures
                self._transition_frames -= 1
            elif self._started and self._step == 0:
                # Still accumulating the FIRST gesture: a sustained wrong gesture
                # resets progress and eventually fails the attempt.
                self._wrong_count += 1
                if self._wrong_count >= _WRONG_DEBOUNCE:
                    self._reset()
                    return SequenceEvent.FAILED
            elif not self._started:
                # Sequence hasn't started yet — reset any partial hold count.
                self._hold_count = 0
            # After the first gesture is registered (step >= 1): wrong gestures
            # are silently ignored.  Only the timeout can fail the sequence.

        return SequenceEvent.NONE

    @property
    def current_step(self) -> int:
        return self._step

    @property
    def total_steps(self) -> int:
        return len(self._sequence)

    @property
    def time_remaining(self) -> float | None:
        """Seconds remaining in the activation window, or None if not started."""
        if not self._started:
            return None
        elapsed = time.monotonic() - self._start_time
        return max(0.0, self._timeout - elapsed)

    def reset(self) -> None:
        self._reset()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self._step = 0
        self._hold_count = 0
        self._wrong_count = 0
        self._none_count = 0
        self._transition_frames = 0
        self._started = False
        self._start_time = 0.0
