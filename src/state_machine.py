"""
System state machine.

States
------
INACTIVE    – Default state. Camera runs, gesture module listens.
ACTIVATING  – A valid gesture sequence is in progress.
ACTIVE      – Fatigue detection is running.
ALERT       – Fatigue threshold exceeded; alert fired. Returns to ACTIVE after cooldown.
"""
from enum import Enum, auto
import time


class State(Enum):
    INACTIVE = auto()
    ACTIVATING = auto()
    ACTIVE = auto()
    ALERT = auto()


class StateMachine:
    def __init__(self):
        self._state = State.INACTIVE
        self._state_entered_at: float = time.monotonic()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> State:
        return self._state

    def transition(self, new_state: State) -> None:
        """Move to a new state and record the transition time."""
        if new_state is not self._state:
            self._state = new_state
            self._state_entered_at = time.monotonic()

    def time_in_state(self) -> float:
        """Seconds elapsed since the last state transition."""
        return time.monotonic() - self._state_entered_at

    # ------------------------------------------------------------------
    # Convenience checkers
    # ------------------------------------------------------------------

    def is_inactive(self) -> bool:
        return self._state is State.INACTIVE

    def is_activating(self) -> bool:
        return self._state is State.ACTIVATING

    def is_active(self) -> bool:
        return self._state in (State.ACTIVE, State.ALERT)

    def is_alert(self) -> bool:
        return self._state is State.ALERT

    def __repr__(self) -> str:  # pragma: no cover
        return f"<StateMachine state={self._state.name} t={self.time_in_state():.1f}s>"
