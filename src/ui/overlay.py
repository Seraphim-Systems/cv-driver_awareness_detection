"""
OpenCV HUD overlay for the fatigue detection system.
All drawing happens here; no business logic.
"""
import cv2
import numpy as np

import config
from src.state_machine import State


# ── Helpers ─────────────────────────────────────────────────────────────────

def _bg_rect(frame, x1, y1, x2, y2, color, alpha=config.OVERLAY_ALPHA):
    """Draw a semi-transparent filled rectangle."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def _text(frame, text, x, y, color=(255, 255, 255), scale=None, thickness=1):
    scale = scale or config.FONT_SCALE
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def _progress_bar(frame, x, y, w, h, value, max_value, color, bg=(60, 60, 60)):
    cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
    fill = int(w * min(value / max(max_value, 1e-6), 1.0))
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 180, 180), 1)


# ── Main draw function ───────────────────────────────────────────────────────

def draw_overlay(
    frame: np.ndarray,
    state: State,
    gesture_step: int,
    gesture_total: int,
    gesture_time_remaining,        # float | None
    current_gesture: str | None,
    classical: dict | None,
    dl: dict | None,
    fused_score: float,
    fps: float,
) -> np.ndarray:
    """
    Draw the full HUD onto *frame* (in-place) and return it.
    """
    h, w = frame.shape[:2]
    state_color = {
        State.INACTIVE:   config.COLOR_INACTIVE,
        State.ACTIVATING: config.COLOR_ACTIVATING,
        State.ACTIVE:     config.COLOR_ACTIVE,
        State.ALERT:      config.COLOR_ALERT,
    }.get(state, config.COLOR_INACTIVE)

    # ── Slim top bar ────────────────────────────────────────────────────────
    _bg_rect(frame, 0, 0, w, 26, (20, 20, 20), alpha=0.45)
    # State dot + label (compact)
    dot_color = state_color
    cv2.circle(frame, (12, 13), 5, dot_color, -1)
    _text(frame, state.name, 22, 18, state_color, scale=0.50, thickness=1)
    _text(frame, f"{fps:.0f}fps", w - 52, 18, (160, 160, 160), scale=0.45)

    # ── ALERT banner (top strip, non-blocking) ───────────────────────────────
    if state is State.ALERT:
        _bg_rect(frame, 0, 26, w, 54, (0, 0, 160), alpha=0.75)
        _text(frame, "FATIGUE DETECTED  —  Please take a break",
              w // 2 - 190, 47, (255, 230, 100), scale=0.60, thickness=2)

    # ── Gesture panel (bottom-left) — only shown while activating ───────────
    if state is State.ACTIVATING:
        panel_h = 72
        _bg_rect(frame, 0, h - panel_h, 240, h, (20, 20, 20), alpha=0.45)
        _text(frame, "Activate:", 8, h - panel_h + 16, (160, 160, 160), scale=0.42)

        for i in range(gesture_total):
            colour = (0, 210, 0) if i < gesture_step else (80, 80, 80)
            cv2.circle(frame, (14 + i * 26, h - panel_h + 38), 8, colour, -1)

        gesture_label = current_gesture if current_gesture else "---"
        _text(frame, gesture_label, 8, h - panel_h + 58, (180, 180, 180), scale=0.42)

        if gesture_time_remaining is not None:
            _progress_bar(frame, 8, h - 10, 220, 6,
                          gesture_time_remaining, config.GESTURE_TIMEOUT_SEC,
                          (0, 165, 255))
    else:
        # Always show current gesture label at bottom-left
        gesture_label = current_gesture if current_gesture else "---"
        label_color = (200, 200, 200) if current_gesture else (100, 100, 100)
        _bg_rect(frame, 0, h - 22, 160, h, (20, 20, 20), alpha=0.40)
        _text(frame, f"gesture: {gesture_label}", 6, h - 6, label_color, scale=0.42)

    # ── Fatigue panel (bottom-right) — only when ACTIVE/ALERT ───────────────
    if state in (State.ACTIVE, State.ALERT):
        px = w - 210
        _bg_rect(frame, px, h - 120, w, h, (20, 20, 20), alpha=0.45)

        if classical is not None:
            ear  = classical.get("ear", 0)
            mar  = classical.get("mar", 0)
            perc = classical.get("perclos", 0)
            _text(frame, f"EAR {ear:.2f}", px + 5, h - 100, (180, 180, 180), scale=0.42)
            _text(frame, f"MAR {mar:.2f}", px + 5, h - 82,  (180, 180, 180), scale=0.42)
            _text(frame, f"PERC {perc:.0%}", px + 5, h - 64, (180, 180, 180), scale=0.42)

            if classical.get("yawn"):
                _text(frame, "YAWN", px + 100, h - 82, (0, 180, 255), scale=0.48, thickness=2)
            if classical.get("microsleep"):
                _text(frame, "MICROSLEEP", px + 5, h - 46, (80, 120, 255), scale=0.42, thickness=2)

        if dl is not None:
            eye_p = dl.get("eye_prob", 0)
            yw_p  = dl.get("yawn_prob", 0)
            _text(frame, f"DL e:{eye_p:.2f} y:{yw_p:.2f}",
                  px + 5, h - 28, (150, 210, 150), scale=0.40)
        else:
            _text(frame, "DL: no model", px + 5, h - 28, (100, 100, 100), scale=0.38)

        # Fused score bar
        bar_color = (0, 190, 0)
        if fused_score > 0.4:
            bar_color = (0, 155, 230)
        if fused_score >= config.FATIGUE_ALERT_THRESHOLD:
            bar_color = (60, 60, 210)
        _text(frame, f"Score {fused_score:.2f}", px + 5, h - 12, (210, 210, 210), scale=0.42)
        _progress_bar(frame, px + 72, h - 17, 130, 7, fused_score, 1.0, bar_color)

    return frame
