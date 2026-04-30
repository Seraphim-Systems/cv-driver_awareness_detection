"""
Rule-based gesture classifier using MediaPipe Hand landmarks.

Supported gestures
------------------
- "open_palm"   – all 5 fingers extended
- "peace"       – index + middle extended, others folded (V sign)
- "thumbs_up"   – thumb extended, all other fingers folded
- "fist"        – all fingers folded
- "one"         – index finger only extended (pointing)
- "three"       – index + middle + ring extended
- "call"        – thumb + pinky extended (phone / hang-loose sign)

Two-hand gestures
-----------------
- classify_sukuna(hands) – both hands in cursed-technique mudra (wrists together,
                           middle + ring extended, index + pinky + thumb folded)

To use a gesture in the activation sequence, add its label to
GESTURE_SEQUENCE in config.py.
"""

import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Threshold: TIP must be this fraction of hand height above MCP to count as extended.
EXTENSION_RATIO = 0.15


def _hand_height(lm: np.ndarray) -> float:
    """Approximate hand height (wrist to middle finger MCP) in normalised units."""
    return abs(lm[WRIST, 1] - lm[MIDDLE_MCP, 1]) + 1e-6


def _finger_extended(lm: np.ndarray, tip_idx: int, mcp_idx: int) -> bool:
    hand_h = _hand_height(lm)
    # In image coords y increases downward; extended tip has SMALLER y than MCP.
    return (lm[mcp_idx, 1] - lm[tip_idx, 1]) > EXTENSION_RATIO * hand_h


def _thumb_extended(lm: np.ndarray) -> bool:
    """Thumb extension uses x-axis because thumb lies sideways."""
    hand_w = abs(lm[INDEX_MCP, 0] - lm[PINKY_MCP, 0]) + 1e-6
    return abs(lm[THUMB_TIP, 0] - lm[THUMB_MCP, 0]) > 0.3 * hand_w


def classify(landmarks: np.ndarray) -> str | None:
    """
    Classify a single hand's 21 landmarks (shape 21×3, normalised coords).

    Returns one of:
      "open_palm", "peace", "thumbs_up", "fist", "one", "three", "call"
    or None if no known gesture matches.
    """
    lm = landmarks  # shape (21, 3)

    thumb  = _thumb_extended(lm)
    index  = _finger_extended(lm, INDEX_TIP,  INDEX_MCP)
    middle = _finger_extended(lm, MIDDLE_TIP, MIDDLE_MCP)
    ring   = _finger_extended(lm, RING_TIP,   RING_MCP)
    pinky  = _finger_extended(lm, PINKY_TIP,  PINKY_MCP)

    # ── Open palm: all four fingers up (thumb state ignored) ──────────────
    if index and middle and ring and pinky:
        return "open_palm"

    # ── Peace / V: index + middle only ───────────────────────────────────
    if index and middle and not ring and not pinky:
        return "peace"

    # ── Three: index + middle + ring ─────────────────────────────────────
    if index and middle and ring and not pinky:
        return "three"

    # ── One: index only ──────────────────────────────────────────────────
    if index and not middle and not ring and not pinky:
        return "one"

    # ── Call / hang-loose: thumb + pinky ─────────────────────────────────
    if thumb and pinky and not index and not middle and not ring:
        return "call"

    # ── Thumbs up: thumb only ────────────────────────────────────────────
    if thumb and not any((index, middle, ring, pinky)):
        return "thumbs_up"

    # ── Fist: nothing extended ───────────────────────────────────────────
    if not any((thumb, index, middle, ring, pinky)):
        return "fist"

    return None


# Prayer-mudra threshold: wrist centres must be within this fraction of the
# normalised image width to count as "hands pressed together".
_PRAYER_WRIST_DIST = 0.28


def classify_sukuna(hands: list[dict]) -> bool:
    """
    Return True when both hands form Sukuna's cursed-technique mudra:
      - 2 hands detected, palms pressed together (wrists close)
      - Index + middle extended on both hands  (consistent per inspector)
      - Pinky curled on both hands             (consistent per inspector)
      - Thumb and ring not checked             (too variable due to hand angle)
    """
    if len(hands) < 2:
        return False

    lm0 = hands[0]["landmarks"]  # (21, 3)
    lm1 = hands[1]["landmarks"]

    # Wrists must be close (hands pressed together)
    wrist_dist = float(np.linalg.norm(lm0[WRIST, :2] - lm1[WRIST, :2]))
    if wrist_dist > _PRAYER_WRIST_DIST:
        return False

    # Index + middle extended, pinky curled — on both hands
    for lm in (lm0, lm1):
        index_up  = _finger_extended(lm, INDEX_TIP,  INDEX_MCP)
        middle_up = _finger_extended(lm, MIDDLE_TIP, MIDDLE_MCP)
        pinky_up  = _finger_extended(lm, PINKY_TIP,  PINKY_MCP)

        if not (index_up and middle_up):
            return False
        if pinky_up:
            return False

    return True



def classify_gojo(hands: list[dict]) -> list:
    """
    Return a list of landmark arrays (np.ndarray shape 21x3) for every hand
    forming Gojo's hand sign.  Returns an empty list if none detected.

    Hand sign: peace/V sign (index + middle extended, ring + pinky folded)
    BUT with fingertips held close together or crossing — unlike a standard
    peace sign where tips are spread wide apart.

    Detection: tip-to-tip distance < 40% of the normal spread (hand width).
    """
    if not hands:
        return []

    result = []
    for hand in hands:
        lm = hand["landmarks"]
        index_up  = _finger_extended(lm, INDEX_TIP,  INDEX_MCP)
        middle_up = _finger_extended(lm, MIDDLE_TIP, MIDDLE_MCP)
        ring_up   = _finger_extended(lm, RING_TIP,   RING_MCP)
        pinky_up  = _finger_extended(lm, PINKY_TIP,  PINKY_MCP)

        if not (index_up and middle_up) or ring_up or pinky_up:
            continue

        # Measure tip-to-tip distance relative to hand width
        tip_dist = float(np.linalg.norm(lm[INDEX_TIP, :2] - lm[MIDDLE_TIP, :2]))
        hand_w   = abs(lm[INDEX_MCP, 0] - lm[PINKY_MCP, 0]) + 1e-6

        # Normal peace sign: tips are ~60-100% of hand_w apart.
        # Close/crossing: tips are < 40% of hand_w apart.
        if tip_dist < 0.40 * hand_w:
            result.append(lm)

    return result



def classify_larp_jane(hands: list[dict]) -> bool:
    """
    Return True when one hand forms a finger-gun pointing at the camera:
      - Index + thumb extended, middle + ring + pinky folded.
      - INDEX_TIP z is significantly more negative than INDEX_MCP z (tip closer
        to camera = pointing inward).

    Tune the z_diff threshold (0.08) if detection is too strict or too loose.
    """
    if not hands:
        return False

    for hand in hands:
        lm = hand["landmarks"]
        thumb_up  = _thumb_extended(lm)
        index_up  = _finger_extended(lm, INDEX_TIP,  INDEX_MCP)
        middle_up = _finger_extended(lm, MIDDLE_TIP, MIDDLE_MCP)
        ring_up   = _finger_extended(lm, RING_TIP,   RING_MCP)
        pinky_up  = _finger_extended(lm, PINKY_TIP,  PINKY_MCP)

        if not (thumb_up and index_up) or middle_up or ring_up or pinky_up:
            continue

        z_diff = float(lm[INDEX_MCP, 2] - lm[INDEX_TIP, 2])
        if z_diff > 0.08:
            return True

    return False


def classify_larp_bum(hands: list[dict]) -> bool:
    """
    Return True when one hand has the index finger pointing straight UP with
    the thumb tucked in (all other fingers also folded).

    Detection logic:
      - Index extended, NO thumb, middle + ring + pinky folded.
      - The index vector must be mostly vertical: the upward y-component must
        exceed 1.5× the horizontal x-component (≈ more than 56° from horizontal).
    """
    if not hands:
        return False

    for hand in hands:
        lm = hand["landmarks"]
        thumb_up  = _thumb_extended(lm)
        index_up  = _finger_extended(lm, INDEX_TIP,  INDEX_MCP)
        middle_up = _finger_extended(lm, MIDDLE_TIP, MIDDLE_MCP)
        ring_up   = _finger_extended(lm, RING_TIP,   RING_MCP)
        pinky_up  = _finger_extended(lm, PINKY_TIP,  PINKY_MCP)

        if thumb_up or not index_up or middle_up or ring_up or pinky_up:
            continue

        # Check the finger is pointing mostly upward, not sideways.
        # y increases downward in image coords, so tip_y < mcp_y when pointing up.
        dy = float(lm[INDEX_MCP, 1] - lm[INDEX_TIP, 1])   # positive when pointing up
        dx = abs(float(lm[INDEX_TIP, 0] - lm[INDEX_MCP, 0]))
        if dy > 1.5 * dx:
            return True

    return False
