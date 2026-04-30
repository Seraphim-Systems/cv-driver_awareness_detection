"""
Gesture Inspector — analyse reference images to determine gesture rules.

For each image:
  - Detects up to 2 hands with MediaPipe
  - Prints which fingers are extended / curled
  - For 2-hand images: prints wrist distance (used by classify_sukuna threshold)
  - Saves an annotated copy alongside each source image

Usage
-----
  python scripts/inspect_gesture.py path/to/img1.jpg path/to/img2.png
  python scripts/inspect_gesture.py assets/*.jpg
  python scripts/inspect_gesture.py --live          # webcam mode — press Q to quit

The printed summary shows exactly which booleans to check in classifier.py.
"""
import argparse
import sys
import os

# ── allow imports from project root ──────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np

from src.gesture.detector import HandDetector
from src.gesture.classifier import (
    _finger_extended, _thumb_extended,
    WRIST,
    INDEX_TIP,  INDEX_MCP,
    MIDDLE_TIP, MIDDLE_MCP,
    RING_TIP,   RING_MCP,
    PINKY_TIP,  PINKY_MCP,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

LANDMARK_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # thumb
    (0,5),(5,6),(6,7),(7,8),       # index
    (0,9),(9,10),(10,11),(11,12),  # middle
    (0,13),(13,14),(14,15),(15,16),# ring
    (0,17),(17,18),(18,19),(19,20),# pinky
    (5,9),(9,13),(13,17),          # palm
]


def finger_states(lm: np.ndarray) -> dict[str, bool]:
    return {
        "Thumb":  _thumb_extended(lm),
        "Index":  _finger_extended(lm, INDEX_TIP,  INDEX_MCP),
        "Middle": _finger_extended(lm, MIDDLE_TIP, MIDDLE_MCP),
        "Ring":   _finger_extended(lm, RING_TIP,   RING_MCP),
        "Pinky":  _finger_extended(lm, PINKY_TIP,  PINKY_MCP),
    }


def draw_hand(frame: np.ndarray, hand: dict, label: str) -> np.ndarray:
    """Draw landmarks + connections + finger state labels on frame."""
    h, w = frame.shape[:2]
    lm = hand["landmarks"]

    # Connections
    for a, b in LANDMARK_CONNECTIONS:
        pt1 = (int(lm[a, 0] * w), int(lm[a, 1] * h))
        pt2 = (int(lm[b, 0] * w), int(lm[b, 1] * h))
        cv2.line(frame, pt1, pt2, (180, 180, 180), 1)

    # Landmark dots
    tip_indices = {4, 8, 12, 16, 20}
    for i in range(21):
        pt = (int(lm[i, 0] * w), int(lm[i, 1] * h))
        color = (0, 200, 255) if i in tip_indices else (200, 200, 200)
        cv2.circle(frame, pt, 4, color, -1)

    # Wrist label (hand side + finger states)
    states = finger_states(lm)
    ext = [name[0] for name, val in states.items() if val]  # e.g. ["I","M"]
    text = f"{hand['handedness']} | {','.join(ext) if ext else 'fist'}"
    wx, wy = int(lm[WRIST, 0] * w), int(lm[WRIST, 1] * h)
    cv2.putText(frame, text, (wx - 30, wy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 128), 1, cv2.LINE_AA)

    return frame


def analyse_hands(hands: list[dict]) -> None:
    """Print formatted finger-state report to stdout."""
    if not hands:
        print("  [no hands detected]")
        return

    for i, hand in enumerate(hands):
        lm = hand["landmarks"]
        states = finger_states(lm)
        print(f"  Hand {i+1} ({hand['handedness']})")
        for name, val in states.items():
            bar = "█ extended" if val else "░ curled"
            print(f"    {name:<7} {bar}")

    if len(hands) >= 2:
        lm0 = hands[0]["landmarks"]
        lm1 = hands[1]["landmarks"]
        dist = float(np.linalg.norm(lm0[WRIST, :2] - lm1[WRIST, :2]))
        print(f"\n  Wrist distance (normalised): {dist:.3f}")
        hint = "close enough" if dist <= 0.22 else f"too far — raise _PRAYER_WRIST_DIST above {dist:.2f}"
        print(f"  For classify_sukuna threshold 0.22: {hint}")


def annotate_and_save(src_path: str, frame: np.ndarray, hands: list[dict]) -> str:
    for h in hands:
        frame = draw_hand(frame, h, h["handedness"])
    base, ext = os.path.splitext(src_path)
    out_path = base + "_inspect" + ext
    cv2.imwrite(out_path, frame)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Image mode
# ─────────────────────────────────────────────────────────────────────────────

def process_images(paths: list[str]) -> None:
    with HandDetector() as det:
        for path in paths:
            frame = cv2.imread(path)
            if frame is None:
                print(f"[WARN] Cannot read: {path}")
                continue

            hands = det.process(frame)
            print(f"\n{'='*60}")
            print(f"Image: {path}")
            print(f"Hands detected: {len(hands)}")
            analyse_hands(hands)

            out = annotate_and_save(path, frame.copy(), hands)
            print(f"Annotated → {out}")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# Live (webcam) mode
# ─────────────────────────────────────────────────────────────────────────────

def run_live(camera: int) -> None:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera}")
        return

    print("Live gesture inspector — press Q to quit, S to snapshot.")

    with HandDetector() as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = det.process(frame)

            disp = frame.copy()
            for h in hands:
                disp = draw_hand(disp, h, h["handedness"])

            # Wrist distance overlay
            if len(hands) >= 2:
                h_px, w_px = disp.shape[:2]
                lm0 = hands[0]["landmarks"]
                lm1 = hands[1]["landmarks"]
                dist = float(np.linalg.norm(lm0[WRIST, :2] - lm1[WRIST, :2]))
                cv2.putText(disp, f"wrist dist: {dist:.3f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv2.LINE_AA)

            cv2.imshow("Gesture Inspector — Q quit  S snapshot", disp)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("s"):
                snap = "snapshot_inspect.jpg"
                cv2.imwrite(snap, disp)
                print(f"\nSnapshot saved: {snap}")
                print(f"Hands detected: {len(hands)}")
                analyse_hands(hands)

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect reference images to extract gesture finger-state rules."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("images", nargs="*", metavar="IMAGE",
                       help="One or more image paths to analyse.")
    group.add_argument("--live", action="store_true",
                       help="Open webcam for live inspection.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index for --live mode (default: 0).")
    args = parser.parse_args()

    if args.live:
        run_live(args.camera)
    elif args.images:
        process_images(args.images)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
