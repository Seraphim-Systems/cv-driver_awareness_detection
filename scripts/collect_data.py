"""
In-car data collection tool.

Records labelled image crops (eye and mouth regions) from the webcam.
Run from the project root:

    python scripts/collect_data.py --label eye_open   --duration 60
    python scripts/collect_data.py --label eye_closed --duration 60
    python scripts/collect_data.py --label yawning    --duration 30
    python scripts/collect_data.py --label not_yawning --duration 60

Labels are mapped to output directories automatically.
Press Q to stop early.
"""
import argparse
import os
import sys
import time

import cv2

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from src.video_capture import VideoCapture
from src.fatigue.landmarks import FaceMeshDetector, LEFT_EYE, RIGHT_EYE, MOUTH_MAR

# ── Label → output directory mapping ────────────────────────────────────────
LABEL_MAP = {
    "eye_open":    os.path.join(config.PROCESSED_DATA_DIR, "eye", "open"),
    "eye_closed":  os.path.join(config.PROCESSED_DATA_DIR, "eye", "closed"),
    "yawning":     os.path.join(config.PROCESSED_DATA_DIR, "yawn", "yawning"),
    "not_yawning": os.path.join(config.PROCESSED_DATA_DIR, "yawn", "not_yawning"),
    # Talking samples are stored alongside not_yawning so the binary classifier
    # learns to distinguish genuine yawns from open-mouth speech.
    "talking":     os.path.join(config.PROCESSED_DATA_DIR, "yawn", "not_yawning"),
}


def _crop(frame, pts, pad=0.35):
    h_f, w_f = frame.shape[:2]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    dw, dh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - pad * dw))
    y1 = max(0, int(y1 - pad * dh))
    x2 = min(w_f, int(x2 + pad * dw))
    y2 = min(h_f, int(y2 + pad * dh))
    return frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None


def collect(label: str, duration: float, every_n: int = 3) -> None:
    out_dir = LABEL_MAP.get(label)
    if out_dir is None:
        print(f"Unknown label '{label}'. Choose from: {list(LABEL_MAP)}")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    detector = FaceMeshDetector()
    saved = 0
    frame_idx = 0

    print(f"\n[Collector] Label: {label}")
    print(f"[Collector] Output: {out_dir}")
    print(f"[Collector] Duration: {duration}s — press Q to stop early\n")

    with VideoCapture() as cap:
        start = time.monotonic()
        while (time.monotonic() - start) < duration:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            face = detector.process(frame)

            # Show live preview
            preview = frame.copy()
            cv2.putText(preview, f"Label: {label}  saved={saved}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            remaining = duration - (time.monotonic() - start)
            cv2.putText(preview, f"Time left: {remaining:.1f}s",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("Data Collector — Q to quit", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if face is None or frame_idx % every_n != 0:
                continue

            lm = face["landmarks_px"]
            is_eye = label.startswith("eye")
            crops = []
            if is_eye:
                crops = [_crop(frame, lm[LEFT_EYE]), _crop(frame, lm[RIGHT_EYE])]
            else:
                crops = [_crop(frame, face["mouth_mar"], pad=0.2)]

            for crop in crops:
                if crop is not None and crop.size > 0:
                    ts = int(time.time() * 1000)
                    fname = os.path.join(out_dir, f"{ts}_{saved}.jpg")
                    cv2.imwrite(fname, crop)
                    saved += 1

    detector.close()
    cv2.destroyAllWindows()
    print(f"\n[Collector] Done. Saved {saved} crops to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect labelled face crop data.")
    parser.add_argument("--label",    required=True, choices=list(LABEL_MAP))
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Recording duration in seconds (default: 60)")
    parser.add_argument("--every-n",  type=int,   default=3,
                        help="Save one crop every N frames (default: 3)")
    args = parser.parse_args()
    collect(args.label, args.duration, args.every_n)
