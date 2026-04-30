"""
Extract labelled face crops from pre-recorded video files.

Use this instead of collect_data.py when you already have video recordings.
Processes every Nth frame, detects face landmarks, and saves eye/mouth crops
into the same processed directories used by the training pipeline.

Usage
-----
# Single video
python scripts/extract_frames.py --video data/raw/drowsy/alice.mp4 --label eye_closed
python scripts/extract_frames.py --video data/raw/drowsy/alice.mp4 --label yawning

# Whole directory of videos for one label
python scripts/extract_frames.py --video-dir data/raw/drowsy/ --label eye_closed

# Both eye and yawn crops from the same video in one pass
python scripts/extract_frames.py --video data/raw/drowsy/bob.mp4 --label eye_closed --also-yawn yawning

Available labels: eye_open, eye_closed, yawning, not_yawning, talking
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from src.fatigue.landmarks import FaceMeshDetector, LEFT_EYE, RIGHT_EYE, MOUTH_MAR

LABEL_MAP = {
    "eye_open":    os.path.join(config.PROCESSED_DATA_DIR, "eye", "open"),
    "eye_closed":  os.path.join(config.PROCESSED_DATA_DIR, "eye", "closed"),
    "yawning":     os.path.join(config.PROCESSED_DATA_DIR, "yawn", "yawning"),
    "not_yawning": os.path.join(config.PROCESSED_DATA_DIR, "yawn", "not_yawning"),
    "talking":     os.path.join(config.PROCESSED_DATA_DIR, "yawn", "not_yawning"),
}

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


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


def extract_video(
    video_path: str,
    label: str,
    also_yawn_label: str | None = None,
    every_n: int = 5,
    show: bool = True,
) -> int:
    """
    Extract crops from a single video file.

    Parameters
    ----------
    video_path      : path to the .mp4 / .avi / etc. file
    label           : primary label (determines which region is cropped)
    also_yawn_label : if provided, also extract mouth crops with this label
                      in the same pass (useful for drowsy videos)
    every_n         : extract one frame every N frames (default 5 ≈ 6fps @ 30fps)
    show            : show preview window while processing

    Returns saved crop count.
    """
    out_dir = LABEL_MAP.get(label)
    if out_dir is None:
        print(f"Unknown label '{label}'. Choose from: {list(LABEL_MAP)}")
        sys.exit(1)
    os.makedirs(out_dir, exist_ok=True)

    yawn_dir = None
    if also_yawn_label:
        yawn_dir = LABEL_MAP.get(also_yawn_label)
        if yawn_dir is None:
            print(f"Unknown --also-yawn label '{also_yawn_label}'.")
            sys.exit(1)
        os.makedirs(yawn_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Extract] Cannot open video: {video_path}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = total_frames / fps_vid
    print(f"\n[Extract] {os.path.basename(video_path)} | "
          f"{total_frames} frames | {duration:.1f}s | label={label}")

    detector = FaceMeshDetector()
    saved = 0
    frame_idx = 0
    is_eye = label.startswith("eye")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        if frame_idx % every_n != 0:
            continue

        face = detector.process(frame)

        if show:
            preview = frame.copy()
            pct = frame_idx / max(total_frames, 1) * 100
            cv2.putText(preview, f"{label}  saved={saved}  {pct:.0f}%",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Frame Extractor — Q to skip video", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if face is None:
            continue

        lm = face["landmarks_px"]

        # Primary crops (eye or mouth depending on label)
        crops = []
        if is_eye:
            crops = [
                (_crop(frame, lm[LEFT_EYE]),  out_dir),
                (_crop(frame, lm[RIGHT_EYE]), out_dir),
            ]
        else:
            crops = [(_crop(frame, face["mouth_mar"], pad=0.2), out_dir)]

        # Optional combined yawn extraction
        if yawn_dir is not None and not is_eye:
            pass  # already covered above
        elif yawn_dir is not None:
            crops.append((_crop(frame, face["mouth_mar"], pad=0.2), yawn_dir))

        for crop, dst in crops:
            if crop is not None and crop.size > 0:
                ts = int(time.time() * 1000)
                fname = os.path.join(dst, f"{ts}_{saved}.jpg")
                cv2.imwrite(fname, crop)
                saved += 1

    cap.release()
    detector.close()
    print(f"[Extract] Done — saved {saved} crops from {os.path.basename(video_path)}")
    return saved


def extract_directory(
    video_dir: str,
    label: str,
    also_yawn_label: str | None = None,
    every_n: int = 5,
    show: bool = True,
) -> None:
    videos = [
        os.path.join(video_dir, f)
        for f in sorted(os.listdir(video_dir))
        if os.path.splitext(f)[1].lower() in VIDEO_EXTS
    ]
    if not videos:
        print(f"[Extract] No video files found in {video_dir}")
        sys.exit(1)

    print(f"[Extract] Found {len(videos)} videos in {video_dir}")
    total = 0
    for v in videos:
        total += extract_video(v, label, also_yawn_label, every_n, show)

    cv2.destroyAllWindows()
    print(f"\n[Extract] Finished. Total crops saved: {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract labelled face crops from video files."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video",     type=str, help="Path to a single video file")
    src.add_argument("--video-dir", type=str, help="Directory of video files")

    parser.add_argument("--label", required=True, choices=list(LABEL_MAP),
                        help="Label for the primary crop (eye region or mouth region)")
    parser.add_argument("--also-yawn", type=str, default=None,
                        choices=list(LABEL_MAP),
                        help="Also extract mouth crops with this label in the same pass")
    parser.add_argument("--every-n", type=int, default=5,
                        help="Save one crop every N frames (default: 5)")
    parser.add_argument("--no-preview", action="store_true",
                        help="Skip the preview window (faster on headless machines)")
    args = parser.parse_args()

    show = not args.no_preview

    if args.video:
        extract_video(args.video, args.label, args.also_yawn, args.every_n, show)
        cv2.destroyAllWindows()
    else:
        extract_directory(args.video_dir, args.label, args.also_yawn, args.every_n, show)
