"""
Batch frame extractor — auto-detects labels from video filenames.

Scans a source directory for video files, maps each filename to the correct
label using prefix matching, and routes the extracted crops into the standard
processed-data folders.

Filename → label mapping
------------------------
  Closed_Eyes*  →  eye_closed   →  assets/data/processed/eye/closed/
  Open_Eyes*    →  eye_open     →  assets/data/processed/eye/open/
  Yawning*      →  yawning      →  assets/data/processed/yawn/yawning/
  Talking*      →  not_yawning  →  assets/data/processed/yawn/not_yawning/

Usage
-----
# Process all videos in assets/ (default)
    python scripts/batch_extract.py

# Custom source folder
    python scripts/batch_extract.py --video-dir path/to/videos

# Extract every 3rd frame instead of every 5th
    python scripts/batch_extract.py --every-n 3

# No preview window (faster)
    python scripts/batch_extract.py --no-preview
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.extract_frames import extract_video, LABEL_MAP, VIDEO_EXTS

# ---------------------------------------------------------------------------
# Filename-prefix → label mapping (case-insensitive prefix match)
# ---------------------------------------------------------------------------
PREFIX_MAP = [
    ("closed_eyes", "eye_closed"),
    ("open_eyes",   "eye_open"),
    ("yawning",     "yawning"),
    ("talking",     "not_yawning"),
]

# For yawning videos we want BOTH a yawning crop AND a not_yawning crop in the
# same pass (the mouth is open — label it yawning; but we still record the face
# as "not alert" context).  Set to None to skip secondary crop.
YAWNING_ALSO: str | None = None   # change to "not_yawning" if you want dual crop


def _detect_label(filename: str) -> str | None:
    """Return the label string for *filename*, or None if unrecognised."""
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    for prefix, label in PREFIX_MAP:
        if stem.startswith(prefix):
            return label
    return None


def batch_extract(
    video_dir: str,
    every_n: int = 5,
    show: bool = True,
) -> None:
    videos = [
        os.path.join(video_dir, f)
        for f in sorted(os.listdir(video_dir))
        if os.path.splitext(f)[1].lower() in VIDEO_EXTS
    ]

    if not videos:
        print(f"[Batch] No video files found in: {video_dir}")
        sys.exit(1)

    # Group by detected label so we can give a clear summary
    groups: dict[str, list[str]] = {}
    skipped: list[str] = []
    for v in videos:
        label = _detect_label(v)
        if label is None:
            skipped.append(os.path.basename(v))
        else:
            groups.setdefault(label, []).append(v)

    if skipped:
        print(f"[Batch] WARNING — could not detect label for: {skipped}")
        print(f"        Recognised prefixes: "
              f"{[p for p, _ in PREFIX_MAP]}")

    print(f"\n[Batch] Videos to process:")
    for label, paths in groups.items():
        out = LABEL_MAP[label]
        print(f"  {label:15s} ({len(paths)} video(s))  ->  {out}")
    print()

    total_saved = 0
    for label, paths in groups.items():
        for video_path in paths:
            saved = extract_video(video_path, label, YAWNING_ALSO if label == "yawning" else None, every_n, show)
            total_saved += saved

    cv2.destroyAllWindows()
    print(f"\n[Batch] Done -- total crops saved: {total_saved}")
    print(f"[Batch] Output directories:")
    for label, out in LABEL_MAP.items():
        n = len([f for f in os.listdir(out) if f.endswith(".jpg")]) if os.path.isdir(out) else 0
        print(f"  {label:15s}  {out}  ({n} images)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch extract labelled crops from all videos in a folder."
    )
    parser.add_argument(
        "--video-dir", type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "assets"),
        help="Folder containing labelled video files (default: assets/)",
    )
    parser.add_argument(
        "--every-n", type=int, default=5,
        help="Save one crop every N frames (default: 5)",
    )
    parser.add_argument(
        "--no-preview", action="store_true",
        help="Skip the preview window (faster on headless machines)",
    )
    args = parser.parse_args()

    batch_extract(
        video_dir=os.path.abspath(args.video_dir),
        every_n=args.every_n,
        show=not args.no_preview,
    )
