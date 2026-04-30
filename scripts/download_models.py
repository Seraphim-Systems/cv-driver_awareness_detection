"""
Download the MediaPipe Tasks model bundles required for hand and face detection.

These files are needed because mediapipe 0.10+ uses the Tasks API
which requires pre-downloaded .task model files.

Usage
-----
    python scripts/download_models.py
"""
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

MODELS = {
    config.HAND_LANDMARKER_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    config.FACE_LANDMARKER_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
}


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {os.path.basename(dest)} ...", end=" ", flush=True)

    def _progress(block_count, block_size, total_size):
        if total_size > 0:
            pct = block_count * block_size / total_size * 100
            print(f"\r  {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    size_mb = os.path.getsize(dest) / 1_048_576
    print(f"\r  Done — {size_mb:.1f} MB saved to {dest}")


if __name__ == "__main__":
    all_present = all(os.path.exists(p) for p in MODELS)
    if all_present:
        print("All model files already present:")
        for p in MODELS:
            print(f"  {p}")
        sys.exit(0)

    for dest, url in MODELS.items():
        if os.path.exists(dest):
            print(f"  {os.path.basename(dest)}: already exists, skipping")
        else:
            _download(url, dest)

    print("\nAll model files ready.")
