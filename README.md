# Driver Fatigue Detection System

Real-time driver drowsiness detection using a webcam, facial landmarks, and a two-layer pipeline:

- **Classical pipeline** — EAR (eye closure), MAR (yawn), PERCLOS (prolonged closure), head-pose estimation
- **DL pipeline** (optional) — MobileNetV2 eye and yawn classifiers fused with the classical score

The system stays dormant until you activate it with a two-step hand gesture, then monitors continuously and sounds an alarm when fatigue is detected.

---

## Requirements

- Python 3.10 or 3.13
- A camera — built-in webcam, USB camera, or any phone running a camera-streaming app (DroidCam, EpocCam, IP Webcam, Camo, etc.)

---

## Installation

### Option A — pip (virtual environment)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Option B — Conda

```bash
conda env create -f environment.yml
conda activate fatigue-detection
```

### Download MediaPipe models (one-time, ~11 MB)

```bash
python scripts/download_models.py
```

This downloads `face_landmarker.task` and `hand_landmarker.task` into `models/`.

---

## Running

```bash
python main.py
```

If multiple cameras are detected the program will list them and ask you to choose. You can also specify the source directly:

```bash
# Built-in or USB camera by index
python main.py --camera 0
python main.py --camera 1

# Phone or IP camera via stream URL
#   DroidCam (USB or Wi-Fi):   http://192.168.x.x:4747/video
#   IP Webcam (Android):       http://192.168.x.x:8080/video
#   Camo (iPhone via USB):     treated as a standard webcam index
#   RTSP source:               rtsp://user:pass@192.168.x.x:554/stream
python main.py --camera http://192.168.1.42:8080/video

# Classical pipeline only (no trained models required)
python main.py --classical-only

# Disable audio alert
python main.py --no-audio
```

Press **Q** in the video window to quit.

---

## Activation gesture

The system starts **INACTIVE**. To begin fatigue monitoring:

1. Hold a **thumbs-up** in front of the camera until the progress bar fills (~8 frames, ~0.3 s).
2. Switch to a **peace sign (V)** and hold it the same way.

Both gestures must be completed within **10 seconds** of each other. Intermediate shapes between the two gestures are fine — only a full timeout will cancel the sequence. Once activated, the overlay switches to **ACTIVE** (green) and monitoring begins.

### Alert states

| State | Colour | Meaning |
|---|---|---|
| INACTIVE | Grey | Waiting for activation gesture |
| ACTIVATING | Orange | Thumbs-up recognised, waiting for peace sign |
| ACTIVE | Green | Fatigue monitoring running |
| ALERT | Red | Fatigue detected — audio alarm playing |

The alarm clears automatically once the fatigue score drops below the clear threshold and at least 2 seconds have passed.

---

## How fatigue is detected

### Classical pipeline (always active)

| Signal | Trigger |
|---|---|
| Microsleep | Eyes closed for ≥ 15 consecutive frames (~0.5 s) |
| Yawn (MAR) | Mouth open beyond threshold for ≥ 12 frames |
| Yawn (hand) | Hand detected in front of mouth for ≥ 12 frames |
| Head droop | Pitch / yaw / roll beyond threshold for ≥ 20 frames |
| PERCLOS | > 20% eye closure in the last 60 seconds |

Any of the first four trigger the alarm **immediately** (direct trigger). PERCLOS contributes to the rolling fatigue score.

### DL pipeline (when models are trained)

Two MobileNetV2 classifiers run on eye and mouth crops extracted from the face mesh. Their probabilities are smoothed over 30 frames and fused 50/50 with the classical score. The final fused score triggers the alarm when it exceeds 0.65.

---

## Training the DL classifiers

### 1 — Collect data

Record eye and mouth crops from inside your vehicle. Each command saves images to `assets/data/processed/`:

```bash
python scripts/collect_data.py --label eye_open    --duration 60
python scripts/collect_data.py --label eye_closed  --duration 60
python scripts/collect_data.py --label yawning     --duration 60
python scripts/collect_data.py --label not_yawning --duration 60
```

Aim for ≥ 300 images per class. Use `--camera N` if your data-collection camera differs from the default.

### 2 — Train

```bash
python scripts/train.py --task eye  --epochs 50 --batch-size 32
python scripts/train.py --task yawn --epochs 50 --batch-size 32
```

Checkpoints are saved to `models/eye_classifier.pth` and `models/yawn_classifier.pth`. Re-run `python main.py` — the DL pipeline activates automatically once both files exist.

---

## Offline evaluation

Place short video clips (~2 min each) into:

```
data/raw/alert/   ← alert driver
data/raw/drowsy/  ← drowsy driver
```

Then run:

```bash
python scripts/evaluate.py --save-plots results/
```

Outputs: `results/metrics.json`, confusion matrix PNG, score distribution PNG, per-frame CSV.

---

## Analysis notebooks

```bash
jupyter notebook notebooks/
```

| Notebook | Purpose |
|---|---|
| `eda.ipynb` | Dataset distribution, sample grids, pixel statistics |
| `training_curves.ipynb` | Loss / accuracy curves per epoch |
| `evaluation.ipynb` | ROC curve, confusion matrix, threshold sensitivity |

---

## Configuration

All thresholds are in `config.py`. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `GESTURE_SEQUENCE` | `["thumbs_up", "peace"]` | Activation gesture order |
| `GESTURE_TIMEOUT_SEC` | `10.0` | Max seconds between gesture steps |
| `GESTURE_HOLD_FRAMES` | `8` | Frames a gesture must be held |
| `EAR_THRESHOLD` | `0.25` | Eye aspect ratio below which eye is closed |
| `MAR_THRESHOLD` | `0.60` | Mouth aspect ratio above which mouth is open |
| `MICROSLEEP_FRAMES` | `15` | Consecutive closed frames → microsleep |
| `YAWN_FRAMES` | `12` | Consecutive open-mouth frames → yawn |
| `HAND_MOUTH_FRAMES` | `12` | Consecutive hand-near-mouth frames → covered yawn |
| `HEAD_POSE_FRAMES` | `20` | Consecutive abnormal-pose frames → head droop |
| `PERCLOS_THRESHOLD` | `0.20` | 20% eye closure rate → drowsy |
| `FATIGUE_ALERT_THRESHOLD` | `0.65` | Fused score that triggers ALERT |
| `FATIGUE_CLEAR_THRESHOLD` | `0.40` | Score below which ALERT can clear |
| `ALERT_MIN_DURATION_SEC` | `2.0` | Minimum ALERT duration before it can clear |
| `DL_SMOOTH_FRAMES` | `30` | DL probability smoothing window |

---

## Project structure

```
config.py               — all tunable parameters
main.py                 — real-time entry point
requirements.txt
environment.yml
assets/
  alert.mp3             — alarm sound
  data/processed/
    eye/{open,closed}/  — eye crops for training
    yawn/{yawning,not_yawning}/
data/
  raw/{alert,drowsy}/   — evaluation video clips
models/                 — .pth checkpoints + .task MediaPipe bundles
notebooks/              — EDA, training curves, evaluation
results/                — evaluation outputs
scripts/
  collect_data.py       — record training crops
  train.py              — train eye / yawn classifier
  evaluate.py           — offline metrics
  download_models.py    — fetch MediaPipe bundles
src/
  state_machine.py
  video_capture.py
  gesture/              classifier, detector, sequence
  fatigue/              ear, mar, perclos, head_pose,
                        landmarks, classical_pipeline, dl_pipeline
  models/               mobilenet.py (MobileNetV2 wrapper)
  data/                 dataset.py (augmentation + DataLoader)
  ui/                   overlay.py, alert.py
  evaluation/           metrics.py
```
