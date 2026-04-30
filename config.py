"""
Central configuration for the Driver Fatigue Detection System.
All tunable thresholds and paths live here.
"""
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "assets", "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

EYE_MODEL_PATH = os.path.join(MODELS_DIR, "eye_classifier.pth")
YAWN_MODEL_PATH = os.path.join(MODELS_DIR, "yawn_classifier.pth")

# MediaPipe Tasks API model bundles (downloaded by scripts/download_models.py)
HAND_LANDMARKER_MODEL = os.path.join(MODELS_DIR, "hand_landmarker.task")
FACE_LANDMARKER_MODEL = os.path.join(MODELS_DIR, "face_landmarker.task")

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0          # 0 = default webcam; change for external camera
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30

# ---------------------------------------------------------------------------
# Gesture activation
# ---------------------------------------------------------------------------
# Gestures the user must perform IN ORDER to activate the system.
#
# ── Available gesture labels (change GESTURE_SEQUENCE to any combination) ──
#   "open_palm"   – all fingers spread open
#   "peace"       – index + middle extended (V sign)
#   "thumbs_up"   – thumb up, other fingers folded
#   "fist"        – all fingers folded
#   "one"         – index finger only (pointing)
#   "three"       – index + middle + ring extended
#   "call"        – thumb + pinky extended (phone sign)
# ──────────────────────────────────────────────────────────────────────────
GESTURE_SEQUENCE = ["thumbs_up", "peace"]

# Total time window (seconds) in which the sequence must be completed.
GESTURE_TIMEOUT_SEC = 10.0

# Minimum number of consecutive frames a gesture must be held to be registered.
GESTURE_HOLD_FRAMES = 8

# ---------------------------------------------------------------------------
# Classical fatigue thresholds
# ---------------------------------------------------------------------------
# Eye Aspect Ratio — below this value the eye is considered closed.
EAR_THRESHOLD = 0.25

# Mouth Aspect Ratio — above this value a yawn is detected.
MAR_THRESHOLD = 0.60

# PERCLOS: proportion of frames (over rolling window) where EAR < threshold
# that triggers a drowsiness alert.
PERCLOS_WINDOW_SEC = 60      # rolling window length in seconds
PERCLOS_THRESHOLD = 0.20     # 20 % eye closure → drowsy

# Consecutive frames below EAR_THRESHOLD to trigger a microsleep alert
# (separate from PERCLOS, catches long single closures).
MICROSLEEP_FRAMES = 15       # ~0.5 s at 30 fps

# Consecutive frames where MAR > MAR_THRESHOLD before a yawn is confirmed.
# Higher = less sensitive to brief mouth opens (e.g. speaking).
YAWN_FRAMES = 12             # ~0.4 s at 30 fps

# Consecutive frames a hand must stay near the mouth to count as a covered yawn.
HAND_MOUTH_FRAMES = 12       # ~0.4 s at 30 fps

# Number of frames over which the final fatigue score is averaged.
# Prevents single-frame spikes from triggering the alert.
FATIGUE_SMOOTH_FRAMES = 90   # ~3 s at 30 fps

# Score must drop BELOW this to clear an active alert (hysteresis).
# Set lower than FATIGUE_ALERT_THRESHOLD so the alarm doesn't flicker.
FATIGUE_CLEAR_THRESHOLD = 0.40

# Minimum seconds an alert must stay active before it can be cleared.
# Prevents the alarm from dismissing the instant a microsleep ends.
ALERT_MIN_DURATION_SEC = 2.0

# Head pose thresholds (degrees)
HEAD_PITCH_THRESHOLD = 20    # forward nod (chin down) beyond this = fatigue
HEAD_YAW_THRESHOLD = 30      # side turn
HEAD_ROLL_THRESHOLD = 20     # tilt

# Consecutive frames with abnormal head pose before triggering alert
HEAD_POSE_FRAMES = 20

# ---------------------------------------------------------------------------
# Deep learning pipeline
# ---------------------------------------------------------------------------
DL_IMAGE_SIZE = 64           # input resolution fed to CNN classifiers
DL_CONFIDENCE_THRESHOLD = 0.70   # probability above which DL label is accepted
DL_DEVICE = "cpu"            # "cpu" | "cuda" — set to "cuda" if GPU available
# Frames over which DL probabilities are averaged to smooth noisy per-frame outputs.
DL_SMOOTH_FRAMES = 30        # ~1 s at 30 fps

# ---------------------------------------------------------------------------
# Fusion (classical + DL)
# ---------------------------------------------------------------------------
# Weighted sum: final_score = w_classical * classical_score + w_dl * dl_score
FUSION_WEIGHT_CLASSICAL = 0.5
FUSION_WEIGHT_DL = 0.5

# Final fused score above this triggers ALERT state.
FATIGUE_ALERT_THRESHOLD = 0.65

# ---------------------------------------------------------------------------
# Alert
# ---------------------------------------------------------------------------
ALERT_SOUND_FILE = os.path.join(BASE_DIR, "assets", "alert.mp3")
# Minimum seconds between repeated audio alerts (avoid constant beeping)
ALERT_COOLDOWN_SEC = 5.0

# ---------------------------------------------------------------------------
# UI / Overlay
# ---------------------------------------------------------------------------
FONT_SCALE = 0.6
OVERLAY_ALPHA = 0.4          # transparency of HUD background panels

# State colours (BGR)
COLOR_INACTIVE = (128, 128, 128)
COLOR_ACTIVATING = (0, 165, 255)
COLOR_ACTIVE = (0, 200, 0)
COLOR_ALERT = (0, 0, 220)

# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
COLLECT_CLIP_DURATION_SEC = 30   # length of each recorded clip
