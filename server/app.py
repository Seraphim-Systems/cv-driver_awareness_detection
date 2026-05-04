"""FastAPI WebSocket server for driver fatigue detection.

Runs the complete detection pipeline (classical + DL) in response to
base64-encoded webcam frames sent over WebSocket.  A DriverSession is
created per-connection and holds all per-user state (state machine,
gesture validator, classical pipeline, DL pipeline).

Routes
------
GET  /          → index.html (static web UI)
GET  /health    → {"status": "ok", "models_ready": bool}
WS   /ws        → detection WebSocket
"""

import asyncio
import base64
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import config
from src.fatigue.classical_pipeline import ClassicalPipeline
from src.fatigue.dl_pipeline import DLPipeline
from src.fatigue.landmarks import FaceMeshDetector
from src.gesture.classifier import classify as classify_gesture
from src.gesture.detector import HandDetector
from src.gesture.sequence import SequenceEvent, SequenceValidator
from src.models import load_binary_model
from src.state_machine import State, StateMachine

logger = logging.getLogger("server")

# ── Shared resources (loaded once at startup) ────────────────────────────────
_face_detector: FaceMeshDetector | None = None
_hand_detector: HandDetector | None = None
_eye_model = None
_yawn_model = None
_detector_lock: asyncio.Lock | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _face_detector, _hand_detector, _eye_model, _yawn_model, _detector_lock
    _detector_lock = asyncio.Lock()

    logger.info("Loading shared detectors and models…")
    try:
        _face_detector = FaceMeshDetector()
        logger.info("FaceMeshDetector ready.")
    except Exception as exc:
        logger.error("FaceMeshDetector failed to load: %s", exc)

    try:
        _hand_detector = HandDetector()
        logger.info("HandDetector ready.")
    except Exception as exc:
        logger.error("HandDetector failed to load: %s", exc)

    device = torch.device(config.DL_DEVICE)
    _eye_model = load_binary_model(config.EYE_MODEL_PATH, device)
    _yawn_model = load_binary_model(config.YAWN_MODEL_PATH, device)
    if _eye_model and _yawn_model:
        logger.info("DL model weights loaded.")
    else:
        logger.warning(
            "DL model weights not found — classical pipeline only. "
            "Train models with scripts/train.py or place .pth files in models/."
        )

    yield  # ── server is running ──

    if _face_detector:
        _face_detector.close()
    if _hand_detector:
        _hand_detector.close()
    logger.info("Server shutdown complete.")


app = FastAPI(lifespan=lifespan)

# ── Static files ──────────────────────────────────────────────────────────────
_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(_STATIC_DIR, "index.html"))


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "models_ready": _eye_model is not None and _yawn_model is not None,
        "detectors_ready": _face_detector is not None and _hand_detector is not None,
    })


# ── Per-connection session ────────────────────────────────────────────────────

class DriverSession:
    """Holds all per-user stateful components for one WebSocket connection."""

    def __init__(self) -> None:
        self.state_machine = StateMachine()
        self.seq_validator = SequenceValidator()
        # Assume ~10 fps for the WebSocket feed (browser throttled)
        self.classical_pipe = ClassicalPipeline(fps=10.0)
        # Inject the pre-loaded shared weights; graceful degradation if None.
        self.dl_pipe = DLPipeline(eye_model=_eye_model, yawn_model=_yawn_model)
        self.hand_mouth_counter: int = 0


# ── Helpers ───────────────────────────────────────────────────────────────────

def _decode_image(b64: str) -> np.ndarray:
    """Decode a base64 image string into a BGR numpy array (OpenCV convention)."""
    data = base64.b64decode(b64)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return np.array(img)[:, :, ::-1]  # RGB → BGR


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy types to Python-native types for JSON."""
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _hand_near_mouth(
    hand_lms: np.ndarray, mouth_pts: np.ndarray, frame_w: int, frame_h: int
) -> bool:
    """Return True if any hand landmark lies within a padded mouth bounding box."""
    mx1, my1 = float(mouth_pts[:, 0].min()), float(mouth_pts[:, 1].min())
    mx2, my2 = float(mouth_pts[:, 0].max()), float(mouth_pts[:, 1].max())
    pw, ph = (mx2 - mx1) * 0.6, (my2 - my1) * 0.6
    mx1 -= pw; mx2 += pw
    my1 -= ph; my2 += ph
    for lm in hand_lms:
        hx, hy = float(lm[0]) * frame_w, float(lm[1]) * frame_h
        if mx1 <= hx <= mx2 and my1 <= hy <= my2:
            return True
    return False


# ── WebSocket endpoint ────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session = DriverSession()
    logger.info("WebSocket connection opened.")
    try:
        while True:
            msg = await ws.receive_text()
            try:
                payload = json.loads(msg)
                b64 = payload.get("image")
                if not b64:
                    await ws.send_text(json.dumps({"error": "no image provided"}))
                    continue
                loop = asyncio.get_running_loop()
                frame = await loop.run_in_executor(None, _decode_image, b64)
            except Exception as exc:
                logger.debug("Bad payload: %s", exc)
                await ws.send_text(json.dumps({"error": "invalid payload"}))
                continue

            h, w = frame.shape[:2]
            result = await _process_frame(frame, w, h, session)
            await ws.send_text(json.dumps(_to_json_safe(result)))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected.")
    except Exception as exc:
        logger.exception("Unhandled WebSocket error: %s", exc)
    finally:
        session.classical_pipe.reset()


async def _process_frame(
    frame: np.ndarray, w: int, h: int, session: DriverSession
) -> dict:
    sm = session.state_machine
    seq = session.seq_validator
    loop = asyncio.get_running_loop()

    # ── Run shared detectors (serialized via asyncio.Lock) ───────────────────
    face_data = None
    hands: list = []
    async with _detector_lock:
        if _face_detector is not None:
            try:
                face_data = await loop.run_in_executor(
                    None, _face_detector.process, frame
                )
            except Exception as exc:
                logger.debug("Face detection error: %s", exc)
        if _hand_detector is not None:
            try:
                hands = await loop.run_in_executor(
                    None, _hand_detector.process, frame
                )
            except Exception as exc:
                logger.debug("Hand detection error: %s", exc)

    face_detected = face_data is not None
    hand_detected = bool(hands)

    current_gesture: str | None = None
    if hands:
        current_gesture = classify_gesture(hands[0]["landmarks"])

    classical_result: dict | None = None
    dl_result: dict | None = None
    fused_score: float = 0.0

    # ── INACTIVE / ACTIVATING — gesture branch ───────────────────────────────
    if not sm.is_active():
        if sm.is_inactive() and current_gesture == config.GESTURE_SEQUENCE[0]:
            sm.transition(State.ACTIVATING)

        event = seq.update(current_gesture)
        if event == SequenceEvent.COMPLETED:
            sm.transition(State.ACTIVE)
            session.classical_pipe.reset()
        elif event == SequenceEvent.FAILED:
            if sm.is_activating():
                sm.transition(State.INACTIVE)

    # ── ACTIVE / ALERT — fatigue detection branch ────────────────────────────
    else:
        if face_data is not None:
            classical_result = session.classical_pipe.process(face_data, w, h)
            cl_score = classical_result["fatigue_score"]

            dl_score = 0.0
            if session.dl_pipe.models_ready():
                dl_result = session.dl_pipe.process(frame, face_data)

            # Hand-near-mouth covered yawn detection
            near_mouth = any(
                _hand_near_mouth(hd["landmarks"], face_data["mouth_mar"], w, h)
                for hd in hands
            ) if hands else False
            if near_mouth:
                session.hand_mouth_counter += 1
            else:
                session.hand_mouth_counter = max(0, session.hand_mouth_counter - 1)
            yawn_by_hand = session.hand_mouth_counter >= config.HAND_MOUTH_FRAMES

            # Covered yawn: boost DL yawn probability when hand is persistently near mouth
            if yawn_by_hand and dl_result is not None:
                dl_result["yawn_prob"] = max(dl_result["yawn_prob"], 0.90)
                dl_result["yawn"] = True
                dl_result["fatigue_score"] = 0.6 * dl_result["eye_prob"] + 0.4 * dl_result["yawn_prob"]

            # Fused score (computed after any DL boost from covered yawn)
            if dl_result is not None:
                dl_score = dl_result["fatigue_score"]
                fused_score = (
                    config.FUSION_WEIGHT_CLASSICAL * cl_score
                    + config.FUSION_WEIGHT_DL * dl_score
                )
            else:
                fused_score = cl_score

            # State transitions — alert driven by fused score only
            if (
                fused_score >= config.FATIGUE_ALERT_THRESHOLD
            ) and not sm.is_alert():
                sm.transition(State.ALERT)
            elif (
                sm.is_alert()
                and fused_score < config.FATIGUE_CLEAR_THRESHOLD
                and sm.time_in_state() >= config.ALERT_MIN_DURATION_SEC
            ):
                sm.transition(State.ACTIVE)

    # ── Build response ────────────────────────────────────────────────────────
    return {
        "state": sm.state.name,
        "face_detected": face_detected,
        "hand_detected": hand_detected,
        "gesture_label": current_gesture,
        "gesture_step": seq.current_step,
        "gesture_total": seq.total_steps,
        "gesture_time_remaining": seq.time_remaining,
        # Classical pipeline outputs (None when not in ACTIVE/ALERT state)
        "ear": float(classical_result["ear"]) if classical_result else None,
        "mar": float(classical_result["mar"]) if classical_result else None,
        "perclos": float(classical_result["perclos"]) if classical_result else None,
        "microsleep": bool(classical_result["microsleep"]) if classical_result else None,
        "yawn": bool(classical_result["yawn"]) if classical_result else None,
        "head_abnormal": bool(classical_result["head_abnormal"]) if classical_result else None,
        "fatigue_score": float(classical_result["fatigue_score"]) if classical_result else None,
        # DL pipeline outputs (None when models not loaded or not in active state)
        "eye_prob": float(dl_result["eye_prob"]) if dl_result else None,
        "yawn_prob": float(dl_result["yawn_prob"]) if dl_result else None,
        "dl_fatigue_score": float(dl_result["fatigue_score"]) if dl_result else None,
        # Fused score (0 when not in active state)
        "fused_score": fused_score,
        "models_ready": _eye_model is not None and _yawn_model is not None,
    }


# ── Legacy dead code removed — see git history if needed ─────────────────────
# The original scaffold had a placeholder _pipeline + HTML stub; replaced above.

