"""Minimal FastAPI websocket server scaffold for detection model.

This provides a `/ws` websocket endpoint that accepts base64-encoded
JPEG/PNG frames (text messages) and responds with JSON results. It's
intentionally small so you can extend the handler to run detection
pipelines in `src/`.
"""

import base64
import io
import json
import logging
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from PIL import Image

from src.fatigue.dl_pipeline import DLPipeline

logger = logging.getLogger("server")
app = FastAPI()


HTML = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>WebSocket Test</title>
  </head>
  <body>
    <h2>WebSocket frame sender</h2>
    <p>Open browser console to interact.</p>
  </body>
  <script>
    console.log('WebSocket server ready at /ws');
  </script>
  </html>
"""


@app.get("/")
def index() -> HTMLResponse:
    return HTMLResponse(HTML)


# Create pipeline instance lazily on first connection so container can start
# even if models are missing; DLPipeline.models_ready() reports availability.
_pipeline: DLPipeline | None = None


def _get_pipeline() -> DLPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = DLPipeline()
    return _pipeline


def _decode_image(b64: str) -> np.ndarray:
    """Decode a base64 image string into a BGR numpy array (OpenCV style)."""
    data = base64.b64decode(b64)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.array(img)[:, :, ::-1]  # RGB -> BGR
    return arr


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    pipeline = _get_pipeline()
    try:
        while True:
            msg = await ws.receive_text()
            # Expect a JSON blob: {"image": "<base64>"}
            try:
                payload = json.loads(msg)
                b64 = payload.get("image")
                if not b64:
                    await ws.send_text(json.dumps({"error": "no image provided"}))
                    continue
                frame = _decode_image(b64)
            except Exception as exc:
                logger.exception("Bad message payload: %s", exc)
                await ws.send_text(json.dumps({"error": "invalid payload"}))
                continue

            if not pipeline.models_ready():
                # Inform client models aren't loaded yet
                await ws.send_text(json.dumps({"status": "models_not_ready"}))
                continue

            # Placeholder face_data - in a full server you'd run face/hand detectors
            face_data = {"landmarks_px": None, "mouth_mar": None}
            # The DL pipeline expects a bgr_frame and face_data; call and forward
            try:
                result = pipeline.process(frame, face_data)
                await ws.send_text(json.dumps({"result": result}))
            except Exception as exc:
                logger.exception("Detection error: %s", exc)
                await ws.send_text(json.dumps({"error": "detection_failed"}))
    except WebSocketDisconnect:
        logger.info("Websocket disconnected")
