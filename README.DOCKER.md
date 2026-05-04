# Docker Deployment Guide

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- The four model files present in `models/`:
  - `models/eye_classifier.pth`
  - `models/yawn_classifier.pth`
  - `models/face_landmarker.task`
  - `models/hand_landmarker.task`

  If the `.task` files are missing, run: `python scripts/download_models.py`  
  If the `.pth` files are missing, train the classifiers first: `python scripts/train.py`

---

## Quick Start (recommended)

```bash
# From the project root directory:
docker compose up --build
```

This builds the image and starts the server. On first run the build takes
5–10 minutes (downloading ~1.5 GB of Python packages). Subsequent starts
are fast because Docker caches the layer.

Open your browser and go to **http://localhost:8000**

Grant webcam permission when prompted — the browser handles your camera
locally; no video is stored or transmitted beyond your machine.

---

## How to Use the Web Interface

1. **Allow camera access** when your browser asks.
2. The page loads in **INACTIVE** state (grey banner).
3. **Activate monitoring** with the gesture sequence:
   - Hold a 👍 **Thumbs Up** until the step advances (~1 second)
   - Then hold a ✌️ **Peace Sign** (~1 second)
   - The system enters **ACTIVE** state (green banner)
4. **While ACTIVE**, sit naturally in front of the camera. The right-hand
   panel shows live metrics: EAR, MAR, PERCLOS, head pose, fatigue score.
5. If fatigue is detected the banner turns **ALERT** (red pulsing) and a
   full-screen overlay appears. The alert clears automatically once the
   fused fatigue score drops below 0.40 for at least 2 seconds.

---

## Running Without Compose (docker run)

```bash
# Build once
docker build -t cv-driver-detect:dev .

# Run (mount model files from host so the image stays lean)
docker run --rm -p 8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$(pwd)/assets:/app/assets:ro" \
  cv-driver-detect:dev
```

Windows PowerShell equivalent:
```powershell
docker run --rm -p 8000:8000 `
  -v "${PWD}\models:/app/models:ro" `
  -v "${PWD}\assets:/app/assets:ro" `
  cv-driver-detect:dev
```

---

## Accessing from Another Device (LAN / phone)

The browser's `getUserMedia` webcam API **requires either `localhost` or an
HTTPS origin**. Plain HTTP on a LAN IP (e.g. `http://192.168.x.x:8000`) will
silently fail to open the camera.

**Options to allow access from another device:**

1. **Use a reverse proxy with TLS** (nginx + self-signed cert, Caddy, Cloudflare Tunnel).
2. **Run behind a trusted CA cert** and serve over HTTPS.
3. For local testing on a phone: use Chrome's `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
   and add your server's LAN address.

---

## Configuration

All thresholds (EAR, MAR, PERCLOS, etc.) live in `config.py` — edit there
and rebuild the image to apply changes.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FATIGUE_ALERT_THRESHOLD` | 0.65 | Fused score that triggers ALERT |
| `FATIGUE_CLEAR_THRESHOLD` | 0.40 | Score below which ALERT clears |
| `EAR_THRESHOLD` | 0.25 | Eye aspect ratio below = eye closed |
| `MAR_THRESHOLD` | 0.60 | Mouth aspect ratio above = yawn |
| `PERCLOS_THRESHOLD` | 0.20 | >20% eye closure in rolling window |
| `GESTURE_SEQUENCE` | `["thumbs_up","peace"]` | Activation gestures |

---

## Checking Container Health

```bash
# See live logs
docker compose logs -f

# Check health status
docker compose ps

# Query the health endpoint directly
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "ok", "models_ready": true, "detectors_ready": true}
```

If `models_ready` is `false`, ensure `.pth` files exist in `models/` and
are mounted into the container.

---

## Stopping

```bash
docker compose down
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Camera permission denied | Browser security restriction | Use `localhost` not LAN IP; or add HTTPS |
| `models_ready: false` in health | `.pth` files missing or not mounted | Check `models/` dir; re-run with `-v` flag |
| `detectors_ready: false` | `.task` MediaPipe files missing | Run `python scripts/download_models.py` |
| Container exits immediately | Import error on startup | Check `docker compose logs` for traceback |
| Build fails on `torch` install | Network timeout | Retry; or increase Docker memory to 4 GB+ |
| Page loads but video is black | Webcam already in use by another app | Close other apps using the camera |

