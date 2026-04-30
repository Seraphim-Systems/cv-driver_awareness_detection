Docker notes
------------

Build the image:

```bash
docker build -t cv-driver-detect:dev .
```

Run the container (exposes the websocket server on port 8000):

```bash
docker run --rm -p 8000:8000 cv-driver-detect:dev
```

How to use
- Connect a websocket client to `ws://<host>:8000/ws` and send a JSON message:

```json
{"image": "<base64-encoded-jpeg-or-png>"}
```

The server will reply with a JSON result. The provided scaffold is intentionally
minimal — extend `server/app.py` to run face/hand detectors (from `src/`) and
to stream detection results back to clients.

Notes
- Large packages such as `torch` and `mediapipe` are installed by default from
  `requirements.txt`. You can reduce image size by using a smaller base image
  or creating a build stage to compile wheels separately.
