"""
Driver Fatigue Detection System — main entry point.

Run:
    python main.py
    python main.py --camera 1        # use external camera
    python main.py --classical-only  # disable DL even if model exists
    python main.py --no-audio        # suppress audio alerts

Activation: show [thumbs_up → peace] to activate fatigue detection.
"""
import argparse
import logging
import time

import cv2

import config
from src.video_capture import VideoCapture
from src.state_machine import StateMachine, State
from src.gesture.detector import HandDetector
from src.gesture.classifier import classify as classify_gesture
from src.gesture.sequence import SequenceValidator, SequenceEvent
from src.fatigue.landmarks import FaceMeshDetector
from src.fatigue.classical_pipeline import ClassicalPipeline
from src.ui.overlay import draw_overlay
from src.ui.alert import AudioAlert

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("main")


def _detect_cameras(max_index: int = 8) -> list[int]:
    """Probe camera indices 0..max_index-1 and return those that open."""
    found: list[int] = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            found.append(i)
            cap.release()
    return found


def _select_camera(arg: str | None) -> int | str:
    """
    Resolve the camera source from the --camera CLI argument.

    - Numeric string or int  → use as device index.
    - URL-like string        → pass directly to cv2.VideoCapture
                               (RTSP, HTTP streams, phone apps such as
                               DroidCam / EpocCam / IP Webcam).
    - None (not specified)   → probe indices 0-7 and, if multiple cameras
                               are found, prompt the user to choose.
    """
    if arg is not None:
        try:
            return int(arg)
        except ValueError:
            # Treat as a URL / device path (e.g. /dev/video2, rtsp://...)
            return arg

    cameras = _detect_cameras()
    if not cameras:
        logger.error(
            "No cameras detected. Plug in a camera and retry, "
            "or pass a stream URL with --camera."
        )
        raise SystemExit(1)

    if len(cameras) == 1:
        logger.info("Auto-selected camera %d (only camera found).", cameras[0])
        return cameras[0]

    print("\nMultiple cameras detected:")
    for i, idx in enumerate(cameras):
        print(f"  [{i}] Camera index {idx}")
    print("  [U] Enter a URL / RTSP stream (phone apps, IP webcam, etc.)")
    while True:
        try:
            choice = input(
                f"Select camera (0–{len(cameras) - 1}) or paste a URL: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            logger.info("No selection; defaulting to camera 0.")
            return cameras[0]
        try:
            n = int(choice)
            if 0 <= n < len(cameras):
                return cameras[n]
        except ValueError:
            # Accept any non-empty string as a URL / device path
            if choice:
                return choice
        print(f"  Please enter a number between 0 and {len(cameras) - 1}, or a URL.")


def _hand_near_mouth(hand_lms, mouth_pts, frame_w: int, frame_h: int) -> bool:
    """Return True if any hand landmark lies within a padded mouth bounding box."""
    mx1 = float(mouth_pts[:, 0].min())
    my1 = float(mouth_pts[:, 1].min())
    mx2 = float(mouth_pts[:, 0].max())
    my2 = float(mouth_pts[:, 1].max())
    pw = (mx2 - mx1) * 0.6
    ph = (my2 - my1) * 0.6
    mx1 -= pw;  mx2 += pw
    my1 -= ph;  my2 += ph
    for lm in hand_lms:
        hx = float(lm[0]) * frame_w
        hy = float(lm[1]) * frame_h
        if mx1 <= hx <= mx2 and my1 <= hy <= my2:
            return True
    return False


def run(camera: int | str, classical_only: bool, no_audio: bool) -> None:
    # ── Component initialisation ─────────────────────────────────────────────
    state_machine  = StateMachine()
    hand_detector  = HandDetector()
    face_detector  = FaceMeshDetector()
    seq_validator  = SequenceValidator()
    classical_pipe = ClassicalPipeline()
    dl_pipe        = None
    if not classical_only:
        try:
            from src.fatigue.dl_pipeline import DLPipeline
            dl_pipe = DLPipeline()
        except Exception as exc:
            logger.warning("DL pipeline unavailable (%s). Running classical only.", exc)
    audio_alert = AudioAlert() if not no_audio else None

    if dl_pipe is not None and not dl_pipe.models_ready():
        logger.warning(
            "DL model weights not found in models/. "
            "Running classical pipeline only. Train models first with scripts/train.py"
        )

    # ── FPS tracking ─────────────────────────────────────────────────────────
    fps_buf: list[float] = []
    prev_t = time.monotonic()

    logger.info("Starting — show [thumbs_up → peace] to activate fatigue detection.")
    logger.info("Press Q in the video window to quit.")

    with VideoCapture(camera) as cap:
        hw_fps = cap.fps
        classical_pipe = ClassicalPipeline(fps=hw_fps)
        hand_mouth_counter: int = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                logger.error("Failed to read frame — camera disconnected?")
                break

            frame = cv2.flip(frame, 1)   # mirror image (natural for driver)
            h, w = frame.shape[:2]

            # ── FPS ──────────────────────────────────────────────────────────
            now    = time.monotonic()
            dt     = now - prev_t
            prev_t = now
            fps_buf.append(1.0 / dt if dt > 0 else hw_fps)
            if len(fps_buf) > 30:
                fps_buf.pop(0)
            fps = sum(fps_buf) / len(fps_buf)

            # ═══════════════════════════════════════════════════════════════
            # INACTIVE / ACTIVATING — gesture detection branch
            # ═══════════════════════════════════════════════════════════════
            current_gesture: str | None = None
            classical_result: dict | None = None
            dl_result: dict | None = None
            fused_score: float = 0.0

            if not state_machine.is_active():
                hands = hand_detector.process(frame)
                if hands:
                    current_gesture = classify_gesture(hands[0]["landmarks"])

                # Transition to ACTIVATING on the first step of the sequence
                if (state_machine.is_inactive()
                        and current_gesture == config.GESTURE_SEQUENCE[0]):
                    state_machine.transition(State.ACTIVATING)

                event = seq_validator.update(current_gesture)

                if event == SequenceEvent.COMPLETED:
                    logger.info("Gesture sequence completed — activating fatigue detection.")
                    state_machine.transition(State.ACTIVE)
                    classical_pipe.reset()

                elif event == SequenceEvent.FAILED:
                    logger.debug("Gesture sequence failed — reset.")
                    if state_machine.is_activating():
                        state_machine.transition(State.INACTIVE)

            # ═══════════════════════════════════════════════════════════════
            # ACTIVE / ALERT — fatigue detection branch
            # ═══════════════════════════════════════════════════════════════
            else:
                face = face_detector.process(frame)

                if face is not None:
                    classical_result = classical_pipe.process(face, w, h)
                    cl_score = classical_result["fatigue_score"]

                    dl_score = 0.0
                    if dl_pipe is not None and dl_pipe.models_ready():
                        dl_result = dl_pipe.process(frame, face)
                        if dl_result is not None:
                            dl_score = dl_result["fatigue_score"]
                            fused_score = (config.FUSION_WEIGHT_CLASSICAL * cl_score
                                           + config.FUSION_WEIGHT_DL       * dl_score)
                        else:
                            fused_score = cl_score
                    else:
                        fused_score = cl_score

                    # ── Hand-near-mouth yawn detection ─────────────────────
                    # Run the hand detector in the active state too so we can
                    # detect yawns where the driver covers their mouth.
                    hands_active = hand_detector.process(frame)
                    near_mouth = any(
                        _hand_near_mouth(hd["landmarks"], face["mouth_mar"], w, h)
                        for hd in hands_active
                    ) if hands_active else False
                    if near_mouth:
                        hand_mouth_counter += 1
                    else:
                        hand_mouth_counter = max(0, hand_mouth_counter - 1)
                    yawn_by_hand = hand_mouth_counter >= config.HAND_MOUTH_FRAMES

                    # ── State transitions with hysteresis ─────────────────
                    # Direct triggers: confirmed microsleep, sustained MAR yawn,
                    # hand-covered yawn, or sustained abnormal head pose each
                    # fire the alert immediately (bypassing the slow rolling score).
                    microsleep_now = classical_result.get("microsleep",    False)
                    yawn_now       = classical_result.get("yawn",          False)
                    head_droop_now = classical_result.get("head_abnormal", False)
                    direct_trigger = (
                        microsleep_now or yawn_now or yawn_by_hand or head_droop_now
                    )

                    # Move into ALERT only when not already there.
                    # Using `and not is_alert()` in the outer condition means that
                    # when already in ALERT the elif IS evaluated even if direct_trigger
                    # is still True — this was the root cause of alerts never clearing.
                    if (fused_score >= config.FATIGUE_ALERT_THRESHOLD or direct_trigger) \
                            and not state_machine.is_alert():
                        state_machine.transition(State.ALERT)
                        logger.warning(
                            "ALERT: fatigue (score=%.2f, microsleep=%s, yawn=%s, "
                            "hand_yawn=%s, head_droop=%s)",
                            fused_score, microsleep_now, yawn_now,
                            yawn_by_hand, head_droop_now,
                        )
                    elif (
                        state_machine.is_alert()
                        and fused_score < config.FATIGUE_CLEAR_THRESHOLD
                        and state_machine.time_in_state() >= config.ALERT_MIN_DURATION_SEC
                    ):
                        state_machine.transition(State.ACTIVE)
                        logger.info("Alert cleared (score=%.2f)", fused_score)

                    if audio_alert:
                        audio_alert.update(state_machine.is_alert())

            # ═══════════════════════════════════════════════════════════════
            # DRAW
            # ═══════════════════════════════════════════════════════════════
            frame = draw_overlay(
                frame,
                state=state_machine.state,
                gesture_step=seq_validator.current_step,
                gesture_total=seq_validator.total_steps,
                gesture_time_remaining=seq_validator.time_remaining,
                current_gesture=current_gesture,
                classical=classical_result,
                dl=dl_result,
                fused_score=fused_score,
                fps=fps,
            )

            display = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            cv2.imshow("Driver Fatigue Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit requested.")
                break

    # ── Cleanup ──────────────────────────────────────────────────────────────
    hand_detector.close()
    face_detector.close()
    cv2.destroyAllWindows()
    logger.info("Shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Driver Fatigue Detection System")
    parser.add_argument(
        "--camera",
        type=str, default=None,
        help=(
            "Camera source. Accepts: "
            "an integer device index (0, 1, 2 …); "
            "a stream URL for phones/IP cameras "
            "(e.g. rtsp://192.168.1.x/video, http://192.168.1.x:8080/video); "
            "or a device path on Linux (/dev/video2). "
            "If omitted the system probes available cameras and asks you to pick."
        ),
    )
    parser.add_argument("--classical-only", action="store_true",
                        help="Disable DL pipeline (classical EAR/MAR/PERCLOS/head-pose only)")
    parser.add_argument("--no-audio",        action="store_true",
                        help="Disable audio alerts")
    args = parser.parse_args()
    camera_source = _select_camera(args.camera)
    run(camera_source, args.classical_only, args.no_audio)
    run(args.camera, args.classical_only, args.no_audio)
