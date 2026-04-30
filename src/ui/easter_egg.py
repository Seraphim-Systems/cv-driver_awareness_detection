"""
Sukuna easter egg.

When the "sukuna" hand sign is detected:
  - A background image fades in over the live feed
  - Looping music plays

When the hand sign is no longer held:
  - Overlay fades back out
  - Music stops

Drop your files at:
  assets/sukuna.png   (or .jpg)  — overlay image
  assets/sukuna.mp3   (or .wav)  — music to loop

Paths can be changed in config.py (SUKUNA_IMAGE / SUKUNA_MUSIC).
"""
import logging
import os
import threading

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

# Alpha step per frame (30fps assumed).  3 s × 30 fps = 90 frames to reach 1.0
_FADE_IN_SECONDS = 3.0
_FADE_IN_STEP    = 1.0 / (30 * _FADE_IN_SECONDS)   # ≈ 0.0111 per frame
_FADE_OUT_STEP    = 1.0 
_MAX_ALPHA    = 1.0                            # fully solid


class SukunaEasterEgg:
    """
    Call update(detected, frame) every frame.
    Returns the (possibly modified) frame.
    """

    def __init__(self) -> None:
        self._alpha:   float = 0.0
        self._playing: bool  = False
        self._image:   np.ndarray | None = None
        self._mixer_ok: bool = False
        self._sound:   object = None
        self._channel: object = None
        self._lock = threading.Lock()

        self._load_image()
        self._init_audio()

    # ------------------------------------------------------------------

    def update(self, detected: bool, frame: np.ndarray) -> np.ndarray:
        """Blend overlay and manage audio. Returns the modified frame."""
        # ── Fade in / out ────────────────────────────────────────────────
        if detected:
            self._alpha = min(_MAX_ALPHA, self._alpha + _FADE_IN_STEP)
        else:
            self._alpha = max(0.0, self._alpha - _FADE_OUT_STEP)

        # ── Audio ────────────────────────────────────────────────────────
        if detected and not self._playing:
            self._start_music()
        elif not detected and self._playing and self._alpha == 0.0:
            self._stop_music()

        # ── Overlay ──────────────────────────────────────────────────────
        if self._alpha > 0.0 and self._image is not None:
            frame = self._blend(frame)

        return frame

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _blend(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        img = self._image

        # Resize image to match frame if needed
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

        if img.shape[2] == 4:
            # RGBA — use alpha channel for composite
            alpha_ch = (img[:, :, 3:4] / 255.0) * self._alpha
            img_rgb   = img[:, :, :3]
            blended   = (img_rgb * alpha_ch + frame * (1.0 - alpha_ch)).astype(np.uint8)
        else:
            blended = cv2.addWeighted(img, self._alpha, frame, 1.0 - self._alpha, 0)

        return blended

    def _load_image(self) -> None:
        path = config.SUKUNA_IMAGE
        if not os.path.exists(path):
            logger.debug("Sukuna image not found at %s — overlay disabled.", path)
            return
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.warning("Failed to read sukuna image: %s", path)
            return
        self._image = img
        logger.debug("Sukuna image loaded: %s", path)

    def _init_audio(self) -> None:
        path = config.SUKUNA_MUSIC
        if not os.path.exists(path):
            logger.debug("Sukuna music not found at %s — audio disabled.", path)
            return
        try:
            import pygame
            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._sound   = pygame.mixer.Sound(path)
            self._channel = pygame.mixer.find_channel()
            self._mixer_ok = True
            logger.debug("Sukuna music loaded: %s", path)
        except Exception as exc:
            logger.warning("pygame unavailable for sukuna audio (%s).", exc)

    def _start_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            import pygame
            if self._channel is None:
                self._channel = pygame.mixer.find_channel()
            if self._channel is not None:
                self._channel.play(self._sound, loops=-1)
            self._playing = True
        except Exception as exc:
            logger.debug("Sukuna music start error: %s", exc)

    def _stop_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            if self._channel is not None:
                self._channel.stop()
            self._playing = False
        except Exception as exc:
            logger.debug("Sukuna music stop error: %s", exc)


class GojoEasterEgg:
    """
    Triggered when one or both hands show Gojo's Infinity gesture.

    - First hand detected  → blue image follows it.
    - Second hand detected → red image follows it.
    - Hands get close      → blue + red fade out; purple (Hollow Purple) fades
                             in and locks onto the rightmost hand.
    - Hands separate / one leaves (mixed mode) → purple stays on rightmost hand.
    - All hands gone       → purple fades out, state resets.
    """

    # Image occupies this fraction of the frame height
    _IMG_HEIGHT_RATIO = 0.40
    # Fade in over 1 second at 30 fps
    _FADE_IN_STEP  = 1.0 / 30.0
    _FADE_OUT_STEP = 1.0          # instant fade-out
    # Normalised hand-centre distance below which mixing triggers
    _MIX_DISTANCE = 0.22

    def __init__(self) -> None:
        self._alphas:      list  = [0.0, 0.0]   # [blue slot, red slot]
        self._alpha_mix:   float = 0.0           # purple merged slot
        self._last_lms:    list  = [None, None]
        self._last_mix_lm: object = None
        self._mixed:       bool  = False
        self._playing:     bool  = False
        self._img_blue:    object = None
        self._img_red:     object = None
        self._img_purple:  object = None
        self._mixer_ok:    bool  = False
        self._sound:       object = None
        self._channel:     object = None

        self._load_image()
        self._init_audio()

    def update(self, frame: object, hand_landmarks_list: list) -> object:
        """
        hand_landmarks_list: list of np.ndarray (21, 3) – one entry per Gojo hand.
        """
        import numpy as np
        # Sort left-to-right so 'rightmost' is always hand_landmarks_list[-1]
        if hand_landmarks_list:
            hand_landmarks_list = sorted(hand_landmarks_list,
                                         key=lambda lm: float(lm[0, 0]))
        n = len(hand_landmarks_list)

        if self._mixed:
            # ── Purple mode ──────────────────────────────────────────────
            # Stay purple on rightmost hand; only reset when ALL hands gone.
            if n > 0:
                self._last_mix_lm = hand_landmarks_list[-1]
                self._alpha_mix = min(1.0, self._alpha_mix + self._FADE_IN_STEP)
            else:
                self._alpha_mix = max(0.0, self._alpha_mix - self._FADE_OUT_STEP)
                if self._alpha_mix == 0.0:
                    self._mixed = False
                    self._last_lms = [None, None]
            # Always fade out individual blue/red during mixed mode
            self._alphas[0] = max(0.0, self._alphas[0] - self._FADE_OUT_STEP)
            self._alphas[1] = max(0.0, self._alphas[1] - self._FADE_OUT_STEP)

        else:
            # ── Normal mode ──────────────────────────────────────────────
            self._alpha_mix = max(0.0, self._alpha_mix - self._FADE_OUT_STEP)

            if n == 0:
                # All hands gone – reset assignments
                self._last_lms = [None, None]
                self._alphas[0] = max(0.0, self._alphas[0] - self._FADE_OUT_STEP)
                self._alphas[1] = max(0.0, self._alphas[1] - self._FADE_OUT_STEP)
            else:
                # Identify which current hand is "blue" by proximity to last
                # known blue position so it stays with the first-appeared hand.
                if self._last_lms[0] is None or n == 1:
                    blue_lm = hand_landmarks_list[0]
                    red_lm  = hand_landmarks_list[1] if n >= 2 else None
                else:
                    dists = [float(np.linalg.norm(
                                 lm[0, :2] - self._last_lms[0][0, :2]))
                             for lm in hand_landmarks_list]
                    bi     = int(np.argmin(dists))
                    others = [i for i in range(n) if i != bi]
                    blue_lm = hand_landmarks_list[bi]
                    red_lm  = hand_landmarks_list[others[0]]

                self._last_lms[0] = blue_lm
                self._alphas[0] = min(1.0, self._alphas[0] + self._FADE_IN_STEP)

                if red_lm is not None:
                    self._last_lms[1] = red_lm
                    self._alphas[1] = min(1.0, self._alphas[1] + self._FADE_IN_STEP)
                    # Check whether hands are close enough to mix
                    c0 = np.mean(blue_lm[:, :2], axis=0)
                    c1 = np.mean(red_lm[:, :2],  axis=0)
                    if float(np.linalg.norm(c1 - c0)) < self._MIX_DISTANCE:
                        self._mixed = True
                        self._last_mix_lm = hand_landmarks_list[-1]  # rightmost
                else:
                    self._alphas[1] = max(0.0, self._alphas[1] - self._FADE_OUT_STEP)

        # ── Audio ────────────────────────────────────────────────────────
        detected = n > 0
        if detected and not self._playing:
            self._start_music()
        elif (not detected and self._playing
              and all(a == 0.0 for a in self._alphas)
              and self._alpha_mix == 0.0):
            self._stop_music()

        # ── Render ───────────────────────────────────────────────────────
        for slot, img in enumerate([self._img_blue, self._img_red]):
            if self._alphas[slot] > 0.0 and img is not None and self._last_lms[slot] is not None:
                frame = self._overlay(frame, img, self._alphas[slot], self._last_lms[slot])

        if (self._alpha_mix > 0.0
                and self._img_purple is not None
                and self._last_mix_lm is not None):
            frame = self._overlay(frame, self._img_purple, self._alpha_mix, self._last_mix_lm)

        return frame

    def _overlay(self, frame: object, img: object, alpha: float, lm) -> object:
        """Stamp the tinted Gojo image above the given hand landmarks."""
        import cv2, numpy as np
        h, w = frame.shape[:2]

        # Scale image to target height, preserve aspect ratio
        target_h = int(h * self._IMG_HEIGHT_RATIO)
        ih, iw = img.shape[:2]
        target_w = int(iw * target_h / ih)
        img_resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Determine hand centre x and topmost y from landmarks
        hand_cx    = float(np.mean(lm[:, 0]))   # normalised [0,1]
        hand_top_y = float(np.min(lm[:, 1]))    # topmost point

        cx_px  = int(hand_cx * w)
        top_px = int(hand_top_y * h)
        margin = int(h * 0.02)

        x0 = max(0, cx_px - target_w // 2)
        y1 = max(0, top_px - margin)
        y0 = max(0, y1 - target_h)
        x1 = min(w, x0 + target_w)

        img_crop = img_resized[:y1 - y0, :x1 - x0]

        roi = frame[y0:y1, x0:x1].astype(np.float32)
        if roi.shape[:2] != img_crop.shape[:2]:
            img_crop = img_crop[:roi.shape[0], :roi.shape[1]]

        if img_crop.shape[2] == 4:
            alpha_ch = (img_crop[:, :, 3:4] / 255.0) * alpha
            img_rgb  = img_crop[:, :, :3].astype(np.float32)
            blended  = (img_rgb * alpha_ch + roi * (1.0 - alpha_ch)).clip(0, 255).astype(np.uint8)
        else:
            img_f   = img_crop.astype(np.float32)
            blended = (img_f * alpha + roi * (1.0 - alpha)).clip(0, 255).astype(np.uint8)

        out = frame.copy()
        out[y0:y1, x0:x1] = blended
        return out

    @staticmethod
    def _tint(img, b_scale: float, g_scale: float, r_scale: float):
        """Return a colour-tinted copy of img (BGR or BGRA)."""
        import numpy as np
        f = img.astype(np.float32)
        f[:, :, 0] *= b_scale
        f[:, :, 1] *= g_scale
        f[:, :, 2] *= r_scale
        return np.clip(f, 0, 255).astype(np.uint8)

    def _load_image(self) -> None:
        import cv2
        path = config.GOJO_IMAGE
        if not os.path.exists(path):
            logger.debug("Gojo image not found at %s — overlay disabled.", path)
            return
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.warning("Failed to read gojo image: %s", path)
            return
        # Blue tint: boost blue, suppress red
        self._img_blue   = self._tint(img, b_scale=1.0,  g_scale=0.55, r_scale=0.35)
        # Red tint: boost red, suppress blue
        self._img_red    = self._tint(img, b_scale=0.35, g_scale=0.55, r_scale=1.0)
        # Purple (Hollow Purple): high blue + high red, crush green
        self._img_purple = self._tint(img, b_scale=1.0,  g_scale=0.20, r_scale=1.0)
        logger.debug("Gojo images (blue + red + purple) loaded: %s", path)

    def _init_audio(self) -> None:
        path = config.GOJO_MUSIC
        if not os.path.exists(path):
            logger.debug("Gojo music not found at %s — audio disabled.", path)
            return
        try:
            import pygame
            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._sound   = pygame.mixer.Sound(path)
            self._channel = pygame.mixer.find_channel()
            self._mixer_ok = True
            logger.debug("Gojo music loaded: %s", path)
        except Exception as exc:
            logger.warning("pygame unavailable for gojo audio (%s).", exc)

    def _start_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            import pygame
            if self._channel is None:
                self._channel = pygame.mixer.find_channel()
            if self._channel is not None:
                self._channel.play(self._sound, loops=-1)
            self._playing = True
        except Exception as exc:
            logger.debug("Gojo music start error: %s", exc)

    def _stop_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            if self._channel is not None:
                self._channel.stop()
            self._playing = False
        except Exception as exc:
            logger.debug("Gojo music stop error: %s", exc)


class LarpEasterEgg:
    """
    Two larp variants sharing one song (larp.mp3):
      - jane (larp-jane.png): finger-gun pointing at camera  → full-frame
      - bum  (larp-bum.png):  index pointing straight up     → full-frame
    When both detected simultaneously: jane on left half, bum on right half.
    """

    _FADE_IN_STEP  = 1.0 / (30 * 3.0)  # 3 s fade-in at 30 fps
    _FADE_OUT_STEP = 1.0                # instant fade-out
    _MAX_ALPHA     = 1.0

    def __init__(self) -> None:
        self._jane_alpha: float  = 0.0
        self._bum_alpha:  float  = 0.0
        self._playing:    bool   = False
        self._jane_img:   object = None
        self._bum_img:    object = None
        self._mixer_ok:   bool   = False
        self._sound:      object = None
        self._channel:    object = None

        self._load_images()
        self._init_audio()

    def update(self, jane: bool, bum: bool, frame: object) -> object:
        """Blend overlay(s) and manage audio. Returns the modified frame."""
        self._jane_alpha = (
            min(self._MAX_ALPHA, self._jane_alpha + self._FADE_IN_STEP)
            if jane else max(0.0, self._jane_alpha - self._FADE_OUT_STEP)
        )
        self._bum_alpha = (
            min(self._MAX_ALPHA, self._bum_alpha + self._FADE_IN_STEP)
            if bum else max(0.0, self._bum_alpha - self._FADE_OUT_STEP)
        )

        either = jane or bum
        if either and not self._playing:
            self._start_music()
        elif (not either and self._playing
              and self._jane_alpha == 0.0 and self._bum_alpha == 0.0):
            self._stop_music()

        active_jane = self._jane_alpha > 0.0 and self._jane_img is not None
        active_bum  = self._bum_alpha  > 0.0 and self._bum_img  is not None

        if active_jane and active_bum:
            frame = self._blend_side_by_side(frame)
        elif active_jane:
            frame = self._blend_full(frame, self._jane_img, self._jane_alpha)
        elif active_bum:
            frame = self._blend_full(frame, self._bum_img, self._bum_alpha)

        return frame

    # ── rendering helpers ────────────────────────────────────────────────

    def _blend_full(self, frame, img, alpha):
        import cv2, numpy as np
        h, w = frame.shape[:2]
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        if img.shape[2] == 4:
            alpha_ch = (img[:, :, 3:4] / 255.0) * alpha
            blended  = (img[:, :, :3] * alpha_ch + frame * (1.0 - alpha_ch)).astype(np.uint8)
        else:
            blended = cv2.addWeighted(img, alpha, frame, 1.0 - alpha, 0)
        return blended

    def _blend_side_by_side(self, frame):
        """Render jane on left half, bum on right half."""
        import cv2, numpy as np
        h, w = frame.shape[:2]
        half   = w // 2
        result = frame.copy()

        for img, alpha, x0, x1 in [
            (self._jane_img, self._jane_alpha, 0,    half),
            (self._bum_img,  self._bum_alpha,  half, w),
        ]:
            if img is None or alpha == 0.0:
                continue
            rw   = x1 - x0
            tile = cv2.resize(img, (rw, h), interpolation=cv2.INTER_LINEAR)
            region = frame[:, x0:x1]
            if tile.shape[2] == 4:
                a_ch    = (tile[:, :, 3:4] / 255.0) * alpha
                blended = (tile[:, :, :3] * a_ch + region * (1.0 - a_ch)).astype(np.uint8)
            else:
                blended = cv2.addWeighted(tile, alpha, region, 1.0 - alpha, 0)
            result[:, x0:x1] = blended

        return result

    # ── setup helpers ────────────────────────────────────────────────────

    def _load_images(self) -> None:
        import cv2
        for attr, path in [("_jane_img", config.LARP_JANE_IMAGE),
                            ("_bum_img",  config.LARP_BUM_IMAGE)]:
            if not os.path.exists(path):
                logger.debug("Larp image not found: %s", path)
                continue
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                logger.warning("Failed to read larp image: %s", path)
                continue
            setattr(self, attr, img)
            logger.debug("Larp image loaded: %s", path)

    def _init_audio(self) -> None:
        path = config.LARP_MUSIC
        if not os.path.exists(path):
            logger.debug("Larp music not found: %s", path)
            return
        try:
            import pygame
            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._sound   = pygame.mixer.Sound(path)
            self._channel = pygame.mixer.find_channel()
            self._mixer_ok = True
            logger.debug("Larp music loaded: %s", path)
        except Exception as exc:
            logger.warning("pygame unavailable for larp audio (%s).", exc)

    def _start_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            import pygame
            if self._channel is None:
                self._channel = pygame.mixer.find_channel()
            if self._channel is not None:
                self._channel.play(self._sound, loops=-1)
            self._playing = True
        except Exception as exc:
            logger.debug("Larp music start error: %s", exc)

    def _stop_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            if self._channel is not None:
                self._channel.stop()
            self._playing = False
        except Exception as exc:
            logger.debug("Larp music stop error: %s", exc)


class WeezerEasterEgg:
    """
    Triggered when exactly ``config.WEEZER_FACE_COUNT`` (default: 4) faces are
    simultaneously visible in the frame.

    - Image fades in over the live feed.
    - Music loops while the trigger is held.
    - Both fade/stop instantly when the face count drops below the threshold.

    Drop your files at:
      assets/weezer.png  (or .jpg)  — overlay image
      assets/weezer.mp3  (or .wav)  — music to loop

    Paths can be changed in config.py (WEEZER_IMAGE / WEEZER_MUSIC).
    """

    _FADE_IN_SECONDS = 3.0
    _FADE_IN_STEP    = 1.0 / (30 * _FADE_IN_SECONDS)
    _FADE_OUT_STEP   = 1.0   # instant fade-out
    _MAX_ALPHA       = 1.0

    def __init__(self) -> None:
        self._alpha:    float  = 0.0
        self._playing:  bool   = False
        self._image:    object = None
        self._mixer_ok: bool   = False
        self._sound:    object = None
        self._channel:  object = None

        self._load_image()
        self._init_audio()

    # ------------------------------------------------------------------

    def update(self, detected: bool, frame: np.ndarray) -> np.ndarray:
        """Blend overlay and manage audio. Returns the modified frame."""
        if detected:
            self._alpha = min(self._MAX_ALPHA, self._alpha + self._FADE_IN_STEP)
        else:
            self._alpha = max(0.0, self._alpha - self._FADE_OUT_STEP)

        if detected and not self._playing:
            self._start_music()
        elif not detected and self._playing and self._alpha == 0.0:
            self._stop_music()

        if self._alpha > 0.0 and self._image is not None:
            frame = self._blend(frame)

        return frame

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _blend(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        img = self._image
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        if img.shape[2] == 4:
            alpha_ch = (img[:, :, 3:4] / 255.0) * self._alpha
            blended  = (img[:, :, :3] * alpha_ch + frame * (1.0 - alpha_ch)).astype(np.uint8)
        else:
            blended = cv2.addWeighted(img, self._alpha, frame, 1.0 - self._alpha, 0)
        return blended

    def _load_image(self) -> None:
        path = config.WEEZER_IMAGE
        if not os.path.exists(path):
            logger.debug("Weezer image not found at %s — overlay disabled.", path)
            return
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.warning("Failed to read weezer image: %s", path)
            return
        self._image = img
        logger.debug("Weezer image loaded: %s", path)

    def _init_audio(self) -> None:
        path = config.WEEZER_MUSIC
        if not os.path.exists(path):
            logger.debug("Weezer music not found at %s — audio disabled.", path)
            return
        try:
            import pygame
            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._sound   = pygame.mixer.Sound(path)
            self._channel = pygame.mixer.find_channel()
            self._mixer_ok = True
            logger.debug("Weezer music loaded: %s", path)
        except Exception as exc:
            logger.warning("pygame unavailable for weezer audio (%s).", exc)

    def _start_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            import pygame
            if self._channel is None:
                self._channel = pygame.mixer.find_channel()
            if self._channel is not None:
                self._channel.play(self._sound, loops=-1)
            self._playing = True
        except Exception as exc:
            logger.debug("Weezer music start error: %s", exc)

    def _stop_music(self) -> None:
        if not self._mixer_ok:
            return
        try:
            if self._channel is not None:
                self._channel.stop()
            self._playing = False
        except Exception as exc:
            logger.debug("Weezer music stop error: %s", exc)
