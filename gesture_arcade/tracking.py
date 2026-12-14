"""Webcam + MediaPipe hand tracking wrapper.

Kept separate from the pure logic modules: this is the only place that
touches the camera. Frames are mirrored horizontally so moving your
hand left moves things left on screen, like a mirror.

Uses the current MediaPipe Tasks HandLandmarker API (the legacy
``mp.solutions.hands`` was removed from recent mediapipe releases).
The ~8 MB model file downloads once on first run into
``~/.cache/gesture-arcade/``; after that everything is offline/local.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

Point = Tuple[float, float]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path.home() / ".cache" / "gesture-arcade" / "hand_landmarker.task"


def _ensure_model() -> Path:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("First run: downloading hand-tracking model (~8 MB, one time)...")
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.rename(MODEL_PATH)
    print("Model ready.")
    return MODEL_PATH


class HandTracker:
    """Context manager yielding (frame_bgr, landmarks_or_None) per read.

    Landmarks are 21 normalized (x, y) points in the mirrored frame.
    """

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720):
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover - depends on Mac setup
            raise SystemExit(
                "Missing dependency. Run: pip install -r requirements.txt\n"
                f"({exc})"
            ) from exc
        self._cv2 = cv2
        self._mp = mp
        self._cap = cv2.VideoCapture(camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._cap.isOpened():
            raise SystemExit(
                "Could not open the webcam. On macOS check System Settings > "
                "Privacy & Security > Camera and allow your terminal/Python."
            )
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts_ms = -1

    def read(self) -> Tuple[Optional[object], Optional[List[Point]]]:
        """Return (mirrored BGR frame, landmarks) — frame None if camera died."""
        ok, frame = self._cap.read()
        if not ok:
            return None, None
        frame = self._cv2.flip(frame, 1)  # mirror
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps.
        ts_ms = int((time.monotonic() - self._start) * 1000)
        ts_ms = max(ts_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(image, ts_ms)
        landmarks: Optional[List[Point]] = None
        if result.hand_landmarks:
            landmarks = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
        return frame, landmarks

    def close(self) -> None:
        self._landmarker.close()
        self._cap.release()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
