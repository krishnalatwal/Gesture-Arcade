"""Pure gesture-recognition logic for MediaPipe hand landmarks.

This module deliberately imports nothing from mediapipe/opencv so every
rule can be unit-tested headlessly with synthetic landmark fixtures.

Landmarks are the 21 normalized points MediaPipe Hands returns, as
``(x, y)`` or ``(x, y, z)`` tuples with x/y in ``[0, 1]`` image space
(y grows downward). Indices follow the MediaPipe convention::

    0 wrist
    1-4   thumb  (cmc, mcp, ip, tip)
    5-8   index  (mcp, pip, dip, tip)
    9-12  middle (mcp, pip, dip, tip)
    13-16 ring   (mcp, pip, dip, tip)
    17-20 pinky  (mcp, pip, dip, tip)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9

# finger name -> (mcp, pip, dip, tip)
FINGERS: Dict[str, Tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# Pinch when thumb-tip/index-tip distance is below this fraction of the
# hand scale (wrist -> middle-finger MCP). Scale-relative so the rule
# works whether the hand is near or far from the camera.
PINCH_RATIO_THRESHOLD = 0.35

# A finger counts as extended when its tip is at least this much farther
# from the wrist than its PIP joint. Folded fingers curl the tip back
# toward the palm, so the tip ends up closer to the wrist than the PIP.
EXTENSION_MARGIN = 1.08


class Gesture(Enum):
    NONE = "none"
    POINT = "point"          # index extended, rest folded
    TWO_FINGER = "two_finger"  # index + middle extended
    PINCH = "pinch"          # thumb tip touching index tip
    FIST = "fist"            # all four fingers folded
    OPEN_PALM = "open_palm"  # all four fingers extended


@dataclass(frozen=True)
class GestureResult:
    gesture: Gesture
    fingers_extended: Dict[str, bool]
    pinch_ratio: float       # thumb-index distance / hand scale
    index_tip: Point
    palm_center: Point       # mean of wrist + four MCP joints


def _xy(landmarks: Sequence[Sequence[float]], index: int) -> Point:
    lm = landmarks[index]
    return (float(lm[0]), float(lm[1]))


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_scale(landmarks: Sequence[Sequence[float]]) -> float:
    """Wrist -> middle MCP distance; a stable proxy for hand size."""
    return max(_dist(_xy(landmarks, WRIST), _xy(landmarks, MIDDLE_MCP)), 1e-6)


def finger_extended(landmarks: Sequence[Sequence[float]], finger: str) -> bool:
    _mcp, pip, _dip, tip = FINGERS[finger]
    wrist = _xy(landmarks, WRIST)
    return _dist(_xy(landmarks, tip), wrist) > _dist(_xy(landmarks, pip), wrist) * EXTENSION_MARGIN


def classify(landmarks: Sequence[Sequence[float]]) -> GestureResult:
    """Classify one hand's 21 landmarks into a gesture.

    Priority order matters: pinch wins over finger-count gestures
    (during a pinch the other fingers are usually extended, which would
    otherwise read as an open palm and break click detection).
    """
    if len(landmarks) != 21:
        raise ValueError(f"expected 21 landmarks, got {len(landmarks)}")

    extended = {name: finger_extended(landmarks, name) for name in FINGERS}
    scale = hand_scale(landmarks)
    pinch_ratio = _dist(_xy(landmarks, THUMB_TIP), _xy(landmarks, INDEX_TIP)) / scale

    count = sum(extended.values())
    if pinch_ratio < PINCH_RATIO_THRESHOLD:
        gesture = Gesture.PINCH
    elif count == 0:
        gesture = Gesture.FIST
    elif count == 4:
        gesture = Gesture.OPEN_PALM
    elif extended["index"] and count == 1:
        gesture = Gesture.POINT
    elif extended["index"] and extended["middle"] and count == 2:
        gesture = Gesture.TWO_FINGER
    else:
        gesture = Gesture.NONE

    palm_points = [_xy(landmarks, i) for i in (WRIST, 5, 9, 13, 17)]
    palm_center = (
        sum(p[0] for p in palm_points) / len(palm_points),
        sum(p[1] for p in palm_points) / len(palm_points),
    )
    return GestureResult(
        gesture=gesture,
        fingers_extended=extended,
        pinch_ratio=pinch_ratio,
        index_tip=_xy(landmarks, INDEX_TIP),
        palm_center=palm_center,
    )


@dataclass
class SwipeDetector:
    """Detect directional swipes from a stream of (time, x, y) samples.

    A swipe fires when the point travels at least ``min_distance``
    (normalized image units) within ``window`` seconds, mostly along one
    axis. After firing, ``cooldown`` seconds must pass before the next
    swipe, so one physical swipe cannot machine-gun arrow keys.
    """

    min_distance: float = 0.18
    window: float = 0.35
    cooldown: float = 0.6
    axis_dominance: float = 1.6  # |major| must exceed |minor| * this
    _samples: List[Tuple[float, float, float]] = field(default_factory=list)
    _last_fired: float = -math.inf

    def reset(self) -> None:
        self._samples.clear()

    def feed(self, t: float, x: float, y: float) -> Optional[str]:
        """Add a sample; return 'left'/'right'/'up'/'down' or None."""
        self._samples.append((t, x, y))
        self._samples = [s for s in self._samples if t - s[0] <= self.window]
        if t - self._last_fired < self.cooldown or len(self._samples) < 2:
            return None

        t0, x0, y0 = self._samples[0]
        dx, dy = x - x0, y - y0
        adx, ady = abs(dx), abs(dy)
        if max(adx, ady) < self.min_distance:
            return None
        if adx >= ady * self.axis_dominance:
            direction = "right" if dx > 0 else "left"
        elif ady >= adx * self.axis_dominance:
            direction = "down" if dy > 0 else "up"  # y grows downward
        else:
            return None  # too diagonal to call

        self._last_fired = t
        self._samples.clear()
        return direction


@dataclass
class Smoother:
    """Exponential moving average for a 2D point (cursor jitter control)."""

    alpha: float = 0.35
    _value: Optional[Point] = None

    def reset(self) -> None:
        self._value = None

    def feed(self, point: Point) -> Point:
        if self._value is None:
            self._value = point
        else:
            a = self.alpha
            self._value = (
                self._value[0] + a * (point[0] - self._value[0]),
                self._value[1] + a * (point[1] - self._value[1]),
            )
        return self._value


def map_active_region(
    point: Point,
    region: Tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85),
) -> Point:
    """Map a point inside a central camera region to full [0,1] space.

    Lets the user reach screen corners without moving their hand to the
    edge of the webcam frame. Points outside the region clamp.
    """
    x0, y0, x1, y1 = region
    x = (point[0] - x0) / (x1 - x0)
    y = (point[1] - y0) / (y1 - y0)
    return (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
