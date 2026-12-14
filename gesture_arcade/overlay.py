"""OpenCV drawing helpers: hand skeleton, labels, HUD panels."""

from __future__ import annotations

from typing import List, Sequence, Tuple

Point = Tuple[float, float]

# MediaPipe hand bone connections (landmark index pairs).
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]

INK = (240, 240, 240)
ACCENT = (80, 200, 255)   # BGR amber-ish
GREEN = (90, 220, 120)
RED = (70, 70, 240)


def draw_skeleton(cv2, frame, landmarks: Sequence[Point]) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], ACCENT, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, INK, -1, cv2.LINE_AA)
    cv2.circle(frame, pts[8], 9, GREEN, 2, cv2.LINE_AA)  # index tip


def draw_panel(cv2, frame, lines: List[Tuple[str, Tuple[int, int, int]]],
               origin=(16, 16)) -> None:
    """Translucent dark panel with one (text, BGR color) per line."""
    x, y = origin
    line_h = 30
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0][0]
                for t, _ in lines) + 24
    height = line_h * len(lines) + 18
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (x + 12, y + 32 + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)


def draw_center_text(cv2, frame, text: str, y_frac: float = 0.5,
                     scale: float = 1.6, color=INK) -> None:
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    cv2.putText(frame, text, ((w - tw) // 2, int(h * y_frac) + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3, cv2.LINE_AA)
