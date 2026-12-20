"""Fruit Slice: your index fingertip is the blade.

Swipe fast through fruit to slice it. Bombs and dropped fruit cost a
life; three lives. R restarts after game over, Q quits.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque

from .fruit_logic import FruitGame
from .overlay import ACCENT, GREEN, INK, RED, draw_center_text, draw_panel
from .tracking import HandTracker

FRUIT_COLORS = [  # BGR
    (60, 60, 230),    # apple red
    (40, 160, 240),   # orange
    (60, 210, 90),    # lime green
    (200, 90, 200),   # plum
    (40, 220, 230),   # lemon
]
TRAIL_SECONDS = 0.18


def run_fruit() -> None:
    import cv2

    game = FruitGame(rng=random.Random())
    trail: deque = deque()  # (t, x_px, y_px)
    flash_until = 0.0
    combo_text = ""
    combo_until = 0.0
    last = time.monotonic()

    with HandTracker() as tracker:
        while True:
            frame, landmarks = tracker.read()
            if frame is None:
                break
            now = time.monotonic()
            dt = min(now - last, 0.05)
            last = now
            h, w = frame.shape[:2]
            game.width, game.height = float(w), float(h)

            # Blade: fingertip segment since last frame.
            if landmarks:
                tip = (landmarks[8][0] * w, landmarks[8][1] * h)
                if trail:
                    pt, px, py = trail[-1]
                    speed = math.hypot(tip[0] - px, tip[1] - py) / max(now - pt, 1e-3)
                    cut = game.slice((px, py), tip, speed)
                    if any(f.kind == "bomb" for f in cut):
                        flash_until = now + 0.25
                    if game.last_combo_bonus:
                        combo_text = f"COMBO +{game.last_combo_bonus}"
                        combo_until = now + 0.9
                trail.append((now, tip[0], tip[1]))
            while trail and now - trail[0][0] > TRAIL_SECONDS:
                trail.popleft()

            game.update(dt)

            # Draw fruit/bombs.
            for i, fruit in enumerate(game.fruits):
                center = (int(fruit.x), int(fruit.y))
                if fruit.kind == "bomb":
                    cv2.circle(frame, center, int(fruit.radius), (25, 25, 25), -1)
                    cv2.circle(frame, center, int(fruit.radius), RED, 3)
                    cv2.putText(frame, "!", (center[0] - 6, center[1] + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3, cv2.LINE_AA)
                else:
                    color = FRUIT_COLORS[i % len(FRUIT_COLORS)]
                    cv2.circle(frame, center, int(fruit.radius), color, -1)
                    cv2.circle(frame, center, int(fruit.radius), INK, 2)
                    leaf = (center[0] + 8, center[1] - int(fruit.radius) - 6)
                    cv2.ellipse(frame, leaf, (12, 6), -30, 0, 360, GREEN, -1)

            # Blade trail.
            pts = [(int(x), int(y)) for _, x, y in trail]
            for a, b in zip(pts, pts[1:]):
                cv2.line(frame, a, b, ACCENT, 4, cv2.LINE_AA)
            if pts:
                cv2.circle(frame, pts[-1], 8, INK, -1, cv2.LINE_AA)

            if now < flash_until:  # bomb flash
                overlay = frame.copy()
                overlay[:] = (0, 0, 180)
                cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

            draw_panel(cv2, frame, [
                (f"Score: {game.score}   Lives: {game.lives}", INK),
                ("Swipe fast to slice - avoid bombs!", ACCENT),
            ])
            if now < combo_until:
                draw_center_text(cv2, frame, combo_text, 0.30, 1.2, GREEN)
            if game.game_over:
                draw_center_text(cv2, frame, "GAME OVER", 0.45, 1.8, RED)
                draw_center_text(cv2, frame, f"Score {game.score} - press R to restart",
                                 0.58, 0.9, INK)
            elif not landmarks:
                draw_center_text(cv2, frame, "Show your hand to play", 0.5, 1.0, ACCENT)

            cv2.imshow("Fruit Slice", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and game.game_over:
                game.restart()
                trail.clear()
    cv2.destroyAllWindows()
