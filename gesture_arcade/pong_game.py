"""Hand Pong: move your hand up/down to control the left paddle.

First to 7 wins. R restarts after a win, Q quits.
"""

from __future__ import annotations

import time

from .overlay import ACCENT, GREEN, INK, RED, draw_center_text, draw_panel
from .pong_logic import (
    AI_PADDLE_HEIGHT,
    BALL_RADIUS,
    PADDLE_MARGIN,
    PADDLE_WIDTH,
    PLAYER_PADDLE_HEIGHT,
    PongGame,
)
from .tracking import HandTracker


def run_pong() -> None:
    import cv2
    import numpy as np

    game = PongGame()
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

            # Dim the webcam so the court reads clearly.
            frame = cv2.addWeighted(frame, 0.45, np.zeros_like(frame), 0.55, 0)

            # Palm center y drives the player paddle.
            target_y = None
            if landmarks:
                palm_y = sum(landmarks[i][1] for i in (0, 5, 9, 13, 17)) / 5
                target_y = palm_y * h
                cv2.circle(frame, (int(landmarks[9][0] * w), int(palm_y * h)),
                           10, GREEN, 2, cv2.LINE_AA)

            game.update(dt, target_y)

            # Court: center line + paddles + ball.
            for y in range(0, h, 36):
                cv2.line(frame, (w // 2, y), (w // 2, y + 18), (120, 120, 120), 2)
            p_half = int(PLAYER_PADDLE_HEIGHT / 2)
            cv2.rectangle(frame, (int(PADDLE_MARGIN), int(game.player_y) - p_half),
                          (int(PADDLE_MARGIN + PADDLE_WIDTH), int(game.player_y) + p_half),
                          GREEN, -1)
            ai_half = int(AI_PADDLE_HEIGHT / 2)
            ai_x = int(w - PADDLE_MARGIN - PADDLE_WIDTH)
            cv2.rectangle(frame, (ai_x, int(game.ai_y) - ai_half),
                          (ai_x + int(PADDLE_WIDTH), int(game.ai_y) + ai_half), RED, -1)
            cv2.circle(frame, (int(game.ball_x), int(game.ball_y)),
                       int(BALL_RADIUS), INK, -1, cv2.LINE_AA)

            draw_panel(cv2, frame, [
                (f"You {game.player_score}  -  {game.ai_score} AI   (first to 7)", INK),
                ("Move hand up/down - Q quits", ACCENT),
            ])
            if game.winner:
                text = "YOU WIN!" if game.winner == "player" else "AI WINS"
                draw_center_text(cv2, frame, text, 0.45, 1.8,
                                 GREEN if game.winner == "player" else RED)
                draw_center_text(cv2, frame, "Press R to play again", 0.58, 0.9, INK)
            elif not landmarks:
                draw_center_text(cv2, frame, "Show your hand to play", 0.5, 1.0, ACCENT)

            cv2.imshow("Hand Pong", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and game.winner:
                game.restart()
    cv2.destroyAllWindows()
