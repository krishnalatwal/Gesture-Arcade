"""Pure hand-pong game logic (no camera, no OpenCV).

Logical arena ``width`` x ``height``, y downward. The player defends the
left edge; their paddle target y comes from hand position. The AI defends
the right edge with a capped speed so it is beatable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

WIN_SCORE = 7
PLAYER_PADDLE_HEIGHT = 140.0  # taller: hand control is imprecise
AI_PADDLE_HEIGHT = 115.0
PADDLE_WIDTH = 16.0
PADDLE_MARGIN = 36.0       # distance from arena edge to paddle face
BALL_RADIUS = 12.0
BALL_START_SPEED = 600.0
BALL_MAX_SPEED = 1600.0
SPEED_UP = 1.12            # multiplier per paddle hit
AI_MAX_SPEED = 460.0       # px/s; slower than a fast ball on purpose
AI_DEADZONE = 26.0
# Physics substep cap: at BALL_MAX_SPEED a single 50 ms frame (the
# renderer's dt cap) moves the ball 80 px, wider than the 24 px paddle
# collision zone, so one step can tunnel straight through a paddle.
# 1/240 s keeps each substep under 7 px at max speed.
MAX_STEP_DT = 1.0 / 240.0


@dataclass
class PongGame:
    width: float = 1280.0
    height: float = 720.0
    player_y: float = 360.0   # paddle centers
    ai_y: float = 360.0
    ball_x: float = 640.0
    ball_y: float = 360.0
    ball_vx: float = BALL_START_SPEED
    ball_vy: float = 180.0
    player_score: int = 0
    ai_score: int = 0
    winner: str | None = None  # "player" | "ai" once someone reaches 7

    def restart(self) -> None:
        self.player_score = 0
        self.ai_score = 0
        self.winner = None
        self.player_y = self.ai_y = self.height / 2
        self._serve(toward_player=True)

    def _serve(self, toward_player: bool) -> None:
        self.ball_x, self.ball_y = self.width / 2, self.height / 2
        direction = -1 if toward_player else 1
        self.ball_vx = direction * BALL_START_SPEED
        # Alternate serve angle deterministically by total points played.
        self.ball_vy = 180.0 if (self.player_score + self.ai_score) % 2 == 0 else -180.0

    def _clamp_paddle(self, y: float, player: bool = True) -> float:
        half = (PLAYER_PADDLE_HEIGHT if player else AI_PADDLE_HEIGHT) / 2
        return min(max(y, half), self.height - half)

    def update(self, dt: float, player_target_y: float | None) -> None:
        if self.winner is not None or dt <= 0:
            return
        # Substep so a fast ball cannot tunnel through a paddle on a
        # long frame; total simulated time is still exactly dt.
        steps = max(1, math.ceil(dt / MAX_STEP_DT))
        step_dt = dt / steps
        for _ in range(steps):
            self._step(step_dt, player_target_y)
            if self.winner is not None:
                break

    def _step(self, dt: float, player_target_y: float | None) -> None:
        if player_target_y is not None:
            self.player_y = self._clamp_paddle(player_target_y)

        # AI moves to where the ball will arrive (with wall reflections
        # folded in), only while it approaches, at capped speed.
        if self.ball_vx > 0:
            delta = self._predicted_ball_y() - self.ai_y
            if abs(delta) > AI_DEADZONE:
                step = math.copysign(min(abs(delta), AI_MAX_SPEED * dt), delta)
                self.ai_y = self._clamp_paddle(self.ai_y + step, player=False)

        self.ball_x += self.ball_vx * dt
        self.ball_y += self.ball_vy * dt

        # Top/bottom walls.
        if self.ball_y < BALL_RADIUS:
            self.ball_y = BALL_RADIUS
            self.ball_vy = abs(self.ball_vy)
        elif self.ball_y > self.height - BALL_RADIUS:
            self.ball_y = self.height - BALL_RADIUS
            self.ball_vy = -abs(self.ball_vy)

        self._paddle_bounce(player=True)
        self._paddle_bounce(player=False)

        # Goals.
        if self.ball_x < -BALL_RADIUS:
            self.ai_score += 1
            self._after_goal(toward_player=True)
        elif self.ball_x > self.width + BALL_RADIUS:
            self.player_score += 1
            self._after_goal(toward_player=False)

    def _predicted_ball_y(self) -> float:
        """Ball y when it reaches the AI paddle face, reflections folded."""
        face_x = self.width - PADDLE_MARGIN - PADDLE_WIDTH
        t = max(0.0, (face_x - self.ball_x) / self.ball_vx) if self.ball_vx else 0.0
        y = self.ball_y + self.ball_vy * t
        span = self.height - 2 * BALL_RADIUS
        y = (y - BALL_RADIUS) % (2 * span)
        if y > span:
            y = 2 * span - y
        return y + BALL_RADIUS

    def _after_goal(self, toward_player: bool) -> None:
        if self.player_score >= WIN_SCORE:
            self.winner = "player"
        elif self.ai_score >= WIN_SCORE:
            self.winner = "ai"
        else:
            self._serve(toward_player=toward_player)

    def _paddle_bounce(self, player: bool) -> None:
        """Reflect the ball off a paddle, angling by hit offset."""
        if player:
            face_x = PADDLE_MARGIN + PADDLE_WIDTH
            paddle_y = self.player_y
            moving_toward = self.ball_vx < 0
            in_zone = face_x - BALL_RADIUS <= self.ball_x <= face_x + BALL_RADIUS
        else:
            face_x = self.width - PADDLE_MARGIN - PADDLE_WIDTH
            paddle_y = self.ai_y
            moving_toward = self.ball_vx > 0
            in_zone = face_x - BALL_RADIUS <= self.ball_x <= face_x + BALL_RADIUS
        if not (moving_toward and in_zone):
            return
        height = PLAYER_PADDLE_HEIGHT if player else AI_PADDLE_HEIGHT
        offset = (self.ball_y - paddle_y) / (height / 2)
        if abs(offset) > 1.0:
            return  # missed the paddle vertically

        speed = min(math.hypot(self.ball_vx, self.ball_vy) * SPEED_UP, BALL_MAX_SPEED)
        angle = offset * math.radians(55)  # edge hits angle steeply
        direction = 1 if player else -1
        self.ball_vx = direction * speed * math.cos(angle)
        self.ball_vy = speed * math.sin(angle)
        # Push the ball clear of the paddle so it cannot re-trigger.
        self.ball_x = face_x + direction * (BALL_RADIUS + 1)
