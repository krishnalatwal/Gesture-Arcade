"""Pure fruit-slice game logic (no camera, no OpenCV).

Coordinates are logical pixels in a ``width`` x ``height`` arena with y
growing downward, matching the OpenCV window the game renders into.
The renderer feeds fingertip segments in; this module owns spawning,
gravity, slice detection, score and lives.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

Point = Tuple[float, float]

GRAVITY = 1400.0          # px/s^2
MIN_SLICE_SPEED = 450.0   # px/s the blade must move to cut
BOMB_CHANCE = 0.18
START_LIVES = 3
# Cutting at least this many fruit in one clean swipe (no bomb) earns a
# combo bonus equal to the fruit count, i.e. those fruit score double.
COMBO_MIN_FRUIT = 3


@dataclass
class Fruit:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    kind: str = "fruit"   # "fruit" | "bomb"
    sliced: bool = False

    @property
    def pos(self) -> Point:
        return (self.x, self.y)


def _segment_circle_distance(p1: Point, p2: Point, center: Point) -> float:
    """Shortest distance from ``center`` to segment p1-p2."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.hypot(center[0] - p1[0], center[1] - p1[1])
    t = ((center[0] - p1[0]) * dx + (center[1] - p1[1]) * dy) / length_sq
    t = min(max(t, 0.0), 1.0)
    closest = (p1[0] + t * dx, p1[1] + t * dy)
    return math.hypot(center[0] - closest[0], center[1] - closest[1])


@dataclass
class FruitGame:
    width: float = 1280.0
    height: float = 720.0
    rng: random.Random = field(default_factory=random.Random)
    score: int = 0
    lives: int = START_LIVES
    fruits: List[Fruit] = field(default_factory=list)
    game_over: bool = False
    # Combo earned by the most recent slice() call (0 = none), so the
    # renderer can flash it without duplicating the scoring rule.
    last_combo_bonus: int = 0
    _spawn_timer: float = 0.0
    _elapsed: float = 0.0

    def restart(self) -> None:
        self.score = 0
        self.lives = START_LIVES
        self.fruits.clear()
        self.game_over = False
        self.last_combo_bonus = 0
        self._spawn_timer = 0.0
        self._elapsed = 0.0

    @property
    def spawn_interval(self) -> float:
        """Spawns get faster the longer you survive (floor 0.55s)."""
        return max(0.55, 1.15 - self._elapsed * 0.008)

    def spawn(self, kind: Optional[str] = None) -> Fruit:
        """Toss one fruit (or bomb) up from below the arena."""
        if kind is None:
            kind = "bomb" if self.rng.random() < BOMB_CHANCE else "fruit"
        fruit = Fruit(
            x=self.rng.uniform(self.width * 0.15, self.width * 0.85),
            y=self.height + 40,
            vx=self.rng.uniform(-140, 140),
            vy=self.rng.uniform(-1150, -900),  # up is negative y
            radius=self.rng.uniform(34, 48) if kind == "fruit" else 36,
            kind=kind,
        )
        self.fruits.append(fruit)
        return fruit

    def update(self, dt: float) -> None:
        if self.game_over:
            return
        self._elapsed += dt
        self._spawn_timer -= dt
        if self._spawn_timer <= 0:
            self.spawn()
            self._spawn_timer = self.spawn_interval

        survivors: List[Fruit] = []
        for fruit in self.fruits:
            fruit.vy += GRAVITY * dt
            fruit.x += fruit.vx * dt
            fruit.y += fruit.vy * dt
            # Bounce off the side walls: a fruit tossed near an edge
            # with outward drift could otherwise leave the arena
            # sideways, become impossible to slice, and still cost a
            # life when it dropped. Bouncing keeps every fruit (and
            # bomb) in play until it falls out the bottom.
            if fruit.x < fruit.radius and fruit.vx < 0:
                fruit.x = fruit.radius
                fruit.vx = -fruit.vx
            elif fruit.x > self.width - fruit.radius and fruit.vx > 0:
                fruit.x = self.width - fruit.radius
                fruit.vx = -fruit.vx
            fell_out = fruit.y - fruit.radius > self.height and fruit.vy > 0
            if fell_out:
                # Dropping a real fruit costs a life; letting a bomb
                # fall past is exactly what you should do.
                if fruit.kind == "fruit" and not fruit.sliced:
                    self._lose_life()
                continue
            survivors.append(fruit)
        self.fruits = survivors

    def slice(self, p1: Point, p2: Point, speed: float) -> List[Fruit]:
        """Cut every fruit the blade segment p1->p2 passes through.

        A slow pass does not cut (you must actually swipe). Returns the
        fruits/bombs cut by this segment so the renderer can flash them.
        Cutting COMBO_MIN_FRUIT or more fruit in one segment with no bomb
        earns a combo bonus equal to the fruit count (see
        ``last_combo_bonus``); a bomb in the same swipe cancels the bonus.
        """
        self.last_combo_bonus = 0
        if self.game_over or speed < MIN_SLICE_SPEED:
            return []
        cut: List[Fruit] = []
        for fruit in self.fruits:
            if fruit.sliced:
                continue
            if _segment_circle_distance(p1, p2, fruit.pos) <= fruit.radius:
                fruit.sliced = True
                cut.append(fruit)
                if fruit.kind == "bomb":
                    self._lose_life()
                else:
                    self.score += 1
        fruit_cut = sum(1 for f in cut if f.kind == "fruit")
        bomb_cut = any(f.kind == "bomb" for f in cut)
        if fruit_cut >= COMBO_MIN_FRUIT and not bomb_cut:
            self.last_combo_bonus = fruit_cut
            self.score += self.last_combo_bonus
        if cut:
            self.fruits = [f for f in self.fruits if not f.sliced]
        return cut

    def _lose_life(self) -> None:
        self.lives = max(0, self.lives - 1)
        if self.lives == 0:
            self.game_over = True
