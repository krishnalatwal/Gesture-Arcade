"""Fruit-slice and pong logic tests (deterministic, headless)."""

import random
import unittest

from gesture_arcade.fruit_logic import Fruit, FruitGame
from gesture_arcade.pong_logic import BALL_MAX_SPEED, PongGame


def still_fruit(game, x=640, y=360, kind="fruit"):
    fruit = Fruit(x=x, y=y, vx=0, vy=0, radius=40, kind=kind)
    game.fruits.append(fruit)
    return fruit


class FruitTests(unittest.TestCase):
    def setUp(self):
        self.game = FruitGame(rng=random.Random(42))

    def test_spawn_tosses_upward_from_bottom(self):
        fruit = self.game.spawn(kind="fruit")
        self.assertGreater(fruit.y, self.game.height)
        self.assertLess(fruit.vy, 0)

    def test_gravity_pulls_fruit_down(self):
        fruit = still_fruit(self.game)
        vy_before = fruit.vy
        self.game.update(0.1)
        self.assertGreater(fruit.vy, vy_before)
        self.assertGreater(fruit.y, 360)

    def test_fast_slice_scores(self):
        still_fruit(self.game)
        cut = self.game.slice((500, 360), (780, 360), speed=1200)
        self.assertEqual(len(cut), 1)
        self.assertEqual(self.game.score, 1)
        self.assertEqual(self.game.fruits, [])

    def test_slow_pass_does_not_cut(self):
        still_fruit(self.game)
        cut = self.game.slice((500, 360), (780, 360), speed=100)
        self.assertEqual(cut, [])
        self.assertEqual(self.game.score, 0)

    def test_slice_missing_fruit_does_nothing(self):
        still_fruit(self.game, y=200)
        cut = self.game.slice((500, 500), (780, 500), speed=1200)
        self.assertEqual(cut, [])

    def test_three_fruit_one_swipe_earns_combo_bonus(self):
        for x in (500, 640, 780):
            still_fruit(self.game, x=x)
        cut = self.game.slice((400, 360), (880, 360), speed=1600)
        self.assertEqual(len(cut), 3)
        # 3 fruit + combo bonus equal to the fruit count = double.
        self.assertEqual(self.game.last_combo_bonus, 3)
        self.assertEqual(self.game.score, 6)

    def test_two_fruit_one_swipe_no_combo(self):
        for x in (560, 720):
            still_fruit(self.game, x=x)
        self.game.slice((400, 360), (880, 360), speed=1600)
        self.assertEqual(self.game.last_combo_bonus, 0)
        self.assertEqual(self.game.score, 2)

    def test_bomb_in_swipe_cancels_combo(self):
        for x in (460, 600, 740):
            still_fruit(self.game, x=x)
        still_fruit(self.game, x=860, kind="bomb")
        self.game.slice((380, 360), (920, 360), speed=1600)
        self.assertEqual(self.game.last_combo_bonus, 0)
        self.assertEqual(self.game.score, 3)  # fruit still score
        self.assertEqual(self.game.lives, 2)

    def test_slicing_bomb_costs_life(self):
        still_fruit(self.game, kind="bomb")
        self.game.slice((500, 360), (780, 360), speed=1200)
        self.assertEqual(self.game.lives, 2)
        self.assertEqual(self.game.score, 0)

    def test_dropped_fruit_costs_life_but_dropped_bomb_does_not(self):
        still_fruit(self.game, y=self.game.height + 50)
        self.game.fruits[0].vy = 500  # falling out
        self.game.update(0.01)
        self.assertEqual(self.game.lives, 2)

        bomb_game = FruitGame(rng=random.Random(1))
        still_fruit(bomb_game, y=bomb_game.height + 50, kind="bomb")
        bomb_game.fruits[0].vy = 500
        bomb_game.update(0.01)
        self.assertEqual(bomb_game.lives, 3)

    def test_fruit_bounces_off_left_wall_instead_of_leaving(self):
        # Regression: edge fruit with outward drift used to exit
        # sideways, become unsliceable, and still cost a life on drop.
        fruit = still_fruit(self.game, x=45)
        fruit.vx, fruit.vy = -140, -900
        self.game.update(0.05)
        self.assertGreaterEqual(fruit.x, fruit.radius)
        self.assertGreater(fruit.vx, 0)  # reflected back into play
        self.assertIn(fruit, self.game.fruits)
        self.assertEqual(self.game.lives, 3)

    def test_fruit_bounces_off_right_wall_instead_of_leaving(self):
        fruit = still_fruit(self.game, x=self.game.width - 45)
        fruit.vx, fruit.vy = 140, -900
        self.game.update(0.05)
        self.assertLessEqual(fruit.x, self.game.width - fruit.radius)
        self.assertLess(fruit.vx, 0)
        self.assertIn(fruit, self.game.fruits)

    def test_bomb_bounces_off_wall_too(self):
        bomb = still_fruit(self.game, x=45, kind="bomb")
        bomb.vx, bomb.vy = -140, -900
        self.game.update(0.05)
        self.assertGreater(bomb.vx, 0)
        self.assertIn(bomb, self.game.fruits)

    def test_game_over_and_restart(self):
        self.game.lives = 1
        still_fruit(self.game, kind="bomb")
        self.game.slice((500, 360), (780, 360), speed=1200)
        self.assertTrue(self.game.game_over)
        self.game.restart()
        self.assertFalse(self.game.game_over)
        self.assertEqual((self.game.score, self.game.lives), (0, 3))


class PongTests(unittest.TestCase):
    def setUp(self):
        self.game = PongGame()

    def test_ball_moves_and_bounces_off_wall(self):
        self.game.ball_y = 14
        self.game.ball_vy = -300
        self.game.update(0.05, player_target_y=None)
        self.assertGreater(self.game.ball_vy, 0)  # reflected downward

    def test_player_paddle_bounce_reverses_ball(self):
        self.game.ball_x = 60
        self.game.ball_y = self.game.player_y
        self.game.ball_vx = -520
        self.game.ball_vy = 0
        self.game.update(0.02, player_target_y=None)
        self.assertGreater(self.game.ball_vx, 0)

    def test_fast_ball_cannot_tunnel_through_player_paddle(self):
        # Regression: at max speed one capped 50 ms frame moves the ball
        # 80 px, wider than the paddle zone; it used to pass through a
        # perfectly placed paddle and concede a goal.
        self.game.ball_x = 120
        self.game.ball_y = self.game.player_y
        self.game.ball_vx = -BALL_MAX_SPEED
        self.game.ball_vy = 0
        self.game.update(0.05, player_target_y=None)
        self.assertGreater(self.game.ball_vx, 0)  # bounced, not a goal
        self.assertEqual(self.game.ai_score, 0)

    def test_fast_ball_cannot_tunnel_through_ai_paddle(self):
        self.game.ball_x = self.game.width - 120
        self.game.ball_y = self.game.ai_y
        self.game.ball_vx = BALL_MAX_SPEED
        self.game.ball_vy = 0
        self.game.update(0.05, player_target_y=None)
        self.assertLess(self.game.ball_vx, 0)
        self.assertEqual(self.game.player_score, 0)

    def test_fast_missed_ball_still_scores(self):
        # Substepping must not invent saves: a ball nowhere near the
        # paddle still concedes on a long frame.
        self.game.ball_x = 60
        self.game.ball_y = 100
        self.game.player_y = 600
        self.game.ball_vx = -BALL_MAX_SPEED
        self.game.ball_vy = 0
        self.game.update(0.05, player_target_y=None)
        self.assertEqual(self.game.ai_score, 1)

    def test_missed_paddle_scores_for_ai(self):
        self.game.ball_x = 5
        self.game.ball_y = 100
        self.game.player_y = 600  # nowhere near the ball
        self.game.ball_vx = -520
        self.game.update(0.1, player_target_y=None)
        self.assertEqual(self.game.ai_score, 1)

    def test_ai_moves_toward_ball_with_capped_speed(self):
        self.game.ball_vx = 520  # approaching AI
        self.game.ball_y = 650
        self.game.ai_y = 360
        self.game.update(0.1, player_target_y=None)
        moved = self.game.ai_y - 360
        self.assertGreater(moved, 0)
        self.assertLessEqual(moved, 460 * 0.1 + 1e-9)

    def test_player_paddle_follows_hand_and_clamps(self):
        self.game.update(0.01, player_target_y=10_000)
        self.assertLessEqual(self.game.player_y, self.game.height - 70)

    def test_first_to_seven_wins_and_restart_resets(self):
        self.game.player_score = 6
        self.game.ball_x = self.game.width - 5
        self.game.ball_y = 100
        self.game.ai_y = 600
        self.game.ball_vx = 520
        self.game.update(0.1, player_target_y=None)
        self.assertEqual(self.game.winner, "player")
        self.game.restart()
        self.assertIsNone(self.game.winner)
        self.assertEqual((self.game.player_score, self.game.ai_score), (0, 0))


if __name__ == "__main__":
    unittest.main()
