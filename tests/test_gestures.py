"""Gesture-engine tests using synthetic 21-landmark hands.

The fixture builds an upright hand (wrist bottom, fingers up) with each
finger either extended (tip far from wrist) or folded (tip curled back
toward the palm), which is exactly the geometry the classifier reads.
"""

import math
import unittest

from gesture_arcade.gestures import (
    Gesture,
    Smoother,
    SwipeDetector,
    classify,
    map_active_region,
)

# MCP x positions for index/middle/ring/pinky; wrist at (0.50, 0.85).
_MCP_X = {"index": 0.42, "middle": 0.50, "ring": 0.58, "pinky": 0.65}
_FINGER_BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(extended=(), thumb_tip=(0.30, 0.52)):
    lm = [(0.5, 0.85)] * 21
    lm[0] = (0.50, 0.85)                       # wrist
    lm[1], lm[2], lm[3] = (0.40, 0.74), (0.35, 0.65), (0.32, 0.58)
    lm[4] = thumb_tip                          # thumb tip
    for name, base in _FINGER_BASE.items():
        x = _MCP_X[name]
        lm[base] = (x, 0.55)                   # mcp
        if name in extended:
            lm[base + 1] = (x, 0.42)           # pip
            lm[base + 2] = (x, 0.33)           # dip
            lm[base + 3] = (x, 0.24)           # tip, far from wrist
        else:
            lm[base + 1] = (x, 0.45)           # pip
            lm[base + 2] = (x, 0.52)           # dip curls back
            lm[base + 3] = (x, 0.58)           # tip near palm
    return lm


class ClassifyTests(unittest.TestCase):
    def test_open_palm(self):
        hand = make_hand(extended=("index", "middle", "ring", "pinky"))
        self.assertEqual(classify(hand).gesture, Gesture.OPEN_PALM)

    def test_fist(self):
        self.assertEqual(classify(make_hand()).gesture, Gesture.FIST)

    def test_point(self):
        hand = make_hand(extended=("index",))
        result = classify(hand)
        self.assertEqual(result.gesture, Gesture.POINT)
        self.assertTrue(result.fingers_extended["index"])
        self.assertFalse(result.fingers_extended["middle"])

    def test_two_finger(self):
        hand = make_hand(extended=("index", "middle"))
        self.assertEqual(classify(hand).gesture, Gesture.TWO_FINGER)

    def test_three_fingers_is_none(self):
        hand = make_hand(extended=("index", "middle", "ring"))
        self.assertEqual(classify(hand).gesture, Gesture.NONE)

    def test_pinch_beats_open_palm(self):
        # All fingers extended but thumb tip on the index tip (0.42, 0.24).
        hand = make_hand(
            extended=("index", "middle", "ring", "pinky"),
            thumb_tip=(0.43, 0.25),
        )
        result = classify(hand)
        self.assertEqual(result.gesture, Gesture.PINCH)
        self.assertLess(result.pinch_ratio, 0.35)

    def test_pinch_threshold_edge(self):
        # Hand scale = wrist->middle MCP = 0.30, so threshold distance
        # is 0.35 * 0.30 = 0.105 from the index tip at (0.42, 0.24).
        inside = make_hand(extended=("index",), thumb_tip=(0.42, 0.24 + 0.10))
        outside = make_hand(extended=("index",), thumb_tip=(0.42, 0.24 + 0.11))
        self.assertEqual(classify(inside).gesture, Gesture.PINCH)
        self.assertEqual(classify(outside).gesture, Gesture.POINT)

    def test_wrong_landmark_count_raises(self):
        with self.assertRaises(ValueError):
            classify([(0.0, 0.0)] * 20)


class SwipeTests(unittest.TestCase):
    def _swipe(self, detector, points, t0=0.0, dt=0.05):
        result = None
        for i, (x, y) in enumerate(points):
            result = detector.feed(t0 + i * dt, x, y) or result
        return result

    def test_right_swipe(self):
        d = SwipeDetector()
        pts = [(0.30 + 0.06 * i, 0.50) for i in range(6)]  # 0.30 travel
        self.assertEqual(self._swipe(d, pts), "right")

    def test_up_swipe(self):
        d = SwipeDetector()
        pts = [(0.50, 0.70 - 0.06 * i) for i in range(6)]
        self.assertEqual(self._swipe(d, pts), "up")

    def test_slow_drift_is_not_a_swipe(self):
        d = SwipeDetector()
        # Same distance spread over 2 seconds: window forgets the start.
        pts = [(0.30 + 0.015 * i, 0.50) for i in range(21)]
        self.assertIsNone(self._swipe(d, pts, dt=0.1))

    def test_diagonal_is_not_a_swipe(self):
        d = SwipeDetector()
        pts = [(0.30 + 0.05 * i, 0.30 + 0.05 * i) for i in range(6)]
        self.assertIsNone(self._swipe(d, pts))

    def test_cooldown_blocks_repeat_then_allows(self):
        d = SwipeDetector(cooldown=0.6)
        pts = [(0.30 + 0.06 * i, 0.50) for i in range(6)]
        self.assertEqual(self._swipe(d, pts, t0=0.0), "right")
        # Immediate second swipe inside cooldown: ignored.
        self.assertIsNone(self._swipe(d, pts, t0=0.35))
        # After cooldown it fires again.
        self.assertEqual(self._swipe(d, pts, t0=1.2), "right")


class HelperTests(unittest.TestCase):
    def test_smoother_converges(self):
        s = Smoother(alpha=0.5)
        self.assertEqual(s.feed((0.0, 0.0)), (0.0, 0.0))
        x, _ = s.feed((1.0, 0.0))
        self.assertAlmostEqual(x, 0.5)
        x, _ = s.feed((1.0, 0.0))
        self.assertAlmostEqual(x, 0.75)

    def test_active_region_maps_and_clamps(self):
        self.assertEqual(map_active_region((0.5, 0.5)), (0.5, 0.5))
        self.assertEqual(map_active_region((0.15, 0.85)), (0.0, 1.0))
        self.assertEqual(map_active_region((0.0, 1.0)), (0.0, 1.0))  # clamped


if __name__ == "__main__":
    unittest.main()
