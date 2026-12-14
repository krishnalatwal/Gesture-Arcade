#!/usr/bin/env python3
"""Gesture Arcade launcher.

Usage:
    python main.py            # menu (press 1/2/3, Q to quit)
    python main.py controller # Mac mouse/keyboard gesture control
    python main.py fruit      # Fruit Slice game
    python main.py pong       # Hand Pong game
"""

from __future__ import annotations

import sys

MODES = ("controller", "fruit", "pong")


def run_mode(mode: str) -> None:
    if mode == "controller":
        from gesture_arcade.controller import run_controller
        run_controller()
    elif mode == "fruit":
        from gesture_arcade.fruit_game import run_fruit
        run_fruit()
    elif mode == "pong":
        from gesture_arcade.pong_game import run_pong
        run_pong()
    else:
        raise SystemExit(f"Unknown mode {mode!r}. Choose from: {', '.join(MODES)}")


def run_menu() -> None:
    """Simple keyboard menu in an OpenCV window; Q in a mode returns here."""
    import cv2
    import numpy as np

    from gesture_arcade.overlay import ACCENT, INK, draw_center_text

    while True:
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[:] = (24, 20, 18)
        draw_center_text(cv2, canvas, "GESTURE ARCADE", 0.30, 2.0, ACCENT)
        draw_center_text(cv2, canvas, "1  Gesture Controller (Mac control)", 0.48, 1.0, INK)
        draw_center_text(cv2, canvas, "2  Fruit Slice", 0.58, 1.0, INK)
        draw_center_text(cv2, canvas, "3  Hand Pong", 0.68, 1.0, INK)
        draw_center_text(cv2, canvas, "Q  Quit", 0.82, 0.8, ACCENT)
        cv2.imshow("Gesture Arcade", canvas)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        if key == ord("q"):
            return
        mode = {ord("1"): "controller", ord("2"): "fruit", ord("3"): "pong"}.get(key)
        if mode:
            run_mode(mode)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_mode(sys.argv[1].lower())
    else:
        run_menu()
