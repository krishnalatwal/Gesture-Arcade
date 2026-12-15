"""Gesture controller: drive the Mac mouse/keyboard with your hand.

Gestures (control must be toggled ON with the C key first):
  index point ......... move cursor (central camera region = full screen)
  pinch ............... mouse down; release = mouse up (click or drag)
  open-palm swipe ..... arrow key in swipe direction (games!)
  fist ................ space bar

Press C to toggle control on/off, Q to quit. Control starts OFF so you
never fight your own mouse while framing the shot.
"""

from __future__ import annotations

import time

from .gestures import (
    Gesture,
    Smoother,
    SwipeDetector,
    classify,
    map_active_region,
)
from .overlay import ACCENT, GREEN, INK, RED, draw_panel, draw_skeleton
from .tracking import HandTracker

# Pinch hysteresis: press below ON, release above OFF, so a pinch held
# near the threshold cannot chatter click-click-click.
PINCH_ON = 0.32
PINCH_OFF = 0.45
FIST_COOLDOWN = 0.8


def _load_pyautogui():
    try:
        import pyautogui
    except Exception as exc:  # headless VM, missing X, etc.
        print(f"pyautogui unavailable ({exc}); running in preview-only mode.")
        return None
    pyautogui.FAILSAFE = False  # hand control + corner failsafe = chaos
    pyautogui.PAUSE = 0
    return pyautogui


def run_controller() -> None:
    import cv2

    gui = _load_pyautogui()
    screen_w, screen_h = gui.size() if gui else (1920, 1080)
    control_on = False
    mouse_down = False
    smoother = Smoother(alpha=0.4)
    swipes = SwipeDetector()
    last_fist_at = 0.0
    prev_gesture = Gesture.NONE

    with HandTracker() as tracker:
        while True:
            frame, landmarks = tracker.read()
            if frame is None:
                break
            now = time.monotonic()
            gesture = Gesture.NONE

            if landmarks:
                result = classify(landmarks)
                gesture = result.gesture
                draw_skeleton(cv2, frame, landmarks)

                if control_on and gui:
                    # Cursor follows the index fingertip.
                    mapped = map_active_region(result.index_tip)
                    sx, sy = smoother.feed(mapped)
                    gui.moveTo(sx * screen_w, sy * screen_h)

                    # Pinch = mouse button with hysteresis.
                    if not mouse_down and result.pinch_ratio < PINCH_ON:
                        gui.mouseDown()
                        mouse_down = True
                    elif mouse_down and result.pinch_ratio > PINCH_OFF:
                        gui.mouseUp()
                        mouse_down = False

                    # Open-palm swipes -> arrow keys.
                    if gesture is Gesture.OPEN_PALM:
                        direction = swipes.feed(now, *result.palm_center)
                        if direction:
                            gui.press(direction)
                    else:
                        swipes.reset()

                    # Fist edge -> space.
                    if (gesture is Gesture.FIST
                            and prev_gesture is not Gesture.FIST
                            and now - last_fist_at > FIST_COOLDOWN):
                        gui.press("space")
                        last_fist_at = now
            else:
                smoother.reset()
                swipes.reset()
                if mouse_down and gui:  # hand lost mid-drag: let go
                    gui.mouseUp()
                    mouse_down = False

            fh, fw = frame.shape[:2]
            cv2.rectangle(frame, (int(0.10 * fw), int(0.12 * fh)),
                          (int(0.90 * fw), int(0.88 * fh)), ACCENT, 1, cv2.LINE_AA)
            status = "CONTROL ON" if control_on else "CONTROL OFF - press C"
            draw_panel(cv2, frame, [
                (status, GREEN if control_on else RED),
                (f"Gesture: {gesture.value}", INK),
                ("Point=move  Pinch=click/drag", ACCENT),
                ("Palm swipe=arrows  Fist=space  Q=quit", ACCENT),
            ])
            cv2.imshow("Gesture Controller", frame)
            prev_gesture = gesture

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                control_on = not control_on
                if not control_on and mouse_down and gui:
                    gui.mouseUp()
                    mouse_down = False
    cv2.destroyAllWindows()
