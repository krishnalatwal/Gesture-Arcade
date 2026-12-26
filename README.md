# Gesture Arcade

Control your Mac — and play games — with hand gestures in front of your
webcam. No special hardware, no cloud, no accounts: MediaPipe hand
tracking runs fully locally.

**Three modes:**

1. **Gesture Controller** — your index finger moves the cursor, pinch to
   click/drag, open-palm swipes press arrow keys (Chrome Dino and
   Subway Surfers become playable by waving), fist presses space.
2. **Fruit Slice** — your fingertip is the blade. Swipe fast through
   tossed fruit to slice it; bombs and dropped fruit cost lives.
   Cutting 3+ fruit in one clean swipe (no bomb) earns a combo bonus
   equal to the fruit count — those fruit score double.
3. **Hand Pong** — move your hand up/down to control your paddle
   against an AI paddle. First to 7.

## Status (honest)

Built and logic-tested headlessly: the gesture engine and both games'
rules live in pure modules with 38 unit tests (synthetic hand landmarks,
deterministic game simulations) — all passing. **Run on a real Mac
(2026-12-15):** the controller works after a cursor-mapping fix and both
games were checked. Thresholds (pinch sensitivity, swipe distance,
cursor smoothing) are named constants at the top of each module if they
need tuning for your lighting/distance.

## Mac setup

Use Python 3.10–3.12 (MediaPipe wheels lag brand-new Python versions):

```bash
cd gesture-arcade
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

First run downloads the ~8 MB hand-tracking model once (into
`~/.cache/gesture-arcade/`); after that everything works offline.

Two macOS permissions, both in **System Settings → Privacy & Security**:

- **Camera** — allow your terminal app (Terminal / iTerm / VS Code),
  or the webcam feed will be black / fail to open.
- **Accessibility** — allow the same terminal app, or the Controller
  mode cannot move the mouse or press keys (games don't need this).

If macOS doesn't prompt, add the terminal manually with the **+**
button in each list, then restart the terminal.

## Run

```bash
python main.py            # menu: press 1 / 2 / 3, Q quits
python main.py controller # straight into a mode
python main.py fruit
python main.py pong
```

In every mode **Q** quits back to the menu (or exits if launched
directly). Games: **R** restarts after game over.

## Gesture cheat-sheet (Controller mode)

Control starts **OFF** so you never fight your own mouse — press **C**
to toggle it on/off. The overlay always shows the status and the
gesture it currently sees.

| Gesture | Action |
|---|---|
| Index point | Move cursor (central camera region maps to full screen) |
| Pinch (thumb + index) | Mouse down; hold + move = drag; release = mouse up |
| Open-palm swipe ←/→/↑/↓ | Arrow key (game control) |
| Fist | Space bar |
| **C** key | Toggle control on/off |
| **Q** key | Quit |

Tips: sit ~50–80 cm from the camera, decent front lighting, one hand
in frame. Pinch uses hysteresis (press/release at different
thresholds) so holding a drag doesn't chatter.

## Project layout

```
main.py                     launcher / menu
gesture_arcade/
  gestures.py               PURE gesture engine (classify, swipe, smoothing)
  fruit_logic.py            PURE fruit-slice rules (physics, slicing, lives)
  pong_logic.py             PURE pong rules (ball, AI, scoring)
  tracking.py               webcam + MediaPipe wrapper (mirrored frames)
  overlay.py                skeleton / HUD drawing helpers
  controller.py             Mac mouse+keyboard control app
  fruit_game.py             Fruit Slice renderer
  pong_game.py              Hand Pong renderer
tests/                      38 unit tests, no camera needed
```

Run tests anytime (no dependencies needed beyond the standard library):

```bash
python -m unittest discover -s tests -v
```

## Roadmap ideas

- Two-hand mode (second hand = modifier / second paddle)
- Pinch-and-twist volume, two-finger swipe for macOS Spaces
- Gesture profiles per game (remap swipes/fist to any keys)
- Slice-direction bonus in Fruit Slice (combo scoring done)
- Record/replay a gesture macro (wave = run a shortcut sequence)
