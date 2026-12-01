# EchoTouch app

Full-screen gesture control using the MacBook's own speakers and microphone.

```bash
./app/EchoTouch.command                  # or double-click it in Finder
uv run python -m echotouch.runtime       # the same, from a terminal
```

The first start trains a model from `data/` if `models/latest` doesn't exist yet (`python -m echotouch.model.export`, about 5 minutes).

## Using it

1. **Keep your hands still for about 5 seconds** while it listens to your room.
2. **Gesture about a hand's width above the keyboard**, the same way as in the recording sessions.
3. **Watch for the response.** A green ripple means it felt motion. About a second later the recognised gesture appears at the top with its confidence.

| Where | Swipe ← → | Push | Pull | Tap | Double tap |
|---|---|---|---|---|---|
| Card deck | browse cards | open card | – | card's quick action | – |
| Photos | flip pictures | fill / fit | close | pause / resume slideshow | close |
| Music | next / previous track | volume up | volume down | play / pause | close |
| Sonar | – | – | close | freeze / live | close |
| Desktop mode | switch desktops | volume up | volume down | play / pause | back to the stage |

**Quit:** click **✕** (top right), **right-click** anywhere, or press **Esc**. In desktop mode, click the floating panel to come back, or its ✕ to quit.

**Keyboard fallback and testing:** `1`–`6` or the arrow keys, Space and Return fire gestures by hand.

## Models

Every trained live model is kept in `models/<name>/`, and `models/latest` points to the newest. Each `model.json` records:
- the people it was trained on
- its new-person accuracy, if it was exported with `--eval`

To use an older model:

```bash
./app/EchoTouch.command --model models/echotouch_rt_20261130-1151
```

To make an older model the default again:

```bash
ln -sfn echotouch_rt_20261130-1151 models/latest
```

The notebook (section 13) compares the models.

## Good to know

- **Confidence threshold.** A gesture only acts when the model is at least 45% sure; change it with `--threshold`. Below that, you'll see "?".
- **Return-stroke suppression.** After a swipe or push, the movement back (the opposite gesture) is ignored for 1.5 s, so browsing doesn't bounce.
- **Photos.** By default this card shows the macOS aerial screensaver stills (landscapes, underwater, Earth from space, cities), read from the system folder. Opening it starts a slow-zoom slideshow (6 s per picture). Use your own pictures with `--photos ~/Pictures/SomeFolder`.
- **Volume.** It's set to 60% while running and put back on exit. It never goes below 30%, because the sonar plays through the speakers.
- **Permissions.** Media keys and desktop switching need **Accessibility** for your terminal or VS Code (System Settings → Privacy & Security → Accessibility). Volume works without it. A warning at the bottom tells you if something was blocked.
- **Accuracy.** The model was trained on 3 people and is about 65% right for someone new, which includes you. If it misses, repeat the gesture a bit bigger and closer. Recording your own session (`python -m echotouch.collect session --participant P01`) and re-exporting will make it much better for you.
- **No speakers?** `--sim` runs with a simulated speaker and microphone. Shift+1…6 makes the simulated hand move, so the whole pipeline runs.
