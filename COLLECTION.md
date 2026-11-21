# EchoTouch data collection guide

How to record the EchoTouch gesture dataset with the tools in `echotouch/collect/`. The design reasoning is in [PLAN.md](PLAN.md) (§2 gestures, §6 data collection, §7 QC).

The same tool and the **same recording protocol** serve both scales:

| Scheme | Who | Where | Length |
|---|---|---|---|
| **One-day** (`single_day` preset) | You only | ≥ 2 rooms | 6 blocks + 60 min of free activity |
| **Two-day** (`multi_day` preset) | You + ≥ 4 others | ≥ 3 rooms | You 6 blocks; others 3 blocks + 5 min each; 120 min of free activity in total |
| **Friends kit** (`friends` preset) | You + ≥ 5 friends, each on **their own MacBook** | each in their own room | One self-guided **~20 min `session`** per person (6 gestures), sent back as one zip |

Every block is recorded identically in both schemes, so one-day data counts directly toward the two-day dataset. If you start with the one-day scheme and later add people, nothing is re-recorded. The preset only changes the targets that `status` reports against.

---

## Command overview

Run everything from the repo root.

| Command | What it does |
|---|---|
| `uv run python -m echotouch.collect session` | **Self-guided ~20 min session** in one full-screen window (what friends run; §0) |
| `… bundle` | Build the kit zip to send to friends (code + launcher + FRIENDS.md, no data) |
| `… import <zip> [<zip> …]` | Verify and merge friends' session exports into `data/` (safe to repeat) |
| `… export [--visit ID]` | Re-make a session's export zip (it is made automatically at the end) |
| `uv run python -m echotouch.collect devices` | List audio devices |
| `… check` | Hardware check (the Phase 0 go/no-go gate) |
| `… participant add [--owner] [--handedness left]` | Register a participant (pseudonymous ID: P01, P02, …) |
| `… participant list` | List participants |
| `… practice -p P02 -r kitchen` | Practice run: 1 rep per gesture, **not** used as training data |
| `… block -p P01 -r home-desk` | Record one gesture block (~7 min). The scheduler picks condition A/B/C |
| `… free -p P01 -r home-desk --minutes 20` | Record free activity (everyday laptop use; used as negatives) |
| `… status [--preset multi_day]` | Coverage against targets, and exactly what to record next |
| `… qc <session_id \| all>` | Re-run QC offline on saved sessions |
| `… index` | Write `data/index.csv`, one row per trial (input to the model stage) |

`…` = `uv run python -m echotouch.collect`. Add `--help` to any command for all its options.

---

## 0. Self-guided sessions and the friends kit

One session means **one person, one room, one laptop, about 20 minutes**, with no terminal use after launch. A single full-screen window walks them through every step:

| Step | Time | What happens |
|---|---|---|
| Welcome and consent | 1 min | What is recorded and what isn't. Then 3 questions: handedness, room type, desk or lap. A random ID like `F-K7Q3` is created (no names). |
| Checklist | 30 s | Charger, Do Not Disturb, no call apps, no headphones. It warns if the audio route isn't the laptop's own speakers and mic. |
| Sound check | ~40 s | A shortened `check`. **Fails on low SNR** (or a silent mic, meaning a missing permission) with retry; then "stop and make the file", which exports just the report. Other warnings can be overridden. |
| Practice | ~1 min | 1 rep of each gesture. Saved as `practice`, never used for training. |
| Blocks 1–3 | 3 × ~5 min | 58 trials each: 6 gestures × 8 + 3 idle + 3 hover + 4 random motion. Conditions `near_quiet`, `mid_music` (music from their **phone**) and `far_room`, in an order **rotated per person**. Same keys as `block` (R redo, P pause, ESC ×2 end the block early). |
| Normal use | 2 min | The window shrinks to a small always-on-top timer with ideas ("scroll a web page", "take a sip"). A "Stop early" button keeps anything over 30 s. |
| Export | — | Writes `data/outbox/echotouch_<ID>_<date>.zip` and shows it in Finder |

**Per person:** 24 trials of each of the 6 gestures, 30 prompted negatives and 2 minutes of free use. The gestures, reps, conditions, volume and free-use length all live in the `session:` section of `configs/collect.yaml`. Freeze them before sending the kit out.

**Robustness built in:**
- Progress is saved after every step in `data/visits/<visit_id>.json`. If they quit (Cmd+Q, a crash, ending the day), double-clicking again offers **continue / stop and make the file / start a new session**. A block that was cut short is kept as an `aborted` session and recorded again in full on resume.
- The system volume is set to `system_volume` (60%) before every step and restored at the end. The Mac model, macOS version and actual volume go into every `meta.json`.
- The export zip has a manifest with a SHA-256 for every file. The hardware check's raw audio (unfiltered, includes 6 s of talking) **is never exported**.

### Sending the kit to friends

```bash
uv run python -m echotouch.collect bundle     # → dist/echotouch-kit-<date>.zip (~100 kB)
```

Send them that zip; [kit/FRIENDS.md](kit/FRIENDS.md) is inside it as their instructions. They:
1. unzip it,
2. double-click `run_session.command` (right-click → Open the first time),
3. click **Allow** for microphone access,
4. follow the screen, then send back `echotouch_F-XXXX_<date>.zip`.

The launcher installs [uv](https://docs.astral.sh/uv/) if it's missing; uv then downloads Python 3.12 and the locked dependencies (`uv.lock`), about 150 MB on the first run.

**Before sending it out**, run the whole thing yourself once on real hardware:

```bash
uv run python -m echotouch.collect session --participant P01      # your own session; you stay P01
```

It's worth doing a dry run on a friend's laptop with you present. The things most likely to go wrong (Gatekeeper, the mic permission prompt, a weaker speaker model) all show up in the first 2 minutes.

**Export size:** about 4–6 MB per minute of recording (48 kHz 24-bit FLAC), so **roughly 80–130 MB per session**. That's fine for AirDrop, Google Drive or WeTransfer, but too big for email.

### Importing what comes back

```bash
uv run python -m echotouch.collect import ~/Downloads/echotouch_F-*.zip
uv run python -m echotouch.collect status --preset friends
```

`import` does the following:
- **Verifies every file's checksum.** A corrupted transfer is refused, so ask for the file again.
- **Accepts only the expected file names.** No other paths are written.
- **Adds the participant** if they're new.
- **Copies each session into `data/sessions/`.** Sessions already present are skipped, so re-importing or importing a later "resumed" export is safe.
- **Stores the visit file and hardware-check report** under `data/visits/` and `data/hwcheck/<visit_id>/`.
- Refuses an **ID collision**: the same `F-XXXX` with a different creation time.

`status --preset friends` shows the 6 session gestures, the per-person block counts (a target of 3), the conditions per person (`near_quiet×1 mid_music×1 far_room×1`) and the rooms. For anyone with fewer than 3 blocks, it suggests asking them to resume. `index` includes `visit_id` and `mac_model` columns for leave-one-laptop-out analysis.

### Testing the wizard without hardware

```bash
ECHOTOUCH_DATA=/tmp/et-sim uv run python -m echotouch.collect session --sim --quick --free-minutes 0.3 --windowed
```

---

## 1. One-time setup

1. **Install:** `uv sync` (creates `.venv` with Python 3.12 and all dependencies).
2. **macOS permissions** (System Settings → Privacy & Security):
   - **Microphone:** allow the app you run commands from (Terminal, iTerm, or VS Code). macOS asks on first use. If recordings are silent, this is why.
   - **Input Monitoring:** only for `free` recordings, which log key and trackpad *activity* (never which key). Allow the same app. If you skip this, use `--no-input-log`.
3. **Sound settings for every session:**
   - Output: **MacBook speakers** (no Bluetooth or headphones). Input: **MacBook microphone**.
   - **Fix the output volume** at one level, about 50–70%, and keep it the same for every session. The probe is played through the system volume.
   - Turn on **Do Not Disturb**, so notification sounds don't land in recordings.
   - Close video-call apps. Some (Zoom, Teams, WeMeet) install virtual audio devices or grab the mic.
   - Plug in the charger, so low-power modes don't throttle audio.
4. **Test without hardware** (optional; plays no sound):
   ```bash
   uv run --group dev pytest -q
   ECHOTOUCH_DATA=/tmp/et-sim uv run python -m echotouch.collect participant add --owner
   ECHOTOUCH_DATA=/tmp/et-sim uv run python -m echotouch.collect block -p P01 -r test --sim --quick
   ```
   `--sim` uses a simulated speaker, mic and hand. Simulated sessions are excluded from `status` and `index`.

---

## 2. Hardware check (do this before any real data)

```bash
uv run python -m echotouch.collect check
```

It takes about 40 s. Keep your hands away and stay quiet, then **talk when asked**. It plays a chirp on each speaker, then the probe, and reports:

| Check | Gate | If it fails |
|---|---|---|
| **Tone SNR** for each configured tone | ≥ 30 dB for at least 4 tones per speaker | Read the speaker-response table and move tones to where the response is strong (edit `configs/tones.yaml`) |
| **Phase drift** of the direct path | < 0.1 rad/min | Re-run with everything still. If it persists, the clocks aren't coherent: use a single USB audio interface for both input and output |
| **Talk Δ** (tone level change while you talk) | < 1 dB | The input has automatic gain control or processing. Turn off "Voice Isolation" / mic modes in Control Center, or use another input |
| **Buzz** (broadband rise < 15 kHz, intermodulation peaks) | < 3 dB, no peaks | Lower `probe_peak_dbfs` (e.g. −18) or drop tones |
| **Your ears** | You hear nothing | Lower the level, or shift tones up (≥ 19 kHz) |

**Editing `configs/tones.yaml`:**
- Every tone must be a **multiple of 500 Hz**.
- Keep left and right **interleaved** (left 18.0/19.0/…, right 18.5/19.5/…).
- If high tones are weak, **drop tones rather than narrowing the spacing**. The minimum is 2 per speaker.
- Re-run `check` after any change.

> **Freeze `tones.yaml` once real collection starts.** Every session saves its exact tones in `tx.json`, but mixing tone grids in one dataset makes training harder. If you must change it, start a new data folder (`ECHOTOUCH_DATA=…`).

---

## 3. Register participants

```bash
uv run python -m echotouch.collect participant add --owner                 # you, first
uv run python -m echotouch.collect participant add --handedness left --notes "large hands"
```

- IDs are pseudonymous (P01, P02, …). **Never put real names in the data folder.** Keep any ID-to-name mapping elsewhere.
- **Consent:** tell participants the tool plays high-pitched tones (some people under ~25 can hear 18 kHz) and records audio. Saved audio is high-passed at 15 kHz, which removes intelligible speech.

---

## 4. Briefing and practice (each new participant, ~5 min)

1. **Seat them** normally at the laptop: on a desk, lid at about 110°.
2. **Explain the gesture zone:** 5–40 cm above the keyboard, in front of the screen. Between trials, hands **rest in the lap or beside the laptop, not on the keyboard**.
3. **Demonstrate each gesture once.** The definitions are shown on screen too (`configs/gestures.yaml`):
   - Use an **open palm** for taps, push and pull. Taps with only the fingers detect poorly.
   - **Left/right/clockwise are from the participant's point of view.**
   - Push and pull end with the hand **held** in place. Then return to rest.
   - Natural variation in speed and style is *good*. Don't coach people into identical movements.
4. **Run a practice block** (1 rep of each gesture, ~1.5 min). It is saved as `practice` and never used for training:
   ```bash
   uv run python -m echotouch.collect practice -p P02 -r kitchen
   ```

---

## 5. Recording a gesture block (~7 min)

```bash
uv run python -m echotouch.collect block -p P01 -r home-desk [--placement desk|lap] [--lid-angle 110]
```

- **Room names:** short and **consistent** (`home-desk`, `kitchen`, `office`). They define the leave-one-room-out test.
- **Condition:** chosen automatically. The scheduler gives each person the condition they've done least, prefers one not yet recorded in this room, and rotates the order across people. Override with `--condition A|B|C`.

| Condition | Hand distance | Background (set up before pressing SPACE) |
|---|---|---|
| A | near, 5–15 cm | quiet |
| B | mid, 15–30 cm | music playing **on this laptop** at a moderate volume |
| C | far, 25–40 cm | speech or café noise from **another device** about 1 m away |

**What happens:**
1. A full-screen intro shows the condition's setup. Do the setup, then press **SPACE**.
2. **Calibration (~16 s):** silence, a chirp on each speaker, probe fade-in, then 10 s idle to measure the noise floor. **Hands away, stay quiet.**
3. **78 trials** in random order: 11 gestures × 6, 2 idle, 2 hover, 8 random-motion prompts. Each trial goes:
   - "Next: …" with the instruction and start position (1.5 s)
   - **GO** with a progress bar: perform the gesture once (2.5 s)
   - "Relax", with live QC feedback (1.2 s)
4. **Summary screen** with QC results. Press **SPACE** to close.

**Keys** (all ignored during GO, so typing prompts can't trigger them):

| Key | Effect |
|---|---|
| **R** | Redo the last trial: it's marked invalid and re-queued at a random later point. Use it for a wrong gesture, a late start, a sneeze, or "⚠ no motion detected" |
| **P** | Pause or resume. Pausing during "Next" cancels that trial and re-queues it |
| **ESC ×2** | End the block early. Everything recorded so far is kept (status `aborted`) |

**Live QC feedback** after each trial:
- ✓ **Detected:** exactly one motion event in the trial window. This is what we want.
- ⚠ **No motion detected:** the gesture was too small, too far, or too early or late. Press **R**.
- ⚠ **N motion events:** fine if it was one clean gesture (circles and double taps sometimes split). Otherwise press **R**.
- During still trials, ⚠ means the hand moved. Press **R**.

**End-of-block QC target:** ≥ 90% of gesture trials with exactly one event. If a block falls short, check the flagged trials. Typical causes: gestures performed outside the zone, hands left on the keyboard, a noisy room, or the volume set too low. Then record another block. Never delete data: low-QC blocks are still usable and simply weighted or filtered later.

**Pacing:** take a 2–3 minute break between blocks. Change the laptop placement or lid angle between some blocks (and pass `--placement` / `--lid-angle`) to add variety.

---

## 6. Free-activity recordings (negatives)

```bash
uv run python -m echotouch.collect free -p P01 -r home-desk --minutes 20 --activity "email + browsing"
```

The probe runs while the person **uses the laptop normally**: typing, trackpad, talking, drinking, reaching. **No deliberate gestures.**
- It calibrates first (~16 s, hands away), then shows progress every 30 s. **Ctrl+C** stops early; anything over 30 s is kept.
- Key and trackpad *activity* is logged as timestamps for the typing gate (PLAN.md §8.2).
- The final line reports raw motion events per minute. For reference, SoundWave measured 2.5/min at home and 6/min in a café.
- Spread the minutes across rooms and activities. Long sessions while you actually work are the most valuable.

---

## 7. Checking progress

```bash
uv run python -m echotouch.collect status                      # uses default_preset (single_day)
uv run python -m echotouch.collect status --preset multi_day
```

It shows, per participant, blocks done against target, conditions, rooms and free minutes. It also shows rooms against target, valid trials per class (and from how many people), free-activity minutes, blocks below the QC target, and crashed sessions. It ends with a **"Next steps"** list of the exact commands to run. Run it at the start and end of each sitting.

```bash
uv run python -m echotouch.collect qc all      # re-run QC on every session (e.g. after changing qc thresholds)
uv run python -m echotouch.collect index       # data/index.csv: one row per trial with all metadata
```

---

## 8. Run sheets

### A. One-day scheme (you only)

| Time | Step |
|---|---|
| 0:00 | Setup (§1), `check` (§2), `participant add --owner`, `practice` |
| 0:20 | Room 1: `block` ×3 (the scheduler gives A, B, C), with breaks |
| 0:50 | Room 1: `free --minutes 20` while you work |
| 1:15 | Room 2: `block` ×3 (A, B, C again, now in a new room) |
| 1:45 | Room 2: `free --minutes 20` |
| 2:10 | `status`: all single-day targets met. The remaining 20 min of free activity can be recorded any time you work |

Result: 6 blocks ≈ **36 trials per gesture**, 2 rooms, 3 distances, 3 noise conditions, ~1 h of free activity. That's enough for leave-one-room-out evaluation.

### B. Two-day scheme (you + ≥ 4 others)

**Day 1:** run sheet A (your 6 blocks across 2 rooms), plus a **third room** if you can, for example one block and 20 min of free activity at an office or café.

**Day 2:** each other participant (~35 min each):

| Min | Step |
|---|---|
| 0 | `participant add [--handedness left]`, consent, briefing (§4) |
| 5 | `practice -p PXX -r <room>` |
| 8 | `block -p PXX -r <room>` ×3 (the scheduler rotates conditions so each person covers A, B and C in a different order) |
| 30 | `free -p PXX -r <room> --minutes 5` (type an email, browse, chat) |

Spread participants across at least 3 rooms. Run `status --preset multi_day` after each person. Result: about **90+ trials per gesture from 5 people**, plus ≥ 2 h of free activity. This supports leave-one-person-out evaluation, which is the main test of whether the model generalises.

**Scaling up or down:** more people or rooms just means more `block`/`free` runs; `status` tracks everything. To change the targets, edit `presets` in `configs/collect.yaml`. To change the block content (reps, timing, number of negatives), edit `block` and `timing` **before** collection starts, so blocks stay comparable.

---

## 9. What is saved

```
data/
  participants.json                 # P01: {handedness, owner, notes}
  sessions/<date-time>_<P>_<room>_<kind>_<condition>/
    mic.flac       # continuous recording, 48 kHz, 24-bit, all input channels, high-passed at 15 kHz
    tx.json        # tones, speaker channel, phase, amplitude, devices, phase convention
    events.jsonl   # every event, time-stamped as a sample index into mic.flac
    meta.json      # participant, room, condition, distance, placement, lid angle, status, xruns, ...
    qc.json        # per-trial motion-event counts and the block summary
  index.csv                         # from `index`
  hwcheck/<date-time>/raw.wav, report.json
  hwcheck/<visit_id>/report.json    # imported from friends (no raw audio)
  visits/<visit_id>.json            # session-kit progress: steps, block order, answers, machine, exports
  outbox/echotouch_<ID>_<date>.zip  # session exports (manifest.json + participant + visit + sessions)
```

**Event types in `events.jsonl`** (every event has `sample`, the index into `mic.flac`):

| Type | Meaning |
|---|---|
| `session_start`, `session_end` | Recording boundaries (`status`: complete/aborted) |
| `calib_silence_*`, `calib_chirp_*` (`channel`), `probe_on`, `static_reset`, `calib_idle_*`, `floor_span` | Calibration segments at the start of the file |
| `trial_start` | "Next: …" shown (`trial_id`, `label`, `kind`, `prompt`, `position`) |
| `cue` | **GO shown.** The gesture happens in [cue, cue + 2.5 s] (+ reaction time) |
| `trial_end` | End of the perform window |
| `redo` / `trial_aborted` | That `trial_id` is invalid. The re-queued copy has `redo_of` |
| `feedback` | Live QC result (`n_events`) |
| `pause`, `resume` | |
| `key`, `click`, `scroll`, `mouse_move` | User input (in blocks: UI keys; in free sessions: global activity, never key identity) |
| `xrun`, `clip` | Audio dropouts and input clipping |

`label` is the gesture id, or `none` for idle/hover/random trials (`kind` tells them apart). Labels come from the prompts, with no camera. Each gesture's exact timing within the window is found later by the motion detector (PLAN.md §7).

**Crash safety:** audio and events are written continuously. If the app crashes, the session keeps `status: recording` and is still readable. `status` lists such sessions.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| "Audio setup failed" | Run `devices`, then pass `--in-device "MacBook Pro Microphone" --out-device "MacBook Pro Speakers"` |
| Recordings are silent (floor very low, no events ever) | Grant the terminal/VS Code **Microphone** permission, then restart it |
| Most trials "⚠ no motion detected" | Gestures too far or small, volume too low, or the hand starting before GO. Re-run `check`. Lowering `on_margin_db` in `collect.yaml` (e.g. 8) makes QC more sensitive, then run `qc all` |
| Many "⚠ multiple events" | People pausing mid-gesture. Expected for circles and double taps. Otherwise raise `merge_s` (e.g. 0.3) |
| `xrun` events / dropouts | Close other apps, plug in power. Occasional xruns are logged and harmless |
| `clip` events | Something loud near the mic, or music too loud in condition B |
| "keyboard/trackpad logging is not working" | Grant **Input Monitoring**, or use `--no-input-log` |
| Stuck in full screen | ESC twice ends the block. `--windowed` runs in a normal window |
| Friend: "cannot be opened because it is from an unidentified developer" | Right-click `run_session.command` → Open → Open. Or in Terminal: `bash ` then drag the file in |
| Friend: "The microphone recorded silence" | System Settings → Privacy & Security → Microphone → enable Terminal, then quit and relaunch |
| Friend: "speakers are too quiet at our tones" | Laptop's own speakers selected? Nothing else playing? If it fails again, that MacBook can't be used. The exported report (`hwcheck/<visit>/report.json`) shows per-tone SNR |
| Friend's export missing a block | They quit early. Ask them to relaunch → **continue**, then send the new zip (import skips what you already have) |
| The tone is audible or annoying | Lower `probe_peak_dbfs` or move tones up, then re-run `check` (before collection starts) |
