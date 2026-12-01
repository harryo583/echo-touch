# EchoTouch data collection guide

How to record the EchoTouch gesture dataset with the tools in `echotouch/collect/`. The design reasoning is in [PLAN.md](PLAN.md) (§2 gestures, §6 data collection, §7 QC).

The same tool and the **same recording protocol** serve both scales:

| Scheme | Who | Where | Length |
|---|---|---|---|
| **One-day** (`single_day` preset) | You only | ≥ 2 rooms | 6 blocks + 60 min of free activity |
| **Two-day** (`multi_day` preset) | You + ≥ 4 others | ≥ 3 rooms | You 6 blocks; others 3 blocks + 5 min each; 120 min of free activity in total |
| **Friends kit** (`friends` preset) | You + ≥ 5 friends, each on **their own MacBook** | each in their own room | One self-guided **~25 min `session`** per person, run once (6 gestures), sent back as one zip |

Every block is recorded identically in both schemes, so one-day data counts directly toward the two-day dataset. If you start with the one-day scheme and later add people, nothing is re-recorded. The preset only changes the targets that `status` reports against.

---

## Command overview

Run everything from the repo root.

| Command | What it does |
|---|---|
| `uv run python -m echotouch.collect session` | **Self-guided ~25 min session** in one full-screen window (what friends run; §0) |
| `… bundle` | Build the **self-contained** friends kit (`dist/EchoTouch-Kit-<date>.zip`, ~160 MB, no install or internet needed on their Mac) |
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

One session means **one person, one room, one laptop, one run of about 25 minutes**, with no terminal use after launch. It's designed to be easy to follow: the participant does **short sets of one gesture, once per beep**, and presses SPACE between sets.

| Step | Time | What the participant sees |
|---|---|---|
| Welcome, session name, 3 questions, quick check | 1–2 min | They type a **session tag**: first name + number, e.g. `harry-1` (just `harry` becomes the next free number). Then hand, room type, desk or lap; charger, no headphones, Do Not Disturb, phone nearby. |
| Sound check | ~45 s | Stay still and quiet, hear a sweep and a few beeps, then talk for 6 s. **Fails on low SNR or a silent mic** (with retry). |
| How it works | 1 screen | "Every time you hear a beep, do the gesture once. Press SPACE between sets." |
| Part 1: close (5–15 cm), quiet | ~7 min | 9 short sets (below), in random order |
| Part 2: a bit farther (15–30 cm), music from their phone | ~7 min | the same 9 sets, reshuffled |
| Part 3: far (25–40 cm), room as is | ~7 min | the same 9 sets, reshuffled |
| Normal use | 2 min | The window shrinks to a timer; they use the laptop normally |
| Done | | The zip is written and shown in Finder |

**The 9 sets in each part** (each one: ready screen → SPACE → 3-2-1 → beeps → "✓ Nice!"):

| Set | Beeps | What they do on each beep |
|---|---|---|
| Tap | 16 | one tap |
| Double tap | 16 | two quick taps |
| Push, then pull | 16 | alternate: push and hold, pull back and hold |
| Pull, then push | 16 | the same, starting with pull |
| Swipe left, then right | 16 | alternate left and right sweeps |
| Swipe right, then left | 16 | the same, starting with right |
| Stay still | 14 | nothing (hands in lap) |
| Hold your hand still | 10 | nothing (hand raised above the keyboard) |
| Everyday movements | 6 | the prompt on screen (reach for a cup, scratch your face, …) |

**Per person:** **48 trials of each of the 6 gestures** (exactly balanced), 42 still, 30 hover and 18 everyday-movement negatives, plus 2 minutes of free use.

**Why it's built this way (keeping the data good for training):**
- **Paced, not self-timed.** A beep marks each trial, and its timestamp is the **exact audio sample where the beep started playing**, taken from the output renderer. Each trial's window runs to the next beep (`window_s`).
- **Jittered beeps** (2.0–2.8 s apart) make people react to the beep instead of falling into a rhythm, so gesture onsets stay well defined.
- **Alternating pairs** (push/pull, left/right) make each "return to start" movement a labelled gesture of its own, not an unlabelled motion that looks like the opposite class. Each pair is done in both orders.
- **Beeps also play in the still and hover sets**, so a beep never predicts a gesture.
  - **Audibility:** the beep is 1 kHz (below the 15 kHz high-pass, so it's absent from saved audio).
  - **Hardware check:** it plays beeps over the probe and runs the live motion detector. If beeps cause false motion on that laptop (speaker nonlinearity), the session automatically switches to **visual-only cues**. This is logged as `audio_cues`.
- **Shuffled set order** in every part and for every person; the distance order (close → far) is fixed because it's easiest to follow.
- **Short sets with SPACE between them** let people rest and reset, which limits fatigue and sloppy repetitions. After each set, the live detector checks that most beeps produced motion, or that a still set really was still. If not, it says what to change and offers **R** to redo the set (the old attempt is marked invalid).
- **Data format is unchanged:** each part is one continuous recording with calibration, and every beep is a normal trial (`cue`/`trial_end` events, plus `set_id`, `rep`, `window_s`). `qc`, `status`, `index` and `import` work as before. `index` adds `set_id`, `rep` and `window_s` columns, so training can, for example, drop the first rep of each set.

The gestures, sets, beep counts, distances and cue sound all live in the `session:` section of `configs/collect.yaml`. Freeze them before sending the kit out.

**Robustness built in:**
- Progress is saved after every step in `data/visits/<visit_id>.json`. If they quit (Cmd+Q, a crash, ending the day), double-clicking again offers **continue / stop and make the file / start a new session**. A part that was cut short is kept as an `aborted` session and recorded again in full on resume.
- The system volume is set to `system_volume` (60%) before every step and restored at the end. The Mac model, macOS version and actual volume go into every `meta.json`.
- The export zip has a manifest with a SHA-256 for every file. The hardware check's raw audio (unfiltered, includes 6 s of talking) **is never exported**.

### Sending the kit to friends

```bash
uv run python -m echotouch.collect bundle     # → dist/EchoTouch-Kit-<date>.zip (~160 MB)
```

The kit is **fully self-contained**: a standalone Python 3.12 and every library, for both Apple Silicon and Intel Macs. The friend's laptop needs nothing installed and no internet. AirDrop the zip; it unzips to:

```
EchoTouch Kit/
  READ ME FIRST.html          step-by-step guide for your friend (opens in the browser)
  Start EchoTouch.command     double-click to record a session
  Recordings to send/         each finished session's zip appears here
  app/                        code + configs (+ data/ once they record)
  runtime/arm64, runtime/x86_64   bundled Python + libraries
```

What the friend does (all of it is in `READ ME FIRST.html`):
1. Double-click `Start EchoTouch.command`. The first time, macOS blocks it because it's unsigned: on macOS 15 they click **System Settings → Privacy & Security → Open Anyway**; on 12–14 they right-click → **Open**. The guide also gives a Terminal fallback that always works.
2. Click **Allow** for microphone access.
3. Follow the screen (~25 min): short sets, once per beep, SPACE between sets.
4. Send back the zip from `Recordings to send`.

**Session tags.** The tag names the export (`echotouch_harry-1_F-K7Q3_<date>.zip`), the session folders (`…_block_near_quiet_harry-1`) and the visit. It's also in every `meta.json` and in an `index.csv` column (`session_tag`), and `import` prints it. On the same laptop, the same name means the same person: `harry-2` reuses harry-1's anonymous ID (`F-K7Q3`), so their sessions group together for leave-one-person-out. A tag can't be reused on one laptop. Analysis still keys on the random participant ID. Two different friends who both type `alex` on *different* laptops stay different people.

**One run per person is the plan.** If someone does want to record again (another room), or a housemate wants to join, the kit handles it. Someone recording again types their name with the next number (`harry-2`) and keeps their ID. A new person types their own name. Every run makes its own zip, and `import` takes them all.

**How it's built** (`echotouch/collect/kitbuild.py`):
- **Pythons:** downloads standalone CPython builds for both CPU types with `uv python install`.
- **Libraries:** installs the **locked** versions from `uv.lock` into each, as wheels for macOS 12+ only. pynput is left out because sessions don't log keystrokes.
- **Pruning:** drops the unused parts of the standard library and every Qt module and framework outside the dependency closure of QtCore, QtGui and QtWidgets, which saves about 185 MB per CPU type.
- **Smoke test:** imports everything and opens a Qt window with both runtimes (Intel via Rosetta).
- **Zip:** made with `ditto`, so permissions and symlinks survive.
- **Launcher:** clears the macOS quarantine flag on the kit folder, so the bundled Python isn't blocked file by file. It picks the runtime for the Mac and keeps all data inside the kit folder.

Rebuild the kit after changing code or configs. **Don't change the `session:` config once friends have started**, so all sessions stay comparable.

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

Then check the recordings properly (audio integrity, stalls, probe dropouts, clock, labels, reaction times):

```bash
uv run python -m echotouch.collect verify      # → reports/verify/verify_<time>.md
uv run python -m echotouch.collect index       # data/index.csv; train only on rows with usable=True
```

`verify` writes `verify.json` next to each imported session in `data/` (never into the zips). Trials it can't trust, such as those where the probe vanished because the laptop was muted mid-set, are listed there and get `usable=False` in `index.csv`.

`status --preset friends` shows the 6 session gestures, the per-person block counts (a target of 3), the conditions per person (`near_quiet×1 mid_music×1 far_room×1`) and the rooms. For anyone with fewer than 3 blocks, it suggests asking them to resume. `index` includes `visit_id` and `mac_model` columns for leave-one-laptop-out analysis.

### Testing the wizard without hardware

```bash
ECHOTOUCH_DATA=/tmp/et-sim uv run python -m echotouch.collect session --sim --quick --free-minutes 0.3 --windowed
# or the built kit itself, exactly as a friend runs it:
bash "dist/build/EchoTouch Kit/Start EchoTouch.command" --sim --quick --free-minutes 0.3 --windowed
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
| Friend: "cannot be opened" / "Not opened" | macOS 15: System Settings → Privacy & Security → **Open Anyway**. macOS 12–14: right-click `Start EchoTouch.command` → Open. Always works: in Terminal type `bash ` and drag the file in |
| Friend's Mac is older than macOS 12 | Not supported (Qt 6.8 needs 12+). The launcher says so |
| Friend: "The microphone recorded silence" | System Settings → Privacy & Security → Microphone → enable Terminal, then quit and relaunch |
| Friend: "speakers are too quiet at our tones" | Laptop's own speakers selected? Nothing else playing? If it fails again, that MacBook can't be used. The exported report (`hwcheck/<visit>/report.json`) shows per-tone SNR |
| Friend's export missing a block | They quit early. Ask them to relaunch → **continue**, then send the new zip (import skips what you already have) |
| The tone is audible or annoying | Lower `probe_peak_dbfs` or move tones up, then re-run `check` (before collection starts) |
