# EchoTouch: Acoustic Gesture Control

Touchless control of a laptop by **sound instead of a camera**. The laptop's own speakers emit near-ultrasound tones (inaudible to most adults). The microphone hears their echoes off your hand, and phase and Doppler shifts in those echoes reveal how the hand moves. Inspired by [HoloTouch](https://github.com/harryo583/holotouch), which does gesture control with a webcam.

**Priority order:** (1) accuracy on people and rooms the model has never seen, (2) a demo that feels great, (3) number of gestures. Data collection covers a **wide vocabulary**; we **ship only the gestures that pass the out-of-sample bar** (§10).

**Time budget:** about 2 focused days. A one-day minimum path is given in §13.

---

## 1. The end result

A menu-bar app with a small translucent **"sonar HUD"** in the corner of the screen. The HUD shows a pulsing ring that lights up when it senses your hand, a live echo waterfall, a distance bar, and a toast naming each recognised gesture.

**Demo script (the "cool" bar):**
1. Tape over the webcam and turn off the lights. Music is playing.
2. **Tap the air** above the keyboard. The music pauses. Tap again and it resumes.
3. **Push** toward the screen. A volume dial appears on the HUD. Move your hand slowly in or out and the volume follows **millimetre-precise** hand motion, like turning a physical knob. Hold still for a second and the dial closes.
4. **Pull** back. A brightness dial opens and works the same way.
5. **Swipe right/left** (if Tier 2 ships). Next or previous track.
6. Start typing. **Nothing fires.**
7. A friend sits down and it works for them too, with nothing more than an optional 20-second enrolment (§9.4).

**Selling points:** no camera, no images ever captured, works in the dark, no extra hardware, and continuous control finer than a camera can resolve.

**Success criteria for the shipped gestures (measured on held-out people, §10):**

| Metric | Target |
|---|---|
| Macro-F1, Tier 1 (tap, push, pull vs. none) | ≥ 95% |
| Per-class F1 for every other shipped gesture | ≥ 90% |
| False activations on everyday-activity audio (typing, reaching, talking, music) | ≤ 1 per hour |
| Latency from end of gesture to action | < 250 ms |
| Dial jitter while the hand is held still | < 1 mm |

---

## 2. Gesture vocabulary

All classes are **collected**. The **tiers** set the order in which they are tried for shipping, ranked by how distinct their echo signatures are expected to be across people.

| Tier | Gesture | Definition (performed 5–40 cm above the keyboard, in front of the screen) | Expected echo signature | Action |
|---|---|---|---|---|
| 1 | **Tap** | Quick downward/forward dab of the open hand and back, < 0.4 s | Toward then away, short | Play/pause |
| 1 | **Push** | Open palm moves toward the screen ~10 cm and stays | Sustained toward | Open volume dial |
| 1 | **Pull** | Open palm moves away from the screen ~10 cm and stays | Sustained away | Open brightness dial |
| 2 | **Swipe left / right** | Flat hand sweeps sideways across the keyboard ~25 cm | Left and right tone groups see approach and recede in opposite order | Previous / next track |
| 3 | **Double tap** | Two taps within 0.5 s | Toward-away twice | Cycle mode (media ↔ desktop) |
| 3 | **Swipe up / down** | Hand sweeps vertically in front of the screen | Mostly a change in range | Mission Control / show desktop |
| 3 | **Circle CW / CCW** | Hand traces a ~15 cm circle, ~1 s | Alternating toward and away, phase-offset between the two speakers | Seek forward / back |
| 3 | **Grab** | Open hand closes into a fist | Small Doppler spread plus a drop in amplitude | Screenshot |

**Collected "none" classes** (never shipped as gestures, all used as negatives):
- **idle:** no hand in the gesture zone
- **hover:** hand held still in the zone
- **random motion,** each prompted separately: reach for a mug, scratch your face, adjust the lid, wave at someone, use the trackpad, type a sentence, lean back, run a hand through your hair
- **continuous everyday-activity recordings** (§6.5)

**Session-kit subset.** The self-guided ~25 min session that friends run (§6.3) collects **six gestures**: tap, double tap, push, pull, swipe left, swipe right. That's every Tier 1–2 gesture plus double tap, the most promising Tier 3 one. Fewer classes mean 48 reps per gesture per person in one sitting, and more reps per person matter more for cross-person accuracy than extra classes. The remaining Tier 3 gestures are still recorded in the owner's own `block` runs, so they can be revisited.

Push and pull are performed as discrete gestures, and they also open a mode in which **rules** (not the classifier) map fine phase displacement to a value (§8.3). This makes the most impressive feature, millimetre-precise dials, independent of classifier accuracy.

---

## 3. Lessons from SoundWave (Microsoft Research, CHI 2012)

SoundWave sensed gestures with **one 18–22 kHz pilot tone**, a 2048-point FFT at 44.1 kHz, and **purely rule-based detection** with no training data. Its accuracy test covered 3 users × 5 gestures × 10 reps × 2 locations (a ~45 dB home and a ~72 dB cafeteria) × 2 sessions = 600 gestures, scoring 87–100%. It ran on **11 computers with no threshold changes**. Lessons this plan adopts:

| SoundWave finding | How EchoTouch uses it |
|---|---|
| Thresholds **relative** to the tone's own peak (motion = the spectrum stays above **10% of the tone peak**) carried across devices and volume levels | Every feature and threshold is expressed **relative to each tone's static level and the room's noise floor**, measured at startup (§5.4) |
| Automatic tone selection by a 500 ms sweep; "consistently favors 18–19 kHz" | Startup chirp per speaker channel; Phase 0 fixes the tone grid to the best band on the target laptop (§4) |
| Raw motion events: 2.5/min at home, 6/min in a café; requiring **N = 4 consecutive frames (~185 ms)** cut false gestures to **0** in a 1-hour test | A motion detector with a minimum duration and hysteresis acts as the first stage (§7) |
| **Typing caused many false events**; they turned sensing off during typing, like trackpads do | **Typing gate:** suppress events that start within 300 ms of a key press or trackpad click (§8.2), *and* include typing as a negative in training |
| Quick taps scored worst, because people moved fingers instead of palm | Define taps as **open-palm** in the instructions; check tap per-class F1 specifically |
| Music did not hurt; it seldom has energy above 18 kHz | Include music-playing blocks in collection to confirm this |
| Rules capture direction, speed and proximity well but have **no left/right sense** with one tone | **Stereo split transmit** (§4.2) plus a learned classifier for lateral and compound gestures |

What EchoTouch adds beyond SoundWave: multi-tone coherent phase tracking (sub-mm displacement rather than just direction and speed), two-speaker geometry, a learned classifier trained to reject negatives, and evaluation on held-out people.

---

## 4. Sensing design

### 4.1 Numbers

| Parameter | Value | Reason |
|---|---|---|
| Sample rate | 48 kHz, full-duplex, one device (built-in speakers + mic) | Speaker and mic share a codec clock, so demodulation stays coherent |
| Tone grid | 8 tones, 500 Hz apart, in the best 3.5 kHz of 18–22 kHz (default 18.0–21.5 kHz; prefer starting ≥ 18.5 kHz if the hardware allows, to reduce audibility) | All multiples of 100 Hz, so a 480-sample buffer loops without clicks |
| Tone phases | Schroeder, within each speaker's set | Lower crest factor, more power before clipping |
| Probe level | about −12 dBFS peak, with a limiter | Leaves headroom for music |
| Wavelength λ | ≈1.7 cm at 20 kHz | One 2π phase cycle ≈ 8.6 mm of round-trip hand motion |
| Doppler | `f_d = 2·v·f/c` ≈ ±117 Hz per 1 m/s at 20 kHz | Gestures peak at about 1–2 m/s, so ±233 Hz, inside the ±250 Hz guard |
| Baseband rate | 1 kHz complex (decimate by 48) | |
| Frame rate | 100 Hz (10 ms hop) | |

**Hardware fallback rule:** if fewer than 8 tones are usable, **drop tones instead of narrowing the spacing**. The 500 Hz spacing is fixed by the decimation filter's nulls (§5.1). The minimum is 4 tones (2 per speaker).

### 4.2 Stereo split transmit (decided now, because it can't be added after collection)

Tones are **interleaved across the two speakers**. Left gets 18.0, 19.0, 20.0, 21.0 kHz; right gets 18.5, 19.5, 20.5, 21.5 kHz.

Why:
- **Lateral sensing.** With one mic, each speaker gives a different echo path (left speaker → hand → mic vs. right speaker → hand → mic). A sideways swipe lengthens one path while shortening the other, or changes them in opposite order. This turns left vs. right from "maybe learnable from incidental asymmetry" into a **geometric signal**. Circle direction becomes the phase lead or lag between the two groups.
- **Less buzz.** Each speaker carries tones 1 kHz apart, so its intermodulation products fall at multiples of 1 kHz, and there are fewer of them. Air is linear at these levels, so the two speakers do not intermodulate with each other.
- **Cost:** 4 tones per group instead of 8 reduces per-group protection against fading. This is acceptable because both groups also feed the push/pull features.
- **It can't be undone.** The transmit layout is fixed in the recordings, and the raw audio is kept so everything downstream can be recomputed.

### 4.3 Capture

- Use `sounddevice` (PortAudio → CoreAudio HAL). **Never** use VoiceProcessingIO, which adds AGC, noise suppression and echo cancellation.
- Record **every input channel the device exposes**. Phase 0 checks whether the built-in mic array shows up as one beamformed channel or several.
- **Volume actions control the media app's volume** (Music/Spotify via AppleScript), **not the system volume**. That keeps the probe level constant. Relative normalisation (§5.4) handles any remaining changes.

---

## 5. Signal processing

Everything is computed from saved raw audio, so any step can be changed and recomputed over the whole dataset.

### 5.1 Demodulation (per tone k)
1. Mix down: `x[n]·exp(−j2π f_k n/fs)`.
2. Low-pass and decimate ×48 to 1 kHz with a **cascade of three 96-sample moving averages (sinc³)**. The 2 ms boxcar has exact nulls at every multiple of 500 Hz, which is exactly where every other tone's large static echo sits. Requirement: > 70 dB rejection there.
3. The passband droop is known (0.31 at 233 Hz). Compensate it with a **fixed per-bin gain curve in the spectrogram** (exact and cheap) rather than an extra FIR.

### 5.2 Static removal and phase tracking
- Static estimate `h_k^static`: a slow exponential moving average (time constant ≈ 1 s), **frozen while motion energy is high**, so a hand that stops doesn't get absorbed into the background (needed for the dials).
- Dynamic component `d_k = z_k − h_k^static`.
- Phase: unwrap `arg d_k` at 1 kHz → displacement `Δd = −Δφ·λ_k/(4π)`.
- **Fused displacement per group:** average across that group's tones, weighted by SNR. This rejects tones in a multipath fade.

### 5.3 Representations
| Representation | Definition | Used by |
|---|---|---|
| **Velocity spectrogram** (main model input) | STFT of `d_k` (64-sample Hann window zero-padded to 128, 10 ms hop). Each tone's Doppler axis is **rescaled to velocity** `v = f_d·c/(2f_k)` on a common grid of −2…+2 m/s in 41 bins (10 cm/s). Then **SNR-weighted average across the tones of each group** gives 2 channels (L, R) × 41 × T | CNN |
| Aux streams (10 ms) | Per group: fused displacement (high-passed at 0.3 Hz), phase velocity, relative amplitude change (dB), **Doppler bandwidth** on each side (the SoundWave feature: the furthest velocity bin above noise + 10 dB) | CNN aux branch, trees, rules |
| Motion energy | Total power over all tones in bins with \|v\| > 5 cm/s, in dB above the room noise floor | Detector (§7), static-update freeze |

Design reasons:
- **Velocity axis rather than frequency axis.** The same hand speed shifts 21.5 kHz about 20% more than 18 kHz. Rescaling makes tones agree, so averaging them is valid, and it makes the input almost independent of the exact tone grid. That's useful if a different laptop needs different tones.
- **Averaging tones within a group** raises SNR and shrinks the input from 8 to 2 channels. Fewer inputs means less overfitting with a small dataset. Per-tone channels (8×41×T) are kept as an ablation.
- **A 64 ms window** (not 128) keeps taps (~150–300 ms) resolved in time. The resulting velocity resolution (~13 cm/s) is enough, because fine motion comes from phase in the aux streams.

### 5.4 Normalisation (the SoundWave relative-threshold principle)
At startup, and at the start of each recording block, measure:
1. **Per-tone static amplitude** `|h_k^static|`, which is dominated by the direct speaker → mic path.
2. **Per-velocity-bin noise floor**, from 10 s of idle.

Then:
- Spectrogram power in dB **relative to that tone's static amplitude**. This removes speaker and mic gain, system volume and per-device frequency response.
- **Subtract the noise floor** (spectral subtraction, floored at 0 dB SNR). This removes room and fan noise.
- Global standardisation using training-set statistics. **No per-window normalisation**, because absolute relative level carries information about distance and hand size.

---

## 6. Data collection

### 6.1 Principles
- **One continuous recording per block, with time-stamped events.** We don't save pre-cut clips. Gesture windows, negatives, segmentation and labels can then all be redone later without re-recording.
- **Every timestamp is a sample index in the audio stream** (cue shown, key press, mouse click, redo). Speaker and mic share one clock, so there's no sync problem.
- **No camera.** Labels come from the prompts.
- **Vary everything that will vary in deployment.** Person, room, distance, noise and laptop position are the axes the model must generalise across. Gesture-to-gesture variation within a person matters less.
- **Privacy:** saved audio is **high-pass filtered at 15 kHz**, which removes intelligible speech. The DSP only needs 17.5–22 kHz. Participants get pseudonymous IDs.

### 6.2 Tool: `python -m echotouch.collect` (implemented; usage in [COLLECTION.md](COLLECTION.md))
- Opens the duplex stream and records a **startup calibration** into the same file: silence, a 16–23 kHz chirp on each speaker channel, probe fade-in, then 10 s idle (sets the noise floor).
- Shows a full-screen prompt: "Next: <gesture>" for 1.5 s, then GO with a 2.5 s window, then a 1.2 s rest with live QC feedback. Order is **randomised within each block**, avoiding repeats of the same gesture back to back.
- Keys (ignored during GO): **R** = redo (marks the last trial bad and re-queues it), **P** = pause, **Esc ×2** = end the block.
- Free-activity recordings log global keyboard and trackpad *activity* (never key identity) via `pynput`, run in a subprocess. These feed the typing gate and serve as evidence of hard negatives.
- Live QC after each trial and at the end of the block: the fraction of gesture trials where the detector (§7) found exactly one event in the cue window. Below 90% means instructions or thresholds need attention before continuing.
- **QC motion measure:** the energy of the sample-to-sample change of each tone's 1 kHz baseband, relative to that tone's static level, averaged over tones. Anything stationary contributes nothing, so a push-and-hold doesn't leave a lingering event and no background estimate is needed.
- `status` reports coverage against the chosen preset (`single_day`, `multi_day` or `friends`) and prints the next commands to run. The scheduler rotates conditions A/B/C per participant and spreads them across rooms.
- **`session`: a self-guided full-screen wizard for one person, one room and one laptop, about 25 minutes, run once per person.** It runs three questions, a quick checklist, a shortened hardware check, 3 paced parts (sets of one gesture per beep, SPACE between sets, close → far), 2 minutes of normal use, and an export zip. Progress is saved after every step (`data/visits/`), so quitting and re-running resumes. It sets the system volume to a fixed 60% and restores it afterwards, logs the Mac model, and gives each person a random ID (`F-XXXX`) so IDs made on different laptops never collide. `bundle` builds a **self-contained** kit for friends (standalone Python and locked libraries for Apple Silicon and Intel, macOS 12+, no install or internet needed; each session gets a typed tag such as `harry-1`, and the same name on one laptop keeps the same anonymous ID), and `import` verifies checksums, rejects unexpected paths and merges exports idempotently.

### 6.3 Protocol per participant

**Self-guided session (`session`, what friends run once on their own MacBook, ~25 min): paced sets.**

| Step | Time | Content |
|---|---|---|
| Questions, checklist, sound check | ~3 min | Hand, room type, desk or lap. The hardware check includes a **beep-artifact test**. |
| 3 parts, close → far | 3 × ~7 min | `near_quiet` (5–15 cm), `mid_music` (15–30 cm, music from a **phone**), `far_room` (25–40 cm) |
| Normal use | 2 min | negatives |

Each part has 9 short sets, shuffled per person and part: tap ×16, double tap ×16, push↔pull ×16 in both orders, swipe left↔right ×16 in both orders, still ×14, hover ×10 and everyday movements ×6. In every set, **one beep means one gesture**, with SPACE between sets. Per person, that's **48 trials of each gesture, perfectly balanced**, plus ~90 prompted negatives and 2 minutes of free use.

Design choices for label quality:
- **Exact cue timing:** each cue is the audio sample where the beep started.
- **Jittered intervals (2.0–2.8 s)** prevent anticipation.
- **Alternating pairs** make returns labelled gestures instead of unlabelled confounders.
- **Beeps during still and hover sets** stop the beep from predicting a gesture. A 1 kHz beep is filtered out of the saved audio, and the hardware check falls back to visual-only cues if beeps create false motion on that laptop.
- **Per-set live QC** offers a redo.

The **known costs** of a blocked design, and why they're acceptable:
- **Repeated gestures get more uniform within a set.** This is offset by 6 sets per gesture per person, spread across three distances and both alternation orders.
- **Distance is confounded with time in the session.** It's fixed close → far for simplicity; the set order within each part is shuffled.

**Supervised protocol** (the `block` command, ~30 min; used for the owner's extra data and the full 11-class set):
1. **Briefing (3 min):** the experimenter demonstrates each gesture once and the participant tries each once. Allow natural variation within the definition; that variation is what generalises.
2. **Three blocks, each with a different condition** (rotate the order across participants):

| Block | Distance band | Background |
|---|---|---|
| A | near (5–15 cm) | quiet |
| B | mid (15–30 cm) | music playing from the laptop |
| C | far (25–40 cm) | speech or café noise from another device |

3. **Per block:** 11 gestures × 6 reps + 2 idle + 2 hover + 8 random-motion prompts = **78 trials ≈ 7 min**.
4. **Free-activity recording (5 min):** type an email, browse with the trackpad, talk, drink.

Lateral position (left/centre/right of the keyboard) is randomised per trial and logged. Distance band is logged per block, so depth-layer gestures stay possible later.

### 6.4 Coverage targets
| Axis | Target |
|---|---|
| People | **≥ 5** (you + 4), mixed hand sizes, ideally at least one left-handed |
| Rooms | **≥ 3** distinct rooms (e.g. home desk, kitchen table, office/café). **You record in all of them**, so a leave-one-room-out test is possible on your data |
| Laptop setup | desk, lap, two lid angles (~100°, ~125°); logged per block |
| Laptops | Session kit: **each friend uses their own MacBook**, with the model logged per session. Supervised `block` runs: your laptop. |

**Totals (supervised scheme):** 5 people × 3 blocks × 66 gesture trials ≈ **1,000 gesture trials (~90 per class)**, plus ~300 prompted negatives. You do 6 blocks, which brings it to ~1,200 trials. Each class has data from 5 people, 3 rooms and 3 distances.

**Totals (session kit, `friends` preset):** you plus 5 friends × 48 = **~290 trials per gesture from 6 people, 6 rooms and ~6 MacBooks**, plus ~540 prompted negatives and ~12 minutes of free use. Your extra free-activity hours (§6.5) supply most of the negatives.

**Confound to keep in mind:** in kit data, person, room and laptop change together. Leave-one-person-out (§10) on kit data therefore measures generalisation to a *new person in a new room on a new laptop* at once. That's harder than the supervised scheme, and closer to the real use case. Your own sessions on your laptop across several rooms separate the room effect from the others.

### 6.5 Everyday-activity recordings (for negatives and false-activation measurement)
- **≥ 2 hours total**, probe running, nothing prompted: your normal work across the 3 rooms, plus each participant's 5-minute free-activity segment.
- Used for: hard-negative training windows, choosing thresholds (§9.3), and **measuring false activations per hour** on held-out audio.

### 6.6 On-disk format
```
data/participants.json        # pseudonymous IDs, handedness, owner flag
data/sessions/<date-time>_<participant>_<room>_<kind>_<condition>/
  mic.flac          # continuous recording incl. calibration; all input channels, 48 kHz, 24-bit, high-passed at 15 kHz
  tx.json           # tones, speaker channel, phases, amplitudes, probe level, devices
  events.jsonl      # {type, sample, ...}: calibration segments, trial_start/cue/trial_end, redo, key/click, xrun
  meta.json         # participant, room, condition, distance band, placement, lid angle, handedness, status
  qc.json           # per-trial motion-event counts and the block summary
data/visits/<visit_id>.json   # session-kit progress: steps done, block order, answers, machine
data/hwcheck/<ts>/            # raw.wav (unfiltered, stays local) + report.json
data/outbox/*.zip             # session exports (manifest with sha256 per file)
data/index.csv      # one row per trial (from `index`), incl. visit_id and mac_model
derived/            # fully regenerable: segments.parquet, features/*.npy
```
Size: about 350 MB per hour as raw 16-bit mono, less as FLAC. The whole dataset is a few GB.

---

## 7. Segmentation: detect first, then classify

**Runtime pipeline = SoundWave-style motion detector + learned classifier.** We don't run a sliding-window classifier over everything.

**Detector (rules, relative thresholds):**
- An event **starts** when motion energy exceeds `T_on` (dB above the room noise floor) for ≥ 80 ms.
- It **ends** when energy stays below `T_off < T_on` for 150 ms (hysteresis).
- Events < 200 ms apart are merged (so a double tap stays one event). Events are capped at 2 s.
- Output: the event's [start, end] and its energy centre of mass.

**Classifier input:** a 1.5 s window centred on the event's energy centre of mass.

Why two stages:
1. **Training and runtime see the same distribution.** Training segments are produced by *running the same detector* on the recordings, so the classifier never sees an input type it won't see live.
2. **Labels sort themselves out.** A detected event overlapping a gesture trial's cue window gets that gesture's label. Events in idle/hover/random-motion trials and in everyday-activity recordings get **none**. If a gesture trial has 0 or 2+ events, it gets flagged for review and excluded from training.
3. **Reaction-time jitter disappears.** Windows are centred on the actual motion, not on the cue.
4. **The detector's recall can be measured separately** and tuned to be ≥ 98% on gesture trials. The classifier does the rejecting.
5. It's cheap. The classifier only runs a few times a minute.

---

## 8. Runtime

### 8.1 Pipeline
```
[CoreAudio full-duplex callback] → ring buffer (stereo-split TX loop + RX capture)
   ↓ DSP thread, 10 ms hop
 demod (sinc³) → static removal (with freeze) → phase/displacement → velocity spectrogram,
 aux streams, motion energy
   ↓
 motion detector → [typing gate] → classifier (ensemble) → confidence threshold → cooldown
   ↓                                                           ↓
 dial controller (rules, phase displacement) ← push/pull   mode state machine → actions
   ↓
 HUD (sonar ring, waterfall, distance bar, toasts, dial)
```

### 8.2 False-trigger defences (layered)
1. The detector's minimum duration and hysteresis (SoundWave's N-consecutive-frames rule).
2. The **typing gate:** ignore events that start within 300 ms after any key press or trackpad click.
3. The classifier's **none** class, trained on random motion and everyday activity.
4. A **confidence threshold** chosen on held-out everyday-activity audio to meet ≤ 1 false activation per hour (§9.3).
5. A **1 s cooldown** per action.

### 8.3 Dials (rule-based, no ML)
- Entered by a recognised **push** (volume) or **pull** (brightness).
- While the dial is open:
  - the classifier is paused;
  - the **fused phase displacement** maps to value changes (default 1 cm = 10%, Kalman-smoothed);
  - the static-update freeze keeps the reference steady.
- Closes after 1 s of stillness, or when the hand leaves (relative amplitude drops by more than 10 dB).
- **Fallback:** if the push/pull classifier underperforms, entering a dial can be done with a rule instead (sustained one-way displacement > 6 cm in under 0.6 s).

### 8.4 Startup (~12 s)
A chirp on each speaker, then 10 s idle. This sets the noise floor and static levels (§5.4) and the detector thresholds. The HUD shows a "calibrating" ring.

### 8.5 Actions
Reuse HoloTouch's `brightness_control.py` and `timer.py`. Media keys and app volume go through AppleScript or `osascript`. Desktop actions (Mission Control etc.) go through simulated key shortcuts with `pynput`.

---

## 9. Models

### 9.1 Data regime and what it implies
About 1,500 labelled segments plus thousands of negatives, from **5 people**. Generalisation to a 6th person is the goal. Under these conditions, **built-in structural assumptions and augmentation matter far more than model capacity.** The model should:
- not care exactly *when* in the window the gesture occurs (time-shift invariance), but still preserve **order** (tap = toward then away; swipe direction = the left/right groups' order);
- preserve **absolute velocity sign** (push vs. pull);
- tolerate people moving faster or slower;
- be small (~100k parameters).

### 9.2 Candidates (all trained on the full label set; selection by leave-one-person-out, §10)

| # | Model | Role | Why |
|---|---|---|---|
| M0 | **Rules** (direction + duration) | Fallback for Tier 1 | No data needed; SoundWave shows this transfers across devices |
| M1 | **LightGBM** on hand-designed summary features (per group: peak ± velocity, signed displacement, duration, bandwidth, L-vs-R lag from cross-correlation, energy envelope stats) | Strong baseline, sanity check | Robust with small data, fast, interpretable feature importances |
| M2 | **2D CNN front end + dilated TCN** (default) | Main model | Matches the requirements in §9.1; details below |
| M3 | 2D CNN front end + **2-layer Transformer** in place of the TCN | Ablation | Transformers have weaker built-in assumptions and need more data. Worth testing because it's a one-block swap, but not expected to win at this data size |
| M4 | CNN-GRU | Optional ablation | The middle ground between M2 and M3 |

**M2 architecture:**
```
Input: velocity spectrogram [2 groups (+1 velocity-coordinate channel), 41 vel bins, 150 frames]
2D front end:  [Conv3×3 → BN → GELU] ×2 @16ch → MaxPool(2,2)
               [Conv3×3 → BN → GELU] ×2 @32ch → MaxPool(2,2)      → [32, 10, 37]
Flatten velocity × channels per time step → Linear → 64-d sequence (37 steps ≈ 40 ms each)
Concat aux streams (downsampled to 37 steps) → 64+k → Linear → 64
Temporal:      4 × residual dilated Conv1d (k=3, dilation 1,2,4,8), dropout 0.2   (receptive field ≈ 1.25 s)
Pool:          attention pooling over time
Head:          Linear → 12 logits (11 gestures + none)
≈ 100k params
```
Design reasons:
- **Pool over time but never over velocity.** Flattening the velocity axis per time step keeps the absolute velocity sign. A velocity-coordinate channel (CoordConv) adds explicit position information to the convolutions.
- **The temporal stack covers the full gesture**, so the order of events (circle direction, toward-then-away) is learnable. The 2D front end learns the local time-velocity shapes.
- **Attention pooling** provides time-shift invariance without losing what happened in which order.

### 9.3 Training
- **Loss:** cross-entropy with label smoothing 0.05; class-balanced sampling (the none class is sampled to ~30% of each batch, with a third of that from everyday-activity audio).
- **Optimiser:** AdamW, lr 1e-3 with cosine decay, weight decay 1e-2, batch 64, ~60 epochs. The epoch count is chosen inside the leave-one-person-out folds.
- **Augmentation**, each mirroring a real source of variation across people and rooms:

| Augmentation | Physical variation it models |
|---|---|
| **Speed perturbation** s ∈ [0.75, 1.33]: stretch time by s **and** compress velocity by 1/s together | Different people gesture at different speeds. This is physically consistent, unlike a plain time stretch |
| Time shift ±150 ms | Jitter in the detector's centring |
| Global gain ±6 dB, per-group gain ±2 dB | Hand size, distance, L/R speaker imbalance |
| **Noise mixing:** add the power spectrogram of a random everyday-activity or noise segment | New rooms and background noise |
| SpecAugment: one time mask ≤ 100 ms, one velocity mask ≤ 3 bins | Robustness to fading and dropouts |
| *(ablation only)* L/R mirror + swapping left/right labels | Assumes the mic is centred, which is false on MacBooks. Test it; don't assume it |

- **Hard-negative mining:** after the first model, run the full pipeline over the training everyday-activity audio, add its false positives as none, and retrain. Two rounds.
- **Calibration:** temperature scaling on validation folds. The final **confidence threshold** is the lowest that gives ≤ 1 false activation per hour on held-out-person everyday-activity audio.
- **Final model:** an **ensemble of the 5 leave-one-person-out fold models** (averaged probabilities). It's cheap at runtime and reliably more robust than any single model.
- **Stack:** PyTorch on MPS; LightGBM; export to ONNX for the runtime.

### 9.4 Optional per-user enrolment (20 s)
The new user does 3 reps of each shipped gesture. Their embeddings form class prototypes, and the final scores blend the model's logits with cosine similarity to those prototypes (with weight λ). **Ship this only if it measurably helps.** To test it, inside each held-out-person fold use the first 3 reps as enrolment and the rest as the test set.

---

## 10. Evaluation and choosing what ships

**Splits:**
- **Leave-one-person-out** (the main protocol, one fold per person).
- **Leave-one-room-out** on your own data (secondary).
- Never split randomly at the trial level.

**Metrics** (all end-to-end through detector → gate → classifier → threshold):
- Detector recall on gesture trials
- Per-class F1, macro-F1 and the confusion matrix
- **False activations per hour** on held-out everyday-activity audio
- Latency (gesture end → action)
- Dial jitter (hand held still for 10 s) and dial linearity (10 cm ruler moves)

**Choosing the shipped set (decided by the data, not in advance):**
1. Train the full 12-class model and evaluate it with leave-one-person-out.
2. **Tier 1 ships** if macro-F1 over {tap, push, pull, none} is ≥ 95%. If not, fall back to M0 rules for push/pull/tap.
3. Add gestures **one tier at a time, then class by class**. A class ships if its F1 is ≥ 90% *and* adding it keeps Tier 1 ≥ 95% and false activations ≤ 1 per hour.
4. **Classes that don't ship are not thrown away.** They are relabelled as **none** and the model is retrained, so they become hard negatives. (Compare "merge at inference" vs. "retrain merged" under leave-one-person-out and keep the better one.)
5. If two classes confuse each other mainly with each other (e.g. swipe up ↔ push), consider **merging** them instead of dropping both.

**Ablations** (run as time allows, in this order):

| Ablation | Question it answers |
|---|---|
| M2 vs. M1 vs. M3 | Does the CNN beat trees? Does a Transformer help at this data size? |
| Speed perturbation on/off | Is it the main source of cross-person generalisation? |
| Detector + classifier vs. sliding window | Do the false-activation and latency arguments hold? |
| Typing gate on/off | False activations per hour during typing |
| Groups (2 channels) vs. per-tone (8 channels) | Is averaging tones too lossy? |
| Left group only vs. both groups | How much does the stereo split buy for swipes and circles? |
| Enrolment on/off | Gain on held-out people |

---

## 11. Phases and go/no-go gates

| Phase | Work | Gate (must pass to continue) |
|---|---|---|
| **0. Feasibility** (1–1.5 h) | List devices and channels; chirp on each speaker; mic spectrogram; per-tone SNR; check for buzz (listen, and measure < 16 kHz products); direct-path phase stability over 60 s; verify no AGC (static level stays steady while you talk) | ≥ 4 tones per speaker > 30 dB SNR; no audible buzz at the working level; direct-path phase drift < 0.1 rad/min. **This fixes the tone grid for the rest of the project.** |
| **1. DSP + scope** (2–3 h) | §5 pipeline and a pyqtgraph scope (per-group velocity waterfall, displacement traces, motion energy, detector events) | A 1 cm ruler move reads 1 ± 0.15 cm; jitter < 1 mm while still; a swipe left vs. right **looks different by eye** in the L/R waterfalls |
| **2. Detector + rule demo** (1 h) | §7 detector, typing gate, M0 rules, dials | Push/pull/tap drive play/pause and the dials live; < 1 false trigger in 10 min of typing |
| **3. Collection** (tool 1 h; your blocks 1 h; others ~30 min each) | §6 | ≥ 90% of trials have exactly one detected event; ≥ 5 people, ≥ 3 rooms; ≥ 2 h of everyday-activity audio |
| **4. Models + evaluation** (3–4 h) | §9–10 | Tier 1 meets the targets under leave-one-person-out; the shipped set is decided |
| **5. Product runtime** (2–3 h) | §8 with the ensemble, HUD, menu-bar app, startup calibration | The §1 demo script runs end to end; latency < 250 ms; ≤ 1 false activation per hour on held-out everyday activity |

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Mic rolls off above ~20 kHz (SoundWave found 18–19 kHz best) | Phase 0 picks the band; drop tones rather than narrow the spacing; minimum 2 per speaker |
| 18 kHz is audible to young participants (and pets) | Start the grid as high as the response allows; fade in/out; moderate level; tell participants |
| Intermodulation buzz | The stereo split reduces it; measure it in Phase 0; lower the probe level |
| Built-in mic is beamformed or processed | Phase 0 AGC/processing check; record all exposed channels |
| Left vs. right not separable even with the stereo split | Gate check in Phase 1 by eye; if it fails, swipes don't ship and get relabelled as none (§10) |
| Gestures confused across people | Clear demonstrations, speed augmentation, enrolment, merging classes |
| Too few participants | Leave-one-person-out with 4 people still works; add the room and distance variation from your extra blocks |
| Typing near the mic | Typing gate + typing as a hard negative |
| Volume actions change the probe level | Control the app's volume rather than the system volume; relative normalisation |
| Music clipping with the probe | −12 dBFS probe level + limiter |

---

## 13. One-day minimum path

If only one day is available: Phases 0–2 (the rule-based Tier 1 demo with dials), then a short collection of **you only, 6 blocks across 2 rooms**, then M1 + M2 evaluated with **leave-one-room-out**. Ship Tier 1 (+ swipes if they pass). Multi-person collection becomes day 2.

---

## 14. Out of scope (future work)
- Non-Mac laptops, and per-device tone grids. The session kit fixes one grid across MacBooks, logs the model and per-tone SNR, and excludes laptops that fail the SNR gate.
- Camera-teacher continuous tracking (x/y), contrastive pretraining, continual harvesting.
- Formal (conformal) false-activation guarantees.
- Self-tuning probe, music as the probe, micro-gestures, silent speech, 2D cursor via ellipse intersection.

---

## 15. Repo layout
The current layout is in [README.md](../README.md#layout). In short:
- `echotouch/collect` is recording and data management.
- `echotouch/dataset` turns recordings into aligned Doppler images.
- `echotouch/model` holds the features, the CNN+TCN and the evaluation (`run.py`).
- Results live in `notebooks/` and `runs/`.

The runtime app (`echotouch/runtime`) is not built yet.

**Stack:** Python 3.12, numpy/scipy, sounddevice, PyTorch (MPS), scikit-learn (HistGradientBoosting in place of LightGBM: no libomp dependency), onnxruntime, pyqtgraph/PyQt6 (HUD + menu bar), pynput, osascript.

---

## References
- Gupta, Morris, Patel, Tan. *SoundWave: Using the Doppler Effect to Sense Gestures.* CHI 2012. [PDF](https://modernmobile.cs.washington.edu/docs/soundwave.pdf)
- Wang et al. *LLAP: Device-Free Gesture Tracking Using Acoustic Signals.* MobiCom 2016 (multi-tone CW phase tracking).
