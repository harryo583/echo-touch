# EchoTouch: touchless gestures using only a laptop's speakers and microphone

> A MacBook plays tones too high for most adults to hear. Your hand reflects them, and its motion shifts their pitch slightly: the **Doppler effect**. The microphone hears those echoes, a small neural network recognises **six hand gestures** from them, and a full-screen app lets you browse photos, control music and switch desktops by waving above the keyboard. No camera, no extra hardware.

All figures are in [`figures/`](figures/). Each one is regenerated from the real data by [`make_figures.py`](make_figures.py) (`uv run python presentation/make_figures.py`).

---

## At a glance

| | |
|---|---|
| **Gestures** | tap, double tap, push, pull, swipe left, swipe right (+ "none") |
| **Sensing** | 8 continuous tones at 18–21.5 kHz: 4 on the left speaker, 4 on the right |
| **Data** | 4 people, 7 self-guided sessions, 29 recordings, **≈2.8 hours of audio**, **2,309 labelled windows** |
| **Model** | ensemble of a 94k-parameter CNN + temporal convolution net and boosted trees on 64 hand-made features |
| **Accuracy, people the model has seen** | **≈95–97 %** (macro-F1 0.955–0.968) |
| **Accuracy, a person it has never seen** | **≈80 %** (macro-F1 0.805, accuracy 0.795; was 0.65 with 3 people) |
| **Learning curve** | +8 points per extra training person (0.61 → 0.70 → 0.77), not yet levelling off |
| **Live latency** | gesture recognised **≈0.95 s** after the hand starts moving; visual feedback within ~0.1 s |
| **Code** | ≈7,700 lines of Python (recording app, friends' kit, data pipeline, models, live app) + 35 tests |

---

## 1. A 20-minute talk plan

Twenty slides at about a minute each. Each slide names its figure and the one point to make.

| # | Time | Slide | Figure | The point |
|---|---|---|---|---|
| 1 | 0:00 | **Title + demo video/GIF** | `gui_02_deck_live_gesture.png` | "I'm going to swipe in the air, and my laptop will see it, using sound." |
| 2 | 0:45 | The idea | `01_system_overview.png` | Speakers + mic = sonar. No camera, no new hardware, works in the dark. |
| 3 | 1:45 | Physics: Doppler | `03_doppler_physics.png` | A hand at 1 m/s shifts a 20 kHz tone by ≈117 Hz, which is easy to measure. |
| 4 | 2:45 | What the mic hears | `02_probe_spectrum.png` | 8 tones, left/right split; everything below 15 kHz is thrown away (privacy). |
| 5 | 3:30 | Seeing motion | `04_detection_timeline.png` | Real recording: beeps, the detector, and the Doppler "picture" of each gesture. |
| 6 | 4:30 | The gestures | `08_class_mean_images.png` | Each gesture has a signature: toward/away, once/twice, left speaker first or right. |
| 7 | 5:30 | Collecting data at scale | `05_session_flow.png` + `rec_*.png` | A self-contained kit friends run once (~25 min); paced sets of one gesture per beep. |
| 8 | 6:45 | Design choices for label quality | `rec_07_beep_cue.png` | Exact beep timestamps, jittered timing, alternating pairs, beeps in "still" sets. |
| 9 | 7:45 | The dataset | `06_dataset_composition.png`, `09_single_trial_examples.png` | 4 people, balanced classes; same gesture looks different per person. |
| 10 | 8:30 | Trust but verify | `10_quality_mute_incident.png` | Automatic checks caught a muted laptop; 5 trials excluded. |
| 11 | 9:15 | From audio to images | `12_preprocessing_steps.png` | Demodulate → remove static echo → short-time spectrum → velocity axis. |
| 12 | 10:15 | Models | `13_architecture.png` | Small CNN for shapes + temporal net for order; boosted trees as a strong baseline. |
| 13 | 11:15 | Augmentation | `14_augmentations.png` | Speed change, masks and a left/right mirror (which also relabels swipes). |
| 14 | 12:00 | How to test honestly | `15_results_by_protocol.png` | Random split 0.97, new person 0.80. Only the last one is the real use case. |
| 15 | 13:15 | People, not sessions | `16_progress_over_runs.png` | More sessions from the same people didn't help; adding one new person did (+0.15 F1). |
| 16 | 14:15 | Learning curve | `17_learning_curve.png` | +8 points per person, still climbing: recruiting more people is the plan. |
| 17 | 15:15 | What goes wrong | `18_confusion_new_person.png`, `21_false_alarms.png` | Mostly "gesture → none"; everyday movements cause false alarms. |
| 18 | 16:15 | Going live | `25_live_vs_offline.png`, `26_runtime_timeline.png` | Causal 1.2 s window: twice as fast, same accuracy; ≈0.95 s to an action. |
| 19 | 17:15 | The app | `gui_03…08` | Card deck, photos, music, desktop control; confidence threshold, return-stroke filter. |
| 20 | 18:30 | Lessons + next steps | (text) | Biggest lessons, limitations, and what more people will unlock. Questions. |

**Live demo tip.** Run `./app/EchoTouch.command --windowed` beside the slides, swipe to the Sonar card, and push to open it. Watching your own hand's echoes appear in real time is the most convincing thing in the talk. Have the keyboard fallback (arrow keys) ready in case the room is noisy.

---

## 2. Motivation and background

### Why sound?

- **Every laptop already has it.** Speakers and a microphone are standard, so nothing extra is needed.
- **Privacy:** no camera. Only sound above 15 kHz is kept, which makes speech unintelligible.
- **Works in the dark**, and works when the camera is covered or in use.
- **Low power and low compute:** a 1 kHz signal per tone and a 94k-parameter model.

### Prior work: Microsoft SoundWave (Gupta et al., CHI 2012)

SoundWave played **one** inaudible tone (18–22 kHz) through a laptop speaker. It measured the **bandwidth of the reflected peak** in a 2048-point FFT, and recognised a handful of gestures with hand-written rules. Lessons we kept:
- **Thresholds relative to the room**, not absolute. Our detector works in dB above each room's own noise floor.
- **Require persistence** before declaring motion. Our detector needs 80 ms above threshold.
- **Typing causes false events**, so everyday motion has to be modelled. We collect "everyday movement" and normal-use recordings as negatives.
- **Evaluate across people and locations**, not just repetitions.

### What EchoTouch adds

1. **Eight tones split across the stereo speakers.** The left/right difference reveals swipe direction.
2. **A full velocity-time picture per speaker** rather than one bandwidth number, classified by learned models.
3. **A data collection system** that strangers can run alone, with automatic quality checks.
4. **Honest evaluation** on people the model has never seen, with a learning curve.
5. **A live, polished app.**

---

## 3. The physics

**Doppler effect for a reflection.** A tone of frequency *f* reflected off a hand moving at radial velocity *v* comes back shifted by

  **Δf = 2 · v · f / c**  (c ≈ 343 m/s; the factor 2 is because the path shortens on the way out *and* back)

- A hand at 1 m/s gives Δf ≈ 105 Hz at 18 kHz and ≈125 Hz at 21.5 kHz.
- Higher tones shift more. Dividing the shift by the tone's frequency gives **velocity**, so all tones can be put on one common axis (figure `03_doppler_physics.png`).
- **Sign:** toward the laptop (path shortening) means a higher frequency, which is a positive velocity in every image.

**Why 18–21.5 kHz?**
- **Above speech and music:** almost all room noise is below ~15 kHz.
- **Above most adults' hearing,** though younger people can hear 18 kHz faintly. All four participants reported hearing the tone during the sound check, so it is "quiet", not truly inaudible.
- **Still within what MacBook speakers and microphones reproduce well.** The sound check measured 40–80 dB SNR on every tone, on four different MacBooks (`11_tone_snr_by_laptop.png`).

**Why two speakers?** A swipe moves *along* the keyboard. It approaches one speaker while leaving the other, so the left and right Doppler pictures are mirror images in time. That's the key cue for swipe left vs right.

---

## 4. Sensing design (the probe)

| Parameter | Value | Why |
|---|---|---|
| Sample rate | 48 kHz, full duplex (play + record on one audio stream) | Speaker and mic share one sample clock, so there's no synchronisation problem |
| Tones | left 18.0 / 19.0 / 20.0 / 21.0 kHz; right 18.5 / 19.5 / 20.5 / 21.5 kHz | Interleaved, so each speaker covers the whole band |
| Tone spacing | all multiples of **500 Hz** | The demodulator's 2 ms averaging window has nulls exactly at multiples of 500 Hz, so each tone's demodulator rejects the other seven |
| Waveform | sum of tones with **Schroeder phases**, a seamless 96-sample loop | Low peak-to-average ratio, so it's loud enough without clipping; the loop repeats exactly (gcd of all tones = 500 Hz → 96 samples) |
| Level | −12 dBFS peak per speaker, system volume fixed at 60 % | Strong echo, no distortion; the volume is restored afterwards |
| Fade | 0.5 s fade in and out | No clicks |
| Audio block | 480 samples (10 ms) | Low latency |
| Saved audio | high-pass at 15 kHz (8th-order Butterworth), 24-bit FLAC | Removes intelligible speech before anything is written to disk |

**One sample clock.** Every event (cue, key press, beep) is stored as a sample index into the recording, so labels and audio can never drift apart. Beep cues are even stamped with the **exact output sample** where the beep started playing: the audio renderer records it.

---

## 5. Signal processing

### 5.1 Demodulation (per tone, every 10 ms)

1. Multiply the mic signal by e^(−j2πft): this shifts that tone to 0 Hz.
2. Average over 2 ms (96 samples, evaluated every 1 ms). This is a low-pass filter whose nulls at every multiple of 500 Hz remove the other tones.
3. The result is a **complex baseband at 1 kHz** per tone, z(t). Its magnitude is the echo strength, and its phase tracks the path length: one full rotation is about 9 mm of hand movement at 19 kHz.

### 5.2 Motion energy and the detector (live and offline, identical code)

- **Motion energy:** the sample-to-sample change |z(t) − z(t−1)|², divided by a slow average of |z|² (1 s), averaged over tones and 10 ms frames, in dB. Anything that isn't moving (furniture, a hand held still) contributes nothing, so a push-and-hold doesn't leave a lingering event.
- **Calibration:** for 10 s at the start of every recording, hands still, the **median** of this energy becomes the room's **noise floor**.
- **Hysteresis detector** (SoundWave-style relative thresholds):
  - **Start:** floor + 10 dB for 80 ms.
  - **End:** below floor + 6 dB for 150 ms.
  - **Merge:** events closer than 200 ms are joined.
  - **Cap:** at most 2 s per event.
- Figure `04_detection_timeline.png` shows 16 s of a real recording: the energy trace, the thresholds, the beeps and the detected motions, above the Doppler picture of the same seconds.

### 5.3 Quality control during recording

After every set, the live detector checks the set:
- **Gesture sets:** did most beeps produce motion?
- **"Stay still" sets:** was the person actually still?

If not, the screen says what to change and offers **R** to redo the set. The earlier attempt is marked invalid in the log rather than deleted.

---

## 6. Data collection: three iterations

### Version 1: supervised blocks (the original plan)

- **Trials:** 11 gestures × 6 reps plus "none" trials, randomly interleaved: **78 trials per ~7-minute block**.
- **Cue:** a visual "GO".
- **Operator:** an experimenter running the commands.
- **Verdict:** good for the owner, too complex to send to friends.

### Version 2: self-guided session (the friends' kit, interleaved)

- **Delivery:** a full-screen wizard anyone can run alone.
- **Content:** 6 gestures, 3 blocks of 58 interleaved trials, about 20 minutes.
- **Who used it:** one participant (**F-5XBF**) recorded two sessions with it.
- **Feedback:** too many instructions, and too much detail, for participants.

### Version 3: paced sets, the current design (`05_session_flow.png`, `rec_*.png`)

- **One run per person, about 25 minutes:**
  - **Welcome and session name** (e.g. `harry-1`).
  - **3 questions:** hand, room type, desk or lap.
  - **Quick checklist.**
  - **Sound check** (about 45 s).
  - **One "how it works" screen.**
  - **3 parts: close (5–15 cm, quiet), mid (15–30 cm, music on the phone), far (25–40 cm, room as is).**
  - **2 minutes of normal laptop use.**
  - **A zip to send back.**
- **Each part = 9 short sets**, shuffled per person and part:

  | Set | Beeps | On each beep |
  |---|---|---|
  | Tap | 16 | one tap |
  | Double tap | 16 | two quick taps |
  | Push ↔ pull (both orders) | 16 + 16 | alternate push-and-hold / pull-and-hold |
  | Swipe left ↔ right (both orders) | 16 + 16 | alternate sweeps |
  | Stay still | 14 | nothing (hands in lap) |
  | Hold your hand still | 10 | nothing (hand raised) |
  | Everyday movements | 6 | reach for a cup, scratch your face, type a few words, … |

- **Per person: 48 of each gesture**, exactly balanced, plus about 90 prompted "none" trials and 2 minutes of free use.
- **The participant only ever has to do one thing:** "each time you hear a beep, do the gesture once; press SPACE between sets."

**Design choices that keep the labels clean:**

| Choice | Problem it solves |
|---|---|
| **Beep cue stamped at its exact output sample** | The label time is precise to <1 ms (visual cues depend on screen refresh and attention) |
| **Jittered intervals** (2.0–2.8 s) | People react to the beep instead of falling into a rhythm, so onsets stay well defined |
| **Alternating pairs** (push/pull, left/right, in both orders) | The "return" movement is itself a labelled gesture, not an unlabelled motion that looks like the opposite class |
| **Beeps also play in the still/hover sets** | A beep never predicts a gesture, so the model can't cheat by hearing the cue |
| **A 1 kHz, 60 ms beep at −26 dBFS** | Far below the 15 kHz high-pass, so it's absent from the saved audio |
| **Beep-artifact test in the sound check** | If the beep disturbs sensing on a given laptop (speaker distortion), that session switches to on-screen cues automatically |
| **Distance order close → far** | Easiest to follow. This ties distance to time-in-session, an accepted trade-off |
| **Short sets + SPACE + feedback + redo** | Limits fatigue and sloppy repetitions |

**Known costs of a blocked design:** repetitions within a set get more uniform, which is offset by 6 sets per gesture per person across three distances and both orders. The order of sets within a part is shuffled.

### The sound check (hardware gate)

The steps:
1. Silence (3 s).
2. A 16–23 kHz chirp on each speaker.
3. The probe with the person still (8 s).
4. A few beeps.
5. The person talking (6 s).

What it measures:
- **SNR of every tone:** the gate is ≥30 dB on at least 4 tones per speaker.
- **Phase drift**, which would mean speaker/mic clock mismatch.
- **Level change while talking**, which would mean automatic gain control.
- **Audible buzz.**
- **Beep artifacts.**
- **A silent microphone**, which means a missing permission.

On real laptops the drift and gain gates often flag ordinary body movement during the short test, so only **SNR and a silent mic are hard stops**; the others are warnings. The calibration data inside every recording later confirmed the clocks match: the static phase slopes are ≈0.5 ppm, not frequency-proportional drift.

### The friends' kit: self-contained distribution

A single **162 MB zip, AirDropped to a friend.**

- **Bundled Python:** a standalone Python 3.12 and every library, built for **both Apple Silicon and Intel** Macs.
- **Needs nothing installed:** no internet and no admin rights.
- **Size:** about 185 MB of unused Python and Qt parts pruned per CPU type (Qt frameworks kept only where `otool -L` shows a dependency).
- **macOS 12 or newer:** that's why the project pins **PyQt6 6.8**, since Qt 6.12 needs macOS 14.
- **Launcher** (`Start EchoTouch.command`):
  - removes the macOS "quarantine" flag on the kit folder, so the bundled binaries aren't blocked one by one
  - picks the right CPU build
  - keeps all data inside the kit folder
- **macOS blocks unsigned scripts the first time.** The one-page guide (`READ ME FIRST.html`) shows how to allow it on each macOS version, with a Terminal fallback.
- **The export zip:**
  - has a manifest with a **SHA-256 checksum for every file**
  - is **scrubbed of local paths** (no usernames) and of personal device names ("Alex's AirPods" → "<name>'s AirPods")
  - never includes the unfiltered sound-check audio
- **`import`:** verifies every checksum, rejects unexpected paths, is safe to repeat, and refuses participant-ID collisions.
- **Session tags** (`harry-1`, `harry-2`) name the files. On the same laptop, the same name keeps the same random anonymous ID (`F-K7Q3`), so repeat sessions stay grouped by person.

### Privacy summary

- **Nothing intelligible is saved:** only sound above 15 kHz, and saved speech is not intelligible.
- **No camera and no keystroke content.**
- **IDs are random;** the only personal detail is the session tag the participant types.
- **Nothing leaves the laptop** except the zip the participant chooses to send.

---

## 7. The dataset

| Person | ID | Hand | Sessions | Setting | Laptop | Kit version |
|---|---|---|---|---|---|---|
| harry | P01 | right | 1 | lap, café/library | Mac16,1 | paced (v3) |
| chris | F-CVQZ | right | 2 | desk, bedroom | MacBookPro17,1 | paced (v3) |
| jacob | F-8P97 | right | 2 | desk, then lap; bedroom | Mac15,12 (MacBook Air) | paced (v3) |
| F-5XBF | F-5XBF | **left** | 2 | **lap**, bedroom | Mac17,6 | **interleaved (v2)** |

- **2,309 windows:** 2,233 prompted trials plus 76 windows cut from normal-use recordings.
  - **Gestures:** 288 per class (285 double taps after exclusions).
  - **"None":** 584 (idle, hover, everyday movements, normal use).
- **≈2.8 hours of audio:** 29 recordings (22 gesture blocks, 7 normal-use).
- **Reaction time** (`07_reaction_times.png`): motion starts a median of **0.43–0.59 s** after the cue.
- **Variation between people** (`09_single_trial_examples.png`): the same gesture looks clearly different across people, which is the whole challenge.

### Verification (`python -m echotouch.collect verify`)

Every recording is checked automatically. The checks are cached, so only new recordings are processed.

| Check | How |
|---|---|
| Audio complete | full FLAC decode; length matches the metadata |
| No stalls or dropped audio | wall clock vs audio clock between consecutive events (all < 0.3 s) |
| Probe present all the time | per-second level of each tone from exact 1 Hz FFT bins; seconds where most tones drop below 15 dB SNR are flagged |
| Clock stable | in the still calibration, the static phase slope across tones: a clock mismatch would be proportional to frequency |
| Labels sane | QC re-run from the saved audio; trials per label; still trials with motion; reaction times |

**A real catch** (`10_quality_mute_incident.png`): partway through jacob's first session the probe vanished for 19 s, because the laptop was **muted** mid-set. `verify` found it and marked the 5 affected trials unusable. The raw data is never modified; flags live next to the imported copy, and `index.csv` gets a `usable` column.

---

## 8. From recordings to model input

For each trial (figure `12_preprocessing_steps.png`):

1. **Find the motion onset** with the same detector (first event within the trial's window). If nothing was detected, use cue + 0.45 s (the typical reaction time).
2. **Cut a window:** 1.6 s for evaluation (1.2 s live), starting 0.3 s before the onset.
3. **Remove the static echo:**
   - **Evaluation version:** a 1 s moving average centred on each sample.
   - **Live version:** the average of the 1 s *before* the window, so no future audio is needed.
4. **Short-time spectrum** of each tone's baseband: 128 ms Hann window, 10 ms hop, 256-point FFT.
5. **Map each tone's frequency axis to hand velocity** (Δf · c / 2f): **64 bins from −2 to +2 m/s**.
6. **Average the 4 tones of each speaker:** two channels, left and right.
7. **Convert to dB relative to that tone group's static echo power,** so volume and microphone sensitivity largely cancel.

The result is a **[2 × 64 × 160]** image (or [2 × 64 × 120] live), stored as float16. The cache is **incremental**: each session's windows are stored under a key of its files, its trial list and all settings, so adding a person only processes their recordings.

**Negatives from normal use:** 6 windows per minute, half cut at detected motion events (hard negatives) and half at random.

**The average image per class** (`08_class_mean_images.png`) shows the physics directly:

| Gesture | Doppler picture |
|---|---|
| Tap | toward then away within ~0.4 s |
| Double tap | that pattern twice |
| Push | a toward-burst, then flat (holding) |
| Pull | an away-burst, then flat |
| Swipe left / right | the two speakers see the hand's approach and departure differently |
| None | flat, or diffuse random motion |

---

## 9. Models

### 9.1 Baseline: boosted trees on 64 hand-made features

**Features per speaker:**
- total and peak motion energy
- time of the peak
- active duration
- number of bursts
- toward/away energy ratio
- mean, min and max velocity centroid
- spread
- net displacement
- velocity extent at the peak
- toward and away energy in **8 time bins**

**Cross-speaker features:** left/right energy ratio, lag of their energy envelopes, correlation, peak-time difference, centroid difference and correlation.

**The classifier:** scikit-learn `HistGradientBoostingClassifier` (300 iterations, learning rate 0.06, 15 leaves, L2 1.0, balanced class weights). It's the same family as LightGBM, without LightGBM's extra system dependency on macOS.

**Most useful features for new people** (`24_feature_importance.png`): **left/right velocity-centroid difference and correlation**, velocity extremes and displacement. That's direction plus left/right geometry, exactly what the physics predicts.

### 9.2 Main model: CNN + TCN (`13_architecture.png`)

```
input 2 × 64 × T  (speaker × velocity × time), normalised per window & speaker (median subtracted, ÷10)
→ 3 conv blocks: 3×3 conv → BatchNorm → GELU → max-pool  (16, 32, 48 channels; pool mostly along velocity)
→ fold velocity into channels (48 × 8 = 384) → 1×1 conv → 64
→ temporal convolution network: 4 residual layers, kernel 3, dilation 1/2/4/8 (receptive field ≈ 0.6 s)
→ attention pooling over time → dropout 0.3 → linear → 7 classes
93,736 parameters
```

- **Why this shape:** the convolutions learn local *shapes* (a toward-burst, an away-burst, a hold); the TCN learns *order and rhythm* (tap vs double tap, push vs tap, which speaker first). Attention pooling lets the model focus on the moments that matter.
- **Why small:** with a few thousand windows, a bigger model memorises people. The training curves (`23_training_curves.png`) show it already fits the training data almost perfectly within about 10 epochs.
- **Why no transformer (yet):** the plan's CNN-transformer variant needs more data than 4 people provide.

### 9.3 Augmentation (`14_augmentations.png`)

Applied on the GPU, with new variants every batch:

| Augmentation | Detail | Simulates |
|---|---|---|
| **Speed change** | time and velocity scaled together by 0.8–1.25×, anchored at the onset | faster or slower gestures |
| **Time shift** | ±150 ms | onset jitter |
| **Masks** | one time strip (≤120 ms) and one velocity strip (≤6 bins) | occlusion and noise |
| **Left/right mirror** | swap speakers **and relabel swipe left ↔ swipe right** (p = 0.5) | the other direction, and left-handers. Physically valid because the speakers are symmetric |

### 9.4 Training

- **Loss:** cross-entropy with balanced class weights and label smoothing 0.05.
- **Optimiser:** AdamW (learning rate 2e-3, weight decay 1e-2) with a one-cycle schedule.
- **Schedule:** 40 epochs, batch 64.
- **Hardware:** Apple GPU (MPS), about 0.05 s per step, about 80–100 s per training run.
- **Fixed settings:** no early stopping or tuning on test data. Test accuracy is logged per epoch only for the curves.
- **Ensemble:** the average of the CNN's and the trees' probabilities.

---

## 10. Evaluation: how to test honestly

All three protocols retrain from scratch for every split. They differ in how *similar* the test data is to the training data:

| Protocol | Split | Splits | Answers |
|---|---|---|---|
| **Random split** | individual windows shuffled, 5 folds | 5 | Is gesture information in the signal at all? (upper bound) |
| **New block, seen people** | hold out one recorded block | 21 | Does it hold up for a known person in a new session or distance? |
| **New person** (leave-one-person-out) | hold out *everyone's data from one person* | 4 | **Does it work for someone it has never seen?** (the real use case) |

**Why the random split misleads:** within a paced set, rep 5 and rep 6 of the same gesture come seconds apart, from the same hand, position and room. A random split puts them on both sides, so the model can recognise "that set" instead of the gesture. The random split is a sanity check, not a result.

**Metrics:**
- **Accuracy.**
- **Macro-F1:** the average of per-class F1, so every gesture counts equally.
- **Per-class F1, confusion matrices, false-alarm and miss rates.**
- **Accuracy vs coverage:** what happens when the app only acts on confident predictions.

**Learning curve:** for each person, train on every combination of 1, 2 and 3 of the *other* people, then test on the held-out person. That's 28 trainings in total.

---

## 11. Results

### 11.1 Headline (`15_results_by_protocol.png`)

| Protocol | Boosted trees | CNN + TCN | **Ensemble** |
|---|---|---|---|
| Random split | 0.937 | **0.975** | 0.968 |
| New block, seen people | 0.920 | **0.960** | 0.955 |
| **New person** | 0.757 | 0.781 | **0.805** |

*(macro-F1; accuracy is within 0.01)*

- The CNN is best on people it has seen; the **ensemble is best for new people**.
- Choosing only among the 6 gestures (given a gesture happened), a new person gets **86 %** right.

### 11.2 People, not sessions (`16_progress_over_runs.png`, `20_per_person_new_person.png`)

| Dataset version | Windows | New person (macro-F1) | New block, seen people |
|---|---|---|---|
| 3 people | 1,528 | 0.65 | 0.94 |
| + jacob's 2nd session | 1,919 | **0.65** (no change) | 0.95 |
| + harry (4th person) | 2,309 | **0.81** (+0.16) | 0.96 |

- **More data from someone already in the dataset** helped that person (jacob's blocks improved) but **not strangers**.
- **One new person** lifted every held-out person: F-5XBF 0.33 → 0.49, jacob 0.71 → 0.79, chris 0.76 → 0.89.

### 11.3 Learning curve (`17_learning_curve.png`)

| Training people | 1 | 2 | 3 |
|---|---|---|---|
| New-person accuracy (mean) | 0.61 | 0.70 | **0.77** |
| New-person macro-F1 (mean) | 0.57 | 0.68 | **0.77** |

**About +8 points per added person, with no plateau yet.** At this size, *who* is in training also matters: jacob alone predicts harry at 0.93, while F-5XBF alone gets 0.46.

### 11.4 Errors (`18_confusion_new_person.png`, `19_per_class_f1.png`, `21_false_alarms.png`)

- **Per-gesture F1 (new person, ensemble):**

  | Tap | Double tap | Push | Pull | Swipe L | Swipe R | None |
  |---|---|---|---|---|---|---|
  | 0.79 | 0.90 | 0.89 | 0.86 | 0.80 | 0.67 | 0.74 |

- **The main error is "gesture → none"** (18 % of a new person's gestures), not confusing gestures with each other. That was 37 % with 3 people.
- **Swipe right** went from F1 0.24 (3 people) to 0.67. Its confusion with pull fell from 37 % to 2 %.
- **False alarms** (a "none" window called a gesture), for a new person:

  | Situation | False-alarm rate |
  |---|---|
  | Stay still | ≈0 % |
  | Hand held still | ≈1 % |
  | Normal laptop use | 8 % |
  | Deliberate everyday movements (reach, scratch, type) | **20 %** |

  The live app's confidence threshold and return-stroke filter address part of this.

- **Distance:** for a new person, accuracy is 0.82 close (5–15 cm), 0.83 mid (15–30 cm, *with music playing*) and **0.74 far** (25–40 cm). A farther hand reflects much less sound.
- **Confidence** (`22_confidence_vs_coverage.png`): at the app's threshold (0.45), the ensemble acts on about 94 % of a new person's windows and is right about 82 % of the time. Raising the threshold trades responsiveness for accuracy.

### 11.5 The hardest person

**F-5XBF** is still at about 0.49. They are the only person who:
- used the **older kit**, with different trial timing and the hand's return left unlabelled
- is **left-handed**
- had only lap sessions

Jacob's lap session scored nearly as well as his desk session (0.69 vs 0.72 as an unseen person, in the 3-person run), so **the lap is not the main cause**. A re-recording with the current kit would separate "old kit" from "left hand".

---

## 12. The live app

### 12.1 From an evaluated model to a live one (`25_live_vs_offline.png`, `26_runtime_timeline.png`)

The evaluated windows can't be used live as they are:
- **The static removal looks 0.5 s into the future** (a centred average).
- **The window is 1.6 s long.**

The result would arrive about 1.9 s after the hand starts moving. The **live model** uses:
- **causal static removal:** the average of the 1 s *before* the window
- **a 1.2 s window:** 0.3 s before the onset + 0.9 s after

It's trained on all the data (`python -m echotouch.model.export --eval`) and saved under its own name in `models/`; old models are kept.

| | Evaluated model | **Live model** |
|---|---|---|
| Result after movement starts | ≈1.9 s | **≈0.95 s** |
| New-person accuracy (4 people, mean) | 0.78 | **0.78** |

### 12.2 Engine (threads)

1. **Audio callback:** renders the probe and queues microphone blocks (10 ms).
2. **Writer thread:** 15 kHz high-pass → demodulate into an **8 s ring buffer** → motion detector → a sonar column every 20 ms for the display.
3. **Detection:** each new motion onset becomes an instant **"onset" event** (the UI shows a ripple) and a pending window. One window per gesture: new onsets inside the window are ignored.
4. **Inference thread:** once a window's audio has arrived, it cuts the image (shared code with training), runs both models on the CPU (about 5 ms), and emits a **"gesture" event** with all 7 probabilities.

### 12.3 Gesture policy (in the UI)

- **Confidence threshold 0.45:** below it the app shows "?" instead of acting.
- **Return-stroke suppression:** for 1.5 s after a swipe or push, the *opposite* gesture is ignored, so moving your hand back doesn't undo what you just did.
- **Volume:** set to 60 % while running and restored at exit. It can never go below 30 %, because the sonar plays through the speakers.
- **Keyboard fallback:** keys 1–6, the arrow keys, Space and Return fire gestures, which is useful for demos.

### 12.4 Interface (`gui_*.png`)

A full-screen, custom-painted (60 fps) card deck: **swipe** to browse, **push** to open, **double tap** to go back.

| Card | Inside the card |
|---|---|
| **Guide** | what each gesture does |
| **Sonar** | your hand's live Doppler echoes, both speakers; tap freezes |
| **Photos** | macOS aerial screensaver pictures (or `--photos DIR`) in a slow-zoom slideshow; swipe flips, tap pauses, push toggles fill/fit |
| **Music** | real media keys: tap play/pause, swipe previous/next track, push/pull volume |
| **Desktop** | hands gestures to macOS. The app shrinks to a floating panel; swipe switches desktops, push/pull volume, tap play/pause; double tap returns |

**Always visible:**
- a ripple the moment motion starts
- "•••" while it classifies
- the recognised gesture with its confidence
- a live sonar strip and the 7 class probabilities

**Exit:** click ✕, right-click anywhere, or press Esc.

**Permissions:** media keys and desktop switching need macOS **Accessibility** permission; volume control doesn't.

---

## 13. Engineering lessons (good stories for the talk)

1. **A layout loop that silenced the microphone.** In testing, a part of the session stalled for 11 minutes. Word-wrapped Qt labels whose text and font changed several times a second made nested layouts recompute endlessly. Each step called back into Python and starved the audio thread of the GIL (Python's global interpreter lock), so audio stopped flowing. **Fix:** fixed-size labels. **Check:** wall-clock vs audio-clock drift is now part of verification.
2. **A muted laptop.** It was caught by per-second probe tracking, and the affected trials were excluded automatically.
3. **Privacy leak in exports.** Absolute file paths revealed the macOS username. Exports are now scrubbed, and a test checks it.
4. **ID collisions.** Two sessions started in the same second shared a visit ID; IDs now include the session tag and are guaranteed unique.
5. **Testing UI code.** A test created a `QApplication` without keeping a reference. Python deleted it and Qt aborted.
6. **Dependencies vs reality.** Qt 6.12 needs macOS 14, so the project pins 6.8 (macOS 12+). LightGBM needs a separate system library on macOS, so it was replaced with scikit-learn's equivalent.
7. **macOS security.** Downloaded files are "quarantined": the launcher clears the flag for its own folder, and the guide explains the one-time "Open Anyway".
8. **The cue itself can leak the label.** Beeps play in the still sets too, and the sound check measures whether beeps cause false motion.
9. **Evaluation discipline.** A random split said 97 %. The honest number is 80 %, and the learning curve says how to raise it.
10. **The participant experience is a data-quality tool.** Fewer, simpler instructions (one gesture per beep, SPACE between sets) produced cleaner data: with the current kit, 84–100 % of gesture trials per part show exactly one movement, against 56–92 % with the older interleaved kit.

---

## 14. Limitations

- **Only 4 people.** Results on a new person vary a lot by who is held out (0.49–0.92), and the learning curve hasn't levelled off.
- **MacBooks only** (macOS 12+), all with one fixed tone grid.
- **Self-recorded labels.** Each trial's label is the prompted gesture. People sometimes do it late, twice, or wrongly; the redo key and QC limit this but can't eliminate it.
- **Distance is tied to time in the session** (always close → far).
- **One older-kit participant** whose data differs in timing.
- **False alarms from deliberate everyday movements** (about 20 %), so "always on" use would need more negatives or a wake gesture.
- **Audibility:** young people can hear the 18 kHz tones.
- **Latency of about 1 s**, fine for discrete commands but not for continuous control.

---

## 15. Future work

1. **More, and more varied, people** (the learning curve's clear instruction): left-handers, other MacBooks, noisy rooms. The target is 10+.
2. **Separate "is it a gesture?" from "which gesture?"** Use a dedicated gesture-vs-none stage, with motion energy relative to each person's own noise floor, to cut misses and false alarms.
3. **Quick per-user calibration:** 3 examples of each gesture to adapt the model.
4. **Continuous control:** use the baseband *phase* (millimetre-level displacement) for "dials", e.g. push and then move to set the volume smoothly.
5. **Shorter windows / early decisions** for lower latency (tap and swipe are over in about 0.5 s).
6. **Re-record F-5XBF with the current kit.**
7. **The other collected gesture types** (swipe up/down, circles, grab), once there's more data.
8. **A wake gesture** or a typing gate (ignore gestures while the keyboard is in use).

---

## 16. Reproducing everything

```bash
uv sync --group dev --group ml                               # environment
uv run python -m echotouch.collect import data_raw/*.zip     # friends' zips → data/
uv run python -m echotouch.collect verify                    # quality checks → reports/verify/
uv run python -m echotouch.collect index                     # data/index.csv (usable flags)
uv run python -c "from echotouch.dataset.windows import build; from echotouch.config import load_collect, data_root; build(data_root(), load_collect())"
caffeinate -i uv run python -m echotouch.model.run           # full evaluation → runs/<time>/ (~45 min)
uv run python -m echotouch.model.learning_curve --max-subsets 3
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/01_preliminary_model.ipynb
uv run python -m echotouch.model.export --eval               # live model → models/<name>/, models/latest
./app/EchoTouch.command                                      # the app
uv run python -m echotouch.collect bundle                    # friends' kit → dist/
uv run python presentation/make_figures.py                   # these figures
```

**Repository map:**

| Path | Contents |
|---|---|
| `echotouch/audio/` | probe synthesis (Schroeder phases, seamless loop), full-duplex recorder, simulator |
| `echotouch/dsp/` | demodulator, motion energy, event detector |
| `echotouch/collect/` | recording app: session wizard, paced sets, sound check, kit export/import/bundle, verification, status, index |
| `echotouch/dataset/` | Doppler images (shared by training and the live app) |
| `echotouch/model/` | features, CNN+TCN, evaluation, learning curve, live-model export, notebook helpers |
| `echotouch/runtime/` | live engine, classifier, full-screen UI, macOS actions |
| `kit/`, `app/` | the friends' launcher and guide; the app launcher |
| `notebooks/01_preliminary_model.ipynb` | all results, interactive |
| `docs/PLAN.md`, `docs/COLLECTION.md` | the design plan and the data-collection manual |

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **Doppler shift** | the change in frequency of a wave reflected from a moving object |
| **Baseband** | a tone's signal shifted to 0 Hz, so slow changes (motion) are easy to analyse |
| **Static echo** | the reflection from things that don't move (screen, desk, body); removed before analysis |
| **STFT / spectrogram** | the spectrum computed over short overlapping windows: frequency vs time |
| **SNR** | signal-to-noise ratio, in dB |
| **dBFS** | decibels relative to the loudest possible digital signal |
| **Hysteresis** | different thresholds for starting and ending an event, to avoid flicker |
| **CNN** | convolutional neural network: learns local patterns in images |
| **TCN** | temporal convolutional network: dilated 1-D convolutions over time |
| **Attention pooling** | a learned weighted average over time |
| **Boosted trees** | many small decision trees, each correcting the previous ones |
| **Ensemble** | averaging the predictions of several models |
| **Macro-F1** | the F1 score (harmonic mean of precision and recall) averaged over classes equally |
| **Leave-one-person-out** | test on one person, train on the rest, repeat for everyone |
| **Learning curve** | performance as a function of the amount (here: number of people) of training data |
| **Augmentation** | randomly altering training examples to teach invariances |
| **Causal** | uses only past data, so it can run live |
| **GIL** | Python's global interpreter lock: only one thread runs Python code at a time |

---

## 18. Questions students are likely to ask

**Can people hear it?** Some can. All four participants reported hearing the probe faintly; younger ears hear 18 kHz. The level is modest (−12 dBFS per speaker at 60 % volume), and the tones could be shifted higher on laptops with better speakers.

**Does music or talking break it?** No. Speech and music are mostly below 15 kHz and are filtered out. One of the three parts is recorded *with music playing*, and for a new person it's actually the best part: 0.83 accuracy, against 0.82 close up. The hardest part is the **far** distance (0.74): a farther hand reflects less sound.

**Why not just use the camera?** Privacy, darkness, and the camera being in use or covered. Sound is also far cheaper to process.

**Why 6 gestures and not 11?** More repetitions per gesture per person beat more classes for generalising to new people. The other gestures can come back once there's more data.

**Why is the new-person number so much lower than random-split?** Each person moves differently, sits differently and has a different laptop and room. The random split hides that by letting the model see the same person in training.

**Is 80 % good enough to use?** For a demo with a confidence threshold, yes. It acts on about 94 % of gestures and is right about 82 % of the time for a stranger. A naive extrapolation of the learning curve points to roughly 85–90 % with about 10 people. That's a guess, not a measurement.

**How long does training take?** One model trains in about 1.5 minutes on a MacBook GPU. The full evaluation (30 trainings) takes about 45 minutes.

**What does the model actually look at?** Two "speed over time" pictures, one per speaker. It learns direction (toward or away), rhythm (one or two bursts), and which speaker sees the hand first.

**Could it work on phones?** The principle, yes: phones have speakers and microphones close together. The tone grid, the sound check and the data would all need redoing for each device.

---

## Appendix A: every figure

| File | Shows |
|---|---|
| `01_system_overview.png` | the full pipeline |
| `02_probe_spectrum.png` | the 8 tones as the microphone hears them |
| `03_doppler_physics.png` | Doppler shift vs hand speed |
| `04_detection_timeline.png` | a real recording: motion energy, thresholds, beeps, detections, Doppler image |
| `05_session_flow.png` | the self-guided session and its 9 sets |
| `06_dataset_composition.png` | windows per class and person |
| `07_reaction_times.png` | motion onset after the cue, per person |
| `08_class_mean_images.png` | the average Doppler image per class, both speakers |
| `09_single_trial_examples.png` | single trials: same gesture, different people |
| `10_quality_mute_incident.png` | the muted-laptop dropout found by verification |
| `11_tone_snr_by_laptop.png` | tone SNR on each participant's MacBook |
| `12_preprocessing_steps.png` | microphone → tone levels → baseband → Doppler image |
| `13_architecture.png` | CNN + TCN architecture |
| `14_augmentations.png` | speed change, masks, left/right mirror |
| `15_results_by_protocol.png` | macro-F1 for 3 protocols × 3 models |
| `16_progress_over_runs.png` | scores across the three dataset versions |
| `17_learning_curve.png` | new-person accuracy vs number of training people |
| `18_confusion_new_person.png` | confusion matrices for a new person (all classes; gestures only) |
| `19_per_class_f1.png` | per-gesture F1 for a new person |
| `20_per_person_new_person.png` | each person held out, across dataset versions |
| `21_false_alarms.png` | false alarms and misses |
| `22_confidence_vs_coverage.png` | the confidence-threshold trade-off |
| `23_training_curves.png` | training loss and held-out accuracy over epochs |
| `24_feature_importance.png` | which hand-made features generalise |
| `25_live_vs_offline.png` | evaluated vs live model: speed and accuracy |
| `26_runtime_timeline.png` | one gesture through the live app, in time |
| `gui_01…08` | the app: calibrating, deck with a recognised real gesture, sonar, photos, music, guide, desktop-mode panel |
| `rec_01…08` | the recording app: welcome, session name, checklist, how it works, part intro, set, beep cue, set feedback |

The app screenshots were made by **replaying harry's real recording through the live engine**, so the sonar traces, detections and the recognised "Swipe left 98 %" are real, not simulated.
