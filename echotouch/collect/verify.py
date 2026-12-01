"""Deep verification of recorded sessions: `python -m echotouch.collect verify`.

Runs on the imported dataset (data/), never on the raw zips. For every session it checks:

  audio      FLAC decodes completely; length matches meta; sample rate; clipping
  timing     wall clock vs audio clock over the session (dropped audio or stalls show up as drift)
  probe      every tone present the whole time (per-second level), no dropouts or volume changes
  clock      during the still calibration, the direct-path phase must not ramp in proportion to
             frequency (that would be a speaker/mic clock mismatch, not hand movement)
  trials     valid trials per label; QC re-run offline from the audio; still trials that moved
  latency    detected motion onset after each cue (participants reacting to the cue)

Writes reports/verify/<timestamp>.md and .json, and prints a summary.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from echotouch.collect.qc import detect_offline, parse_trials
from echotouch.collect.session import DataStore, read_events, read_json

OK, WARN, BAD = "ok", "warn", "bad"


def _grade(*levels: str) -> str:
    return BAD if BAD in levels else WARN if WARN in levels else OK


def _tone_track(path: Path, fs: int, tones: list[int]) -> dict:
    """Per-second amplitude, phase and SNR of each tone (exact 1 Hz FFT bins; tones are integer Hz)."""
    amps, phases, snrs = [], [], []
    bins = np.array(tones)
    with sf.SoundFile(str(path)) as f:
        while True:
            x = f.read(fs, dtype="float64", always_2d=True)
            if len(x) < fs:
                break
            X = np.fft.rfft(x[:, 0] * np.hanning(fs))
            a = np.abs(X[bins])
            # Noise: median of nearby bins that aren't tones.
            noise = []
            for b in bins:
                nb = np.r_[b - 120 : b - 20, b + 20 : b + 120]
                noise.append(np.median(np.abs(X[nb])))
            amps.append(a)
            phases.append(np.angle(X[bins]))
            snrs.append(20 * np.log10(a / (np.array(noise) + 1e-20) + 1e-20))
    return {"amp": np.array(amps), "phase": np.array(phases), "snr": np.array(snrs)}


def verify_session(d: Path, collect_cfg: dict) -> dict:
    meta = read_json(d / "meta.json", {})
    tx = read_json(d / "tx.json", {})
    events = read_events(d / "events.jsonl")
    fs = int(tx.get("fs", 48000))
    tones = [int(t["freq"]) for t in tx.get("tones", [])]
    r: dict = {"session_id": d.name, "kind": meta.get("kind"), "participant": meta.get("participant"),
               "tag": meta.get("session_tag"), "condition": meta.get("condition"), "status": meta.get("status"),
               "design": meta.get("design", "interleaved" if meta.get("kind") == "block" else None)}
    issues: list[tuple[str, str]] = []

    # ---- audio file -------------------------------------------------------------------------------
    info = sf.info(str(d / "mic.flac"))
    r["duration_s"] = round(info.frames / info.samplerate, 1)
    r["channels"] = info.channels
    if info.samplerate != fs:
        issues.append((BAD, f"sample rate {info.samplerate} != {fs}"))
    if meta.get("n_samples") and abs(info.frames - meta["n_samples"]) > fs // 10:
        issues.append((BAD, f"audio has {info.frames} frames, meta says {meta['n_samples']}"))
    peak = 0.0
    with sf.SoundFile(str(d / "mic.flac")) as f:  # full decode: catches truncated/corrupt FLAC
        n = 0
        for blk in f.blocks(blocksize=fs * 10, dtype="float32", always_2d=True):
            if not np.isfinite(blk).all():
                issues.append((BAD, "non-finite samples"))
                break
            peak = max(peak, float(np.abs(blk).max()))
            n += len(blk)
    r["decoded_frames"] = n
    if n != info.frames:
        issues.append((BAD, f"decoded {n} of {info.frames} frames (truncated?)"))
    r["peak_after_highpass"] = round(peak, 4)
    r["xruns"] = meta.get("xruns", 0)
    r["clipped_blocks"] = meta.get("clipped_blocks", 0)
    if r["xruns"]:
        issues.append((WARN if r["xruns"] < 20 else BAD, f"{r['xruns']} audio over/underruns"))
    if r["clipped_blocks"]:
        issues.append((WARN, f"{r['clipped_blocks']} clipped input blocks"))

    # ---- wall clock vs audio clock (stalls / lost audio) --------------------------------------
    if len(events) > 2:
        e0, e1 = events[0], events[-1]
        drift = (e1["wall"] - e0["wall"]) - (e1["sample"] - e0["sample"]) / fs
        r["wall_vs_audio_drift_s"] = round(drift, 2)
        # Biggest single jump between consecutive events (a stall shows as wall >> audio).
        jumps = [((b["wall"] - a["wall"]) - (b["sample"] - a["sample"]) / fs) for a, b in zip(events, events[1:])]
        r["max_stall_s"] = round(max(jumps), 2) if jumps else 0.0
        if abs(drift) > 1.0 or r["max_stall_s"] > 1.0:
            issues.append((BAD if abs(drift) > 5 else WARN, f"wall vs audio drift {drift:+.1f} s (stall or lost audio)"))

    # ---- probe tones over the whole recording ------------------------------------------------
    probe_on = next((e["sample"] for e in events if e["type"] == "probe_on"), None)
    probe_off = next((e["sample"] for e in events if e["type"] == "probe_off"), None)
    if tones and probe_on is not None:
        tr = _tone_track(d / "mic.flac", fs, tones)
        s0 = int(np.ceil((probe_on + fs) / fs))  # skip the fade-in second
        s1 = int((probe_off or info.frames) // fs) - 1
        snr = tr["snr"][s0:s1]
        amp = tr["amp"][s0:s1]
        if len(snr):
            med = np.median(snr, axis=0)
            r["tone_snr_db_median"] = {str(t): round(float(v), 1) for t, v in zip(tones, med)}
            low_secs = int(((snr < 15).sum(axis=1) >= len(tones) // 2).sum())
            r["probe_weak_seconds"] = low_secs
            if low_secs > 2:
                issues.append((BAD if low_secs > 0.05 * len(snr) else WARN,
                               f"probe weak/missing in {low_secs} s of {len(snr)} (volume change, mute or other app?)"))
            # Big level steps in all tones at once = volume change.
            lvl = 20 * np.log10(np.median(amp, axis=1) + 1e-20)
            steps = np.abs(np.diff(np.convolve(lvl, np.ones(5) / 5, mode="valid")))
            r["max_level_step_db"] = round(float(steps.max()), 1) if len(steps) else 0.0
            weak = [t for t, v in zip(tones, med) if v < 20]
            if weak:
                issues.append((WARN, f"weak tones (median SNR < 20 dB): {weak}"))
        # Clock check in the still calibration: phase slope vs frequency.
        a = next((e["sample"] for e in events if e["type"] == "calib_idle_start"), None)
        b = next((e["sample"] for e in events if e["type"] == "calib_idle_end"), None)
        if a is not None and b is not None:
            i0, i1 = int(np.ceil(a / fs)), int(b // fs)
            ph = np.unwrap(tr["phase"][i0:i1], axis=0)
            if len(ph) >= 4:
                slopes = np.polyfit(np.arange(len(ph)), ph, 1)[0] * 60  # rad/min
                r["idle_phase_slope_rad_min"] = {str(t): round(float(v), 3) for t, v in zip(tones, slopes)}
                # A clock mismatch gives slope ∝ frequency, all the same sign.
                ratio = slopes / np.array(tones)
                coherent = np.all(np.sign(ratio) == np.sign(ratio[0])) and np.std(ratio) < 0.3 * abs(np.mean(ratio))
                r["idle_clock_ppm"] = round(float(np.mean(ratio) / (2 * np.pi) / 60 * 1e6), 3)
                r["idle_clock_coherent"] = bool(coherent)
                if coherent and abs(r["idle_clock_ppm"]) > 1.0:
                    issues.append((WARN, f"speaker/mic clock offset ≈ {r['idle_clock_ppm']} ppm"))
                r["idle_max_slope_rad_min"] = round(float(np.abs(slopes).max()), 3)
    elif tones:
        issues.append((BAD, "no probe_on event: probe never started"))

    weak_secs = set()
    if tones and probe_on is not None and "tr" in locals():
        on_s = int(np.ceil((probe_on + fs) / fs))
        off_s = int((probe_off or info.frames) // fs) - 1
        weak_secs = {i for i in range(on_s, min(off_s, len(tr["snr"])))
                     if (tr["snr"][i] < 15).sum() >= max(1, len(tones) // 2)}
    bad_trials: dict[str, str] = {}

    # ---- trials, QC, latency -----------------------------------------------------------------
    if meta.get("kind") in ("block", "practice"):
        trials = parse_trials(events)
        valid = [t for t in trials if t["valid"]]
        r["trials_total"] = len(trials)
        r["trials_valid"] = len(valid)
        r["valid_per_label"] = dict(sorted(Counter(t["label"] if t["kind"] == "gesture" else f"none:{t['kind']}"
                                                   for t in valid).items()))
        r["redone_or_aborted"] = sum(1 for t in trials if t["redone"] or t["aborted"])
        det, floor = detect_offline(d, collect_cfg["qc"])
        r["floor_db"] = round(floor, 1) if floor is not None else None
        timing = meta.get("timing", collect_cfg["timing"])
        default_w = int((timing["perform_s"] + collect_cfg["qc"]["window_pad_s"]) * fs)
        one = zero = multi = 0
        still_moved = still_total = 0
        lat = defaultdict(list)
        cue_types = Counter()
        for t in valid:
            a = t["cue_sample"]
            w = int(t["window_s"] * fs) if t.get("window_s") else default_w
            if any(sec in weak_secs for sec in range(a // fs, (a + w) // fs + 1)):
                bad_trials[t["trial_id"]] = "probe missing (output muted or volume changed)"
                continue
            evs = [e for e in det if e[0] < a + w and e[1] > a]
            if t["kind"] == "gesture":
                if len(evs) == 1:
                    one += 1
                elif not evs:
                    zero += 1
                else:
                    multi += 1
                starts = [e[0] for e in evs if e[0] >= a]
                if starts:
                    lat[t["label"]].append((min(starts) - a) / fs)
            elif t["kind"] in ("idle", "hover"):
                still_total += 1
                still_moved += bool(evs)
        for ev in events:
            if ev["type"] == "cue":
                cue_types[ev.get("cue", "visual")] += 1
        g = one + zero + multi
        r["gesture_single_event_frac"] = round(one / g, 3) if g else None
        r["gesture_no_event"] = zero
        r["gesture_multi_event"] = multi
        r["still_with_motion"] = f"{still_moved}/{still_total}"
        r["cue_types"] = dict(cue_types)
        all_lat = [x for v in lat.values() for x in v]
        if all_lat:
            q = np.percentile(all_lat, [10, 50, 90])
            r["onset_after_cue_s"] = {"p10": round(q[0], 2), "median": round(q[1], 2), "p90": round(q[2], 2)}
            r["onset_median_by_label"] = {k: round(float(np.median(v)), 2) for k, v in sorted(lat.items())}
        if meta.get("kind") == "block" and g:
            detected = (one + multi) / g
            if detected < 0.6:
                issues.append((BAD, f"only {100 * detected:.0f}% of gesture trials show any motion"))
            elif detected < 0.85:
                issues.append((WARN, f"{100 * detected:.0f}% of gesture trials show motion (target ≥ 85%)"))
        if still_total and still_moved / still_total > 0.3:
            issues.append((WARN, f"motion in {still_moved}/{still_total} still trials"))
    elif meta.get("kind") == "free":
        det, floor = detect_offline(d, collect_cfg["qc"])
        mins = r["duration_s"] / 60
        r["floor_db"] = round(floor, 1) if floor is not None else None
        r["motion_events_per_min"] = round(len(det) / mins, 2) if mins else None
        if mins < 1:
            issues.append((WARN, f"free-use recording only {mins:.1f} min"))

    r["excluded_trials"] = bad_trials
    if bad_trials:
        issues.append((WARN, f"{len(bad_trials)} trial(s) excluded: " + ", ".join(sorted(bad_trials))))
    # Derived, regenerable: lives next to the imported session (never in the raw zips).
    from echotouch.collect.session import write_json

    write_json(d / "verify.json", {"grade": None, "excluded_trials": bad_trials, "issues": [m for _, m in issues]})

    if r["status"] not in ("complete",):
        issues.append((WARN, f"session status '{r['status']}'"))
    r["issues"] = [f"{lvl.upper()}: {msg}" for lvl, msg in issues]
    r["grade"] = _grade(*(lvl for lvl, _ in issues))
    vj = read_json(d / "verify.json", {}) or {}
    vj.update(grade=r["grade"], issues=r["issues"], verified=datetime.now().isoformat(timespec="seconds"),
              fingerprint=_fingerprint(d), version=VERIFY_VERSION, result=json.loads(json.dumps(r, default=_jsonable)))
    write_json(d / "verify.json", vj)
    return r


VERIFY_VERSION = 1  # bump when checks change, to force a re-check of every session


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


def _fingerprint(d: Path) -> dict:
    """Size + mtime of the files a verification depends on."""
    return {f: [(d / f).stat().st_size, int((d / f).stat().st_mtime)] for f in ("mic.flac", "events.jsonl", "meta.json")
            if (d / f).exists()}


def cached_result(d: Path) -> dict | None:
    vj = read_json(d / "verify.json", {}) or {}
    if vj.get("version") == VERIFY_VERSION and vj.get("fingerprint") == _fingerprint(d) and vj.get("result"):
        return vj["result"]
    return None


def verify_store(store: DataStore, collect_cfg: dict, participant: str | None = None,
                 include_practice: bool = False, recheck: bool = False, progress=print) -> dict:
    sessions = [s for s in store.sessions() if not s.get("sim")]
    if participant:
        sessions = [s for s in sessions if s.get("participant") == participant.upper()]
    if not include_practice:
        sessions = [s for s in sessions if s.get("kind") != "practice"]
    results = []
    for i, s in enumerate(sessions):
        cached = None if recheck else cached_result(s["_dir"])
        if cached is not None:
            results.append(cached)
            continue
        progress(f"[{i + 1}/{len(sessions)}] {s['_dir'].name}")
        try:
            results.append(verify_session(s["_dir"], collect_cfg))
        except Exception as e:  # noqa: BLE001
            results.append({"session_id": s["_dir"].name, "grade": BAD, "issues": [f"BAD: verification crashed: {e!r}"],
                            "participant": s.get("participant"), "kind": s.get("kind")})
    visits = {}
    for p in sorted(store.visits_dir.glob("*.json")) if store.visits_dir.exists() else []:
        v = read_json(p, {})
        hw = store.hwcheck_dir / v.get("visit_id", "") / "report.json"
        visits[v.get("visit_id")] = {"participant": v.get("participant"), "tag": v.get("session_tag"),
                                     "status": v.get("status"), "machine": (v.get("machine") or {}).get("mac_model"),
                                     "placement": v.get("placement"), "handedness": v.get("handedness"),
                                     "audio_cues": v.get("audio_cues"), "hwcheck": read_json(hw, None)}
    return {"created": datetime.now().isoformat(timespec="seconds"), "sessions": results, "visits": visits}


def format_report(rep: dict, participants: dict) -> str:
    L = [f"# EchoTouch data verification ({rep['created']})", ""]
    ses = rep["sessions"]
    people = sorted({s.get("participant") for s in ses if s.get("participant")})
    L.append("## Summary")
    L.append("")
    L.append(f"- People: **{len(people)}** ({', '.join(people)})")
    L.append(f"- Sessions checked: {len(ses)}: " + ", ".join(f"{g} {n}" for g, n in Counter(s['grade'] for s in ses).items()))
    tot = Counter()
    per_person = defaultdict(Counter)
    for s in ses:
        if s.get("kind") == "block":
            for k, v in (s.get("valid_per_label") or {}).items():
                tot[k] += v
                per_person[s["participant"]][k] += v
    if tot:
        labels = [k for k in ["tap", "double_tap", "push", "pull", "swipe_left", "swipe_right"] if k in tot]
        labels += sorted(k for k in tot if k not in labels)
        L.append("")
        L.append("Valid trials per label (gesture blocks only):")
        L.append("")
        L.append("| person | " + " | ".join(labels) + " |")
        L.append("|---|" + "---|" * len(labels))
        for p in sorted(per_person):
            L.append(f"| {p} | " + " | ".join(str(per_person[p][k]) for k in labels) + " |")
        L.append("| **total** | " + " | ".join(f"**{tot[k]}**" for k in labels) + " |")
    L.append("")
    L.append("## Visits")
    L.append("")
    L.append("| visit | person | tag | Mac | placement | hand | cues | hw check |")
    L.append("|---|---|---|---|---|---|---|---|")
    for vid, v in rep["visits"].items():
        hw = v.get("hwcheck") or {}
        vd = hw.get("verdict", {})
        hwtxt = ("go" if vd.get("go") else "failed: " + ", ".join(k[:-3] for k, ok in vd.items() if k != "go" and not ok)) if vd else "-"
        if hw.get("heard_tone"):
            hwtxt += "; heard tone"
        L.append(f"| {vid} | {v['participant']} | {v.get('tag') or '-'} | {v.get('machine')} | {v.get('placement')} | "
                 f"{v.get('handedness')} | {'beep' if v.get('audio_cues') else ('visual' if v.get('audio_cues') is False else 'n/a (old kit)')} | {hwtxt} |")
    L.append("")
    L.append("## Sessions")
    for s in ses:
        L.append("")
        L.append(f"### {s['grade'].upper()} · {s['session_id']}")
        keys = ["kind", "design", "condition", "status", "duration_s", "xruns", "clipped_blocks", "wall_vs_audio_drift_s",
                "max_stall_s", "probe_weak_seconds", "max_level_step_db", "idle_clock_ppm", "idle_max_slope_rad_min",
                "floor_db", "trials_valid", "redone_or_aborted", "gesture_single_event_frac", "gesture_no_event",
                "gesture_multi_event", "still_with_motion", "cue_types", "onset_after_cue_s", "motion_events_per_min"]
        L.append("- " + " · ".join(f"{k}: {s[k]}" for k in keys if s.get(k) is not None))
        if s.get("tone_snr_db_median"):
            L.append("- tone SNR (median dB): " + ", ".join(f"{k}: {v}" for k, v in s["tone_snr_db_median"].items()))
        if s.get("onset_median_by_label"):
            L.append("- onset median by label (s): " + ", ".join(f"{k}: {v}" for k, v in s["onset_median_by_label"].items()))
        for i in s.get("issues", []):
            L.append(f"- **{i}**")
    return "\n".join(L) + "\n"


def write_report(rep: dict, participants: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    md = out_dir / f"verify_{stamp}.md"
    md.write_text(format_report(rep, participants))
    (out_dir / f"verify_{stamp}.json").write_text(json.dumps(rep, indent=2, default=str))
    return md
