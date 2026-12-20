"""Studio engine for the VeloxVoice music lane.

Upgrades the original ``piano_engine.py`` (kept untouched) into a multi-lane
studio:

* SheetSage2 melody is classified into **RH piano** vs **acoustic guitar**
  using separated ``piano.wav`` / ``guitar.wav`` stems when available.
* Accompaniment distinguishes **LH piano** vs **bass** vs **guitar**; a
  bass stem is transcribed when present, otherwise chord-derived root/fifth
  fallback is used.
* **Drum kit / drum notation** comes from a separated ``drums.wav`` stem
  (htdemucs_6s) with our own original 5-line studio percussion key map, lane
  WAV stems and timed events.  Generated chord-groove drums are only a
  fallback.  A post-processing stage (phase-aware grid snap, same-lane
  de-duplication, cross-lane bleed suppression, weak-hit filtering) runs on
  top of the raw detector.
* Engines exposed by the API: ``studio``, ``guitar``, ``piano`` (SheetSage
  alias), ``piano_bytedance`` (ByteDance CRNN first, then code-validated
  comparison against SheetSage melody).

The module deliberately imports ``piano_engine`` for shared ABC/staff/score
helpers instead of mutating it.
"""
from __future__ import annotations

import bisect
import importlib.util
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import harmonic_comb as hc
from . import piano_engine as pe
from . import studio_midi

REPO_ROOT = Path(__file__).resolve().parents[3]

DRUM_LANES = ("kick", "snare", "closed_hat", "open_hat", "crash")
DRUM_LABELS = {
    "kick": "Kick",
    "snare": "Snare",
    "closed_hat": "Closed Hat",
    "open_hat": "Open Hat",
    "crash": "Crash",
}
DRUM_MIDI = {"kick": 36, "snare": 38, "closed_hat": 42, "open_hat": 46, "crash": 49}
STUDIO_KIT_NAME = "Velox Studio Drum Kit"
DRUM_KIT_VERSION = 1
DRUM_EVENT_DURATION = 0.05

# Our own original 5-line percussion layout (diatonic steps relative to the
# middle staff line): crash sits highest, hats above the staff, snare in the
# staff, kick below it.  Head style follows standard percussion notation:
# x for cymbals/closed hat, circle-x for open hat, oval for drums.
STUDIO_KIT_KEYS = {
    "kick": {"midi": 36, "step": -3, "head": "normal", "voice": 2, "name": "Kick"},
    "snare": {"midi": 38, "step": 1, "head": "normal", "voice": 1, "name": "Snare"},
    "closed_hat": {"midi": 42, "step": 5, "head": "x", "voice": 1, "name": "Closed Hat"},
    "open_hat": {"midi": 46, "step": 5, "head": "circle-x", "voice": 1, "name": "Open Hat"},
    "crash": {"midi": 49, "step": 6, "head": "x", "voice": 1, "name": "Crash"},
}


def _diatonic_pitch(step: int) -> str:
    step = int(step)
    letters = "CDEFGAB"
    idx = (step + 34) % 7
    octave = (step + 34) // 7
    return f"{letters[idx]}{octave}"


def studio_drum_key(lane_or_midi) -> dict:
    """Return our studio drum-key metadata for a lane name or MIDI pitch."""
    lane = None
    midi = None
    if isinstance(lane_or_midi, str) and lane_or_midi.strip().lower() in STUDIO_KIT_KEYS:
        lane = lane_or_midi.strip().lower()
        midi = STUDIO_KIT_KEYS[lane]["midi"]
    else:
        try:
            midi = int(lane_or_midi)
        except (TypeError, ValueError):
            raise ValueError(f"unknown drum key: {lane_or_midi!r}")
        lane = next((k for k, meta in STUDIO_KIT_KEYS.items() if meta["midi"] == midi), None)
    if lane is None or midi is None:
        return {
            "midi": midi if midi is not None else 0,
            "name": f"Note {midi}" if midi is not None else "Unknown",
            "step": 0,
            "head": "normal",
            "voice": 1,
            "pitch": _diatonic_pitch(0),
        }
    meta = STUDIO_KIT_KEYS[lane]
    return {
        "midi": meta["midi"],
        "name": meta["name"],
        "step": meta["step"],
        "head": meta["head"],
        "voice": meta["voice"],
        "pitch": _diatonic_pitch(meta["step"]),
    }


def drum_kit_metadata() -> dict:
    return {
        "name": STUDIO_KIT_NAME,
        "version": DRUM_KIT_VERSION,
        "layout": "5-line studio percussion",
        "lanes": list(DRUM_LANES),
        "labels": dict(DRUM_LABELS),
        "midi": dict(DRUM_MIDI),
        "keys": {lane: studio_drum_key(lane) for lane in DRUM_LANES},
        "positions": {lane: STUDIO_KIT_KEYS[lane]["step"] for lane in DRUM_LANES},
        "voices": {"hands": 1, "feet": 2},
    }


def _drum_event(lane: str, time_s: float, velocity: float = 0.8,
                *, bpm: float | None = None, source: str = "generated") -> dict:
    lane = str(lane or "").strip().lower()
    if lane not in DRUM_LANES:
        raise ValueError(f"unknown drum lane: {lane!r}")
    t = max(0.0, float(time_s))
    midi = DRUM_MIDI[lane]
    key = studio_drum_key(lane)
    event = {
        "lane": lane,
        "label": DRUM_LABELS[lane],
        "midi": midi,
        "time": round(t, 4),
        "start": round(t, 4),
        "duration": DRUM_EVENT_DURATION,
        "velocity": round(max(0.05, min(1.0, float(velocity))), 3),
        "source": source,
        "position": key["step"],
        "head": key["head"],
        "voice": key["voice"],
        "name": key["name"],
        "pitch": key["pitch"],
    }
    if bpm:
        event["beat"] = round(t * float(bpm) / 60.0 * 4.0) / 4.0
    return event


DRUM_MIN_GAP_SECONDS = {
    "kick": 0.09,
    "snare": 0.075,
    "closed_hat": 0.045,
    "open_hat": 0.08,
    "crash": 0.25,
}


def estimate_beat_phase(events, bpm: float, grid: float = 0.25) -> float:
    """Estimate the beat-grid phase (seconds) from kick/snare hits."""
    if not math.isfinite(float(bpm)) or float(bpm) <= 0:
        raise ValueError(f"invalid bpm: {bpm!r}")
    step_s = (60.0 / float(bpm)) * float(grid)
    if step_s <= 0:
        raise ValueError(f"invalid grid: {grid!r}")
    sin_sum = cos_sum = weight_sum = 0.0
    for event in events or []:
        if not isinstance(event, dict):
            continue
        lane = str(event.get("lane") or "").strip().lower()
        if lane not in ("kick", "snare"):
            continue
        try:
            t = float(event.get("time", 0.0))
            vel = float(event.get("velocity", 0.8))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t) or t < 0:
            continue
        angle = 2.0 * math.pi * ((t % step_s) / step_s)
        weight = max(0.05, min(1.0, vel))
        sin_sum += weight * math.sin(angle)
        cos_sum += weight * math.cos(angle)
        weight_sum += weight
    if weight_sum <= 0:
        return 0.0
    magnitude = math.hypot(sin_sum, cos_sum) / weight_sum
    if magnitude < 0.15:
        return 0.0
    angle = math.atan2(sin_sum, cos_sum)
    phase = (angle / (2.0 * math.pi)) * step_s
    if phase < 0:
        phase += step_s
    # Keep phase in [-step/2, step/2] around zero for tiny offsets.
    if phase > step_s * 0.5:
        phase -= step_s
    return round(phase, 6)


def postprocess_drum_events(
    events,
    *,
    bpm: float | None = None,
    meter=(4, 4),
    grid: float = 0.25,
    beat_phase: float | None = None,
    snap_tolerance_s: float | None = None,
    bleed_tolerance_s: float = 0.04,
    min_velocity: float = 0.12,
) -> tuple[list[dict], dict]:
    """Post-process raw drum hits: bleed suppression, dedupe, grid snap.

    Deterministic rules (our own studio post-processor):

    1. **Cross-lane bleed**: a weak snare within ``bleed_tolerance_s`` of a
       stronger kick is treated as low-band bleed and removed; a weak
       closed hat immediately after an open hat (within 20 ms) is removed.
       Legitimate simultaneous crash + closed-hat hits are preserved.
    2. **Same-lane de-duplication**: events closer than the per-lane refractory
       gap are merged (louder velocity wins, earliest grid-friendly time kept).
    3. **Weak-hit filter**: velocity below ``min_velocity`` is dropped.
    4. **Phase-aware grid snap**: when ``bpm`` is given, the 16th-note grid
       phase is estimated from kick/snare hits and events within
       ``snap_tolerance_s`` snap to the nearest grid slot; ``raw_time`` retains
       the detector time and ``snapped`` records the decision.

    Returns ``(events, report)`` with quantitative counters used by tests and
    the studio UI diagnostics.
    """
    if not isinstance(meter, (list, tuple)) or len(meter) != 2:
        raise ValueError(f"meter must be [numerator, denominator]: {meter!r}")
    if events is None:
        events = []
    if not isinstance(events, (list, tuple)):
        raise ValueError("events must be a list of dicts")
    bpm_value = hc.validate_bpm(bpm) if bpm is not None else None
    if not isinstance(grid, (int, float)) or not math.isfinite(float(grid)) or float(grid) <= 0:
        raise ValueError(f"grid must be positive beats: {grid!r}")
    grid = float(grid)
    step_s = ((60.0 / bpm_value) * grid) if bpm_value else 0.0
    if snap_tolerance_s is None:
        snap_tolerance_s = min(0.075, step_s * 0.42) if step_s else 0.0
    snap_tolerance_s = max(0.0, float(snap_tolerance_s))
    if beat_phase is None:
        beat_phase = estimate_beat_phase(events, bpm_value, grid) if bpm_value else 0.0
    beat_phase = float(beat_phase or 0.0)

    report = {
        "raw_count": 0,
        "kept_count": 0,
        "removed_duplicates": 0,
        "removed_bleed": 0,
        "removed_weak": 0,
        "removed_invalid": 0,
        "snapped_count": 0,
        "phase_seconds": round(beat_phase, 6),
        "grid_beats": grid,
        "snap_tolerance_s": round(snap_tolerance_s, 4),
        "bpm": bpm_value,
        "method": "bleed-dedupe-weak-gridsnap-v1",
    }

    rows = []
    for raw in events:
        report["raw_count"] += 1
        if not isinstance(raw, dict):
            report["removed_invalid"] += 1
            continue
        lane = str(raw.get("lane") or "").strip().lower()
        if lane not in DRUM_LANES:
            report["removed_invalid"] += 1
            continue
        try:
            t = float(raw.get("time", raw.get("start", 0.0)))
            vel = float(raw.get("velocity", 0.8))
        except (TypeError, ValueError):
            report["removed_invalid"] += 1
            continue
        if not math.isfinite(t) or t < 0:
            report["removed_invalid"] += 1
            continue
        if not math.isfinite(vel):
            report["removed_invalid"] += 1
            continue
        rows.append({
            "lane": lane,
            "time": t,
            "velocity": max(0.0, min(1.0, vel)),
            "raw": raw,
        })
    rows.sort(key=lambda r: (r["time"], DRUM_LANES.index(r["lane"])))

    # 1) cross-lane bleed suppression
    filtered = []
    for row in rows:
        lane, t, vel = row["lane"], row["time"], row["velocity"]
        drop = False
        if lane == "snare":
            for other in rows:
                if other["lane"] == "kick" and abs(other["time"] - t) <= bleed_tolerance_s:
                    if vel < other["velocity"] * 0.45:
                        drop = True
                        break
        elif lane == "closed_hat":
            for other in rows:
                if other["lane"] == "open_hat":
                    dt = t - other["time"]
                    if -0.01 <= dt <= 0.02 and vel < other["velocity"] * 0.6:
                        drop = True
                        break
        if drop:
            report["removed_bleed"] += 1
            continue
        if vel < min_velocity:
            report["removed_weak"] += 1
            continue
        filtered.append(row)

    # 2) same-lane deduplication / refractory gap merge
    kept = []
    last_by_lane = {}
    for row in filtered:
        lane = row["lane"]
        gap = DRUM_MIN_GAP_SECONDS.get(lane, 0.06)
        prev = last_by_lane.get(lane)
        if prev is not None and abs(row["time"] - prev["time"]) < gap:
            report["removed_duplicates"] += 1
            if row["velocity"] > prev["velocity"] * 1.08:
                prev["velocity"] = row["velocity"]
                prev["time"] = row["time"]
            continue
        last_by_lane[lane] = row
        kept.append(row)

    # 3) phase-aware grid snap
    out = []
    for row in kept:
        lane = row["lane"]
        t = row["time"]
        snapped_time = t
        snapped = False
        if step_s > 0 and snap_tolerance_s > 0:
            k = round((t - beat_phase) / step_s)
            candidate = beat_phase + k * step_s
            if candidate >= 0.0 and abs(candidate - t) <= snap_tolerance_s:
                snapped_time = candidate
                snapped = True
                report["snapped_count"] += 1
        event = _drum_event(lane, snapped_time, row["velocity"], bpm=bpm_value,
                            source=str(row["raw"].get("source") or "drum-stem"))
        event["raw_time"] = round(t, 4)
        event["snapped"] = snapped
        if not snapped and "beat" not in event and bpm_value:
            event["beat"] = round(t * bpm_value / 60.0 * 4.0) / 4.0
        out.append(event)
    out.sort(key=lambda e: (e["time"], DRUM_LANES.index(e["lane"])))
    report["kept_count"] = len(out)
    return out, report


def _fold_register(pitch: int, low: int, high: int) -> int:
    while pitch > high:
        pitch -= 12
    while pitch < low:
        pitch += 12
    return int(pitch)


def _validate_context(context: dict) -> dict:
    if not isinstance(context, dict):
        raise ValueError("context must be a dict")
    ctx = dict(pe.DEFAULT_CONTEXT)
    ctx.update(context)
    meter = str(ctx.get("meter") or "4/4")
    match = re.match(r"^(\d+)\s*/\s*(\d+)$", meter)
    if not match:
        raise ValueError(f"invalid context meter: {meter!r}")
    num, den = int(match.group(1)), int(match.group(2))
    if num < 1 or den not in (2, 4, 8, 16):
        raise ValueError(f"invalid context meter: {meter!r}")
    try:
        tempo = float(ctx.get("tempo") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid context tempo: {ctx.get('tempo')!r}") from exc
    if not math.isfinite(tempo) or tempo < 20 or tempo > 300:
        raise ValueError(f"context tempo out of range: {tempo!r}")
    ctx["meter"] = meter
    ctx["tempo"] = tempo
    ctx["units_per_bar"] = int(ctx.get("units_per_bar") or max(1, round(16 * num / den)))
    ctx["bar_seconds"] = float(ctx.get("bar_seconds") or (60.0 / tempo * 4.0 * num / den))
    ctx["unit_seconds"] = float(ctx.get("unit_seconds") or (ctx["bar_seconds"] / ctx["units_per_bar"]))
    ctx.setdefault("key", "C")
    return ctx


def validate_chords(chords) -> list[tuple[float, float, int, list[int]]]:
    if chords is None:
        return []
    if not isinstance(chords, (list, tuple)):
        raise ValueError("chords must be a list")
    out = []
    for row in chords:
        if isinstance(row, dict):
            start = row.get("start", row.get("time"))
            end = row.get("end")
            label = row.get("label") or row.get("name") or ""
            try:
                import mir_eval.chord
                root, bitmap, _ = mir_eval.chord.encode(label, reduce_extended_chords=True)
                intervals = [int(x) for x in np.flatnonzero(bitmap)]
            except Exception:
                root, intervals = 0, [0, 4, 7]
            row = (start, end, int(root), intervals)
        if not isinstance(row, (list, tuple)) or len(row) < 4:
            raise ValueError("each chord must be (start, end, root, intervals)")
        try:
            start = float(row[0])
            end = float(row[1])
            root = int(row[2]) % 12
            intervals = [int(round(float(x))) % 12 for x in (row[3] or [])]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid chord row: {row!r}") from exc
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError(f"invalid chord timing: {row!r}")
        if not intervals:
            intervals = [0, 4, 7]
        out.append((start, end, root, intervals))
    return out


# ---------------------------------------------------------------------------
# accompaniment (5 lanes)
# ---------------------------------------------------------------------------
def generate_accompaniment(
    chords,
    duration: float,
    context: dict,
    *,
    with_rh: bool = False,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    """Generate RH piano / LH piano / guitar / bass / drum from chord.lab.

    Returns ``(rh_acc, lh, guitar, bass, drum)``.  The first four are timed
    accompaniment note events in seconds.  ``drum`` is a meter-aware studio
    kit groove (kick/snare/closed_hat/open_hat/crash) used as a fallback when
    no separated drum stem is available; the studio engine prefers drum-lane
    events transcribed from ``drums.wav``.
    """
    duration_value = float(duration)
    if not math.isfinite(duration_value) or duration_value <= 0:
        raise ValueError(f"duration must be positive, got {duration!r}")
    ctx = _validate_context(context)
    chord_rows = validate_chords(chords)

    rh: list[dict] = []
    lh: list[dict] = []
    guitar: list[dict] = []
    bass: list[dict] = []
    step = max(0.25, min(0.6, float(ctx["unit_seconds"]) * 2.0))
    bar_seconds = float(ctx["bar_seconds"])

    for raw_start, raw_end, root, intervals in chord_rows:
        start = max(0.0, float(raw_start))
        end = min(duration_value, float(raw_end))
        if end <= start + 0.05:
            continue
        base = 36 + int(root) % 12
        third = intervals[1] if len(intervals) > 1 else 4
        fifth = intervals[2] if len(intervals) > 2 else 7

        # LH piano: C3-C4 chord arpeggio.
        root3 = _fold_register(base + 12, 45, 60)
        third3 = _fold_register(root3 + third, 45, 60)
        fifth3 = _fold_register(root3 + fifth, 45, 60)
        oct3 = _fold_register(root3 + 12, 45, 60)
        pattern_lh = [root3, fifth3, oct3, third3, fifth3, oct3]

        # RH piano high chord-tone layer (used when a vocal leaves RH sparse).
        root4 = _fold_register(base + 24, 60, 76)
        third4 = _fold_register(root4 + third, 60, 76)
        fifth4 = _fold_register(root4 + fifth, 60, 76)
        oct4 = _fold_register(root4 + 12, 60, 76)
        pattern_rh = [root4, third4, fifth4, oct4, fifth4, third4]

        # Acoustic guitar: E2..A4 arpeggio / light strum voicing.
        root_g = _fold_register(base + 4, 40, 64)
        third_g = _fold_register(root_g + third, 40, 64)
        fifth_g = _fold_register(root_g + fifth, 40, 64)
        oct_g = _fold_register(root_g + 12, 40, 68)
        pattern_guitar = [root_g, fifth_g, third_g, oct_g, fifth_g, third_g]

        cursor, index = start, 0
        while cursor < end - 0.04:
            pitch = pattern_lh[index % len(pattern_lh)]
            lh.append({
                "pitch": int(pitch),
                "start": round(cursor, 4),
                "end": round(min(end, cursor + step * 0.92), 4),
                "velocity": 46 + (index % 3) * 3,
                "source": "generated-chords",
                "instrument": "piano_l",
            })
            if with_rh and index % 2 == 0:
                rh_pitch = pattern_rh[(index // 2) % len(pattern_rh)]
                rh.append({
                    "pitch": int(rh_pitch),
                    "start": round(cursor, 4),
                    "end": round(min(end, cursor + step * 1.7), 4),
                    "velocity": 44 + (index % 3) * 2,
                    "source": "generated-chords",
                    "instrument": "piano_r",
                })
            gpitch = pattern_guitar[index % len(pattern_guitar)]
            guitar.append({
                "pitch": int(gpitch),
                "start": round(cursor, 4),
                "end": round(min(end, cursor + step * 1.55), 4),
                "velocity": 54 + (index % 3) * 4,
                "source": "generated-chords",
                "instrument": "guitar",
            })
            cursor += step
            index += 1

        # Bass: root/fifth long pulses, ~2 bars.
        segment_seconds = max(1.0, bar_seconds * 2.0)
        segments = max(1, int(round((end - start) / segment_seconds)))
        segment = (end - start) / segments
        for index in range(segments):
            note_start = start + index * segment
            pitch = base if index % 2 == 0 else base + fifth
            bass.append({
                "pitch": int(pitch),
                "start": round(note_start, 4),
                "end": round(min(end, note_start + min(segment * 0.9, 2.2)), 4),
                "velocity": 48 + (index % 2) * 4,
                "source": "generated-chords",
                "instrument": "bass",
            })

    # Generated studio drum groove fallback (replaced by stem drums when
    # htdemucs_6s is available).
    drum: list[dict] = []
    tempo = float(ctx["tempo"])
    beat_seconds = 60.0 / tempo
    meter_num, meter_den = (int(x) for x in ctx["meter"].split("/"))
    beats_per_bar = max(1.0, meter_num * 4.0 / meter_den)
    n_bars = max(1, int(math.ceil(duration_value / max(0.1, bar_seconds))))
    for bar in range(n_bars):
        bar_start = bar * bar_seconds
        for beat in range(int(math.floor(beats_per_bar))):
            t = bar_start + beat * beat_seconds
            if t >= duration_value:
                break
            if bar % 8 == 0 and beat == 0:
                drum.append(_drum_event("crash", t, 0.72, bpm=tempo, source="generated-chord-groove"))
            if beat % 2 == 0:
                drum.append(_drum_event("kick", t, 0.9, bpm=tempo, source="generated-chord-groove"))
            elif beats_per_bar >= 2:
                drum.append(_drum_event("snare", t, 0.82, bpm=tempo, source="generated-chord-groove"))
            for sub in (0.0, 0.5):
                ht = t + sub * beat_seconds
                if ht >= duration_value:
                    continue
                if sub == 0.5 and beat == int(math.floor(beats_per_bar)) - 1 and bar % 4 == 3:
                    drum.append(_drum_event("open_hat", ht, 0.52, bpm=tempo, source="generated-chord-groove"))
                else:
                    drum.append(_drum_event("closed_hat", ht, 0.48, bpm=tempo, source="generated-chord-groove"))
    drum.sort(key=lambda e: (e["time"], DRUM_LANES.index(e["lane"])))
    return rh, lh, guitar, bass, drum


# ---------------------------------------------------------------------------
# remote stems + studio drum-lane transcription
# ---------------------------------------------------------------------------
_TOOL_MODULES: dict[str, object] = {}


def _load_tool_module(filename: str, module_name: str):
    if module_name in _TOOL_MODULES:
        return _TOOL_MODULES[module_name]
    tool = REPO_ROOT / "tools" / "music" / filename
    spec = importlib.util.spec_from_file_location(module_name, tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _TOOL_MODULES[module_name] = module
    return module


def _load_separate_module():
    return _load_tool_module("separate_vocals.py", "velox_separate_vocals")


def _load_drum_module():
    return _load_tool_module("drum_model.py", "velox_drum_model")


def _load_basic_pitch_module():
    return _load_tool_module("basic_pitch_model.py", "velox_basic_pitch_model")


def _basic_pitch_stem_notes(stem_arrays, instrument: str, *, max_notes: int = 4000) -> list[dict]:
    """Run the Basic Pitch ONNX backend on one active stem (empty on failure)."""
    arr = (stem_arrays or {}).get(instrument)
    if arr is None or not _stem_active(arr):
        return []
    try:
        module = _load_basic_pitch_module()
        if not module.available():
            return []
        rows = module.transcribe(
            arr, sr=22050, instrument=instrument, max_notes=max_notes,
        )
        return list(rows or [])
    except Exception:
        return []


_BASIC_PITCH_POOL: ThreadPoolExecutor | None = None


def _basic_pitch_pool() -> ThreadPoolExecutor:
    """Persistent worker pool so thread-local ONNX sessions are reused."""
    global _BASIC_PITCH_POOL
    if _BASIC_PITCH_POOL is None:
        _BASIC_PITCH_POOL = ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="velox-basic-pitch")
    return _BASIC_PITCH_POOL


def _run_basic_pitch_lanes(stem_arrays, *, lanes=("piano", "guitar", "bass")):
    """Transcribe active pitched stems in parallel with Basic Pitch."""
    out: dict[str, list[dict]] = {lane: [] for lane in lanes}
    timings: dict[str, float] = {lane: 0.0 for lane in lanes}
    try:
        module = _load_basic_pitch_module()
        if not module.available():
            return out, timings
    except Exception:
        return out, timings
    tasks = {
        lane: stem_arrays.get(lane)
        for lane in lanes
        if stem_arrays.get(lane) is not None and _stem_active(stem_arrays.get(lane))
    }
    if not tasks:
        return out, timings

    def _run(lane: str, arr):
        started = time.monotonic()
        try:
            rows = module.transcribe(
                arr, sr=22050, instrument=lane,
                max_notes=4000,
            ) or []
        except Exception:
            rows = []
        return lane, list(rows), round(time.monotonic() - started, 3)

    pool = _basic_pitch_pool()
    futures = [pool.submit(_run, lane, arr) for lane, arr in tasks.items()]
    for future in as_completed(futures):
        try:
            lane, rows, elapsed = future.result()
        except Exception:
            continue
        out[lane] = rows
        timings[lane] = elapsed
    return out, timings


def _resolve_studio_device(device: str | None) -> str:
    from veloxvoice.runtime.device import resolve_torch_device

    return resolve_torch_device(device, allow_mps=False)


class AudioSource:
    """Lazy single-decode audio cache for the demo Studio request.

    Decodes the uploaded container once into native PCM and serves cached
    mono/stereo views at each model's sample rate (24k SheetSage2, 44.1k
    stereo Demucs, 22.05k/16k recognition lanes).
    """

    def __init__(self, source):
        self.source = source
        self._native = None
        self._sr = None
        self._channels = None
        self._views = {}
        self.decode_calls = 0

    def _ensure_native(self):
        if self._native is not None:
            return
        import os
        import subprocess
        import tempfile

        source = self.source
        tmp = None
        try:
            if not isinstance(source, (str, Path)):
                data = source.read() if hasattr(source, "read") else bytes(source)
                fd, name = tempfile.mkstemp(prefix="velox_audio_", suffix=".bin")
                os.close(fd)
                tmp = Path(name)
                tmp.write_bytes(data if isinstance(data, bytes) else data.encode())
                source = tmp
            proc = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=sample_rate,channels", "-of", "json",
                 str(source)],
                stdout=subprocess.PIPE, check=True, timeout=60)
            stream = json.loads(proc.stdout)["streams"][0]
            sr, channels = int(stream["sample_rate"]), int(stream["channels"])
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(source), "-vn",
                 "-f", "f32le", "-"],
                stdout=subprocess.PIPE, check=True, timeout=600).stdout
            pcm = np.frombuffer(raw, dtype="<f4").reshape(-1, channels).copy()
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        self._native, self._sr, self._channels = pcm, sr, channels
        self.decode_calls += 1

    def _view(self, sr: int, channels: int) -> np.ndarray:
        key = (int(sr), int(channels))
        if key in self._views:
            return self._views[key]
        self._ensure_native()
        if self._sr == sr and self._channels == channels:
            out = self._native.T.copy() if channels == 2 else self._native[:, 0].copy()
        elif self._channels == 1 and channels == 2:
            mono = self._view(sr, 1)
            out = np.stack([mono, mono], axis=0)
        else:
            import subprocess

            cmd = [
                "ffmpeg", "-v", "error", "-f", "f32le",
                "-ar", str(self._sr), "-ac", str(self._channels),
                "-i", "pipe:0", "-vn", "-ac", str(channels),
                "-ar", str(int(sr)), "-f", "f32le", "-",
            ]
            raw = subprocess.run(
                cmd, input=np.ascontiguousarray(self._native, dtype="<f4").tobytes(),
                stdout=subprocess.PIPE, check=True, timeout=600).stdout
            arr = np.frombuffer(raw, dtype="<f4").copy()
            out = (arr if channels == 1 else
                   arr[: (arr.size // channels) * channels].reshape(-1, channels).T)
        self._views[key] = out
        return out

    def mono(self, sr: int = 24000) -> np.ndarray:
        return self._view(sr, 1)

    def stereo(self, sr: int = 44100) -> np.ndarray:
        return self._view(sr, 2)

    def torch_mono(self, sr: int = 24000):
        import torch

        return torch.from_numpy(self.mono(sr).copy())

    def torch_stereo(self, sr: int = 44100):
        import torch

        return torch.from_numpy(self.stereo(sr).copy())


def ensure_stems(
    audio_path: Path,
    session_dir: Path,
    *,
    model: str = "htdemucs_6s",
    force: bool = False,
    device: str = "auto",
    audio_source=None,
) -> tuple[dict[str, Path], dict, str | None]:
    if not audio_path or not Path(audio_path).is_file():
        return {}, {}, f"audio file missing: {audio_path}"
    try:
        module = _load_separate_module()
        kwargs = {
            "device": _resolve_studio_device(device), "model": model,
            "force": force,
        }
        if audio_source is not None:
            kwargs["audio_source"] = audio_source
        result = module.separate_stems(str(audio_path), str(session_dir), **kwargs)
        stems = {name: Path(path) for name, path in (result.get("stems") or {}).items()}
        meta = {
            "model": result.get("model") or model,
            "sample_rate": result.get("sample_rate"),
            "separation_seconds": result.get("separation_seconds"),
            "cache_hit": bool(result.get("cache_hit")),
        }
        return stems, meta, None
    except Exception as exc:  # noqa: BLE001 — fall back to chords/generated lanes
        return {}, {}, f"{type(exc).__name__}: {exc}"


def _band_flux(mag: np.ndarray, freqs: np.ndarray, lo: float, hi: float):
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        zeros = np.zeros(mag.shape[1], dtype=np.float32)
        return zeros, zeros, 0.0
    energy = (mag[mask] ** 2).sum(axis=0).astype(np.float64)
    log_e = np.log1p(energy * 1e3)
    flux = np.maximum(0.0, np.diff(log_e, prepend=log_e[0]))
    flux = np.convolve(flux, np.ones(3) / 3.0, mode="same")
    peak = float(flux.max()) if flux.size else 0.0
    if peak > 0:
        flux = flux / peak
    return flux.astype(np.float32), energy.astype(np.float32), peak


def _peak_frames(flux: np.ndarray, fps: float, *, height=0.10, prominence=0.05,
                 distance_s=0.06) -> np.ndarray:
    if flux.size < 3:
        return np.zeros(0, dtype=int)
    from scipy.signal import find_peaks

    distance = max(1, int(round(distance_s * fps)))
    peaks, _ = find_peaks(flux, height=height, prominence=prominence, distance=distance)
    return peaks.astype(int)


def _filtered_signal(x: np.ndarray, sr: int, kind: str) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    if kind == "kick":
        sos = butter(4, [32, 145], btype="bandpass", fs=sr, output="sos")
    elif kind == "snare":
        sos = butter(4, [150, 6500], btype="bandpass", fs=sr, output="sos")
    else:
        sos = butter(4, 5200, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _render_drum_lane(x: np.ndarray, sr: int, events: list[dict], kind: str,
                      tail_s: float) -> np.ndarray:
    filtered = _filtered_signal(x, sr, kind)
    out = np.zeros_like(x, dtype=np.float32)
    tau = {"kick": 0.075, "snare": 0.07, "closed_hat": 0.028,
           "open_hat": 0.13, "crash": 0.36}.get(kind, 0.08)
    for event in events:
        start = max(0, int((float(event["time"]) - 0.008) * sr))
        length = min(len(x) - start, int(tail_s * sr))
        if length <= 8:
            continue
        piece = filtered[start:start + length].copy()
        t = np.arange(length, dtype=np.float32) / sr
        env = np.exp(-t / tau)
        attack = min(length, max(1, int(0.0015 * sr)))
        env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
        out[start:start + length] += piece * env * float(event.get("velocity", 0.8))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-5:
        out *= min(1.0, 0.88 / peak)
    return out


def _classify_hat_lanes_from_model(
    x: np.ndarray,
    sr: int,
    hh_events: list[tuple[float, float]],
    *,
    bpm: float | None = None,
) -> list[dict]:
    """Split model hi-hat detections into closed/open/crash using HF decay."""
    if not hh_events:
        return []
    n_fft, hop = 1024, 256
    mag = hc._stft_mag(x, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fps = sr / hop
    _high_flux, high_e, _ = _band_flux(mag, freqs, 5500, 11000)
    width = max(1, int(0.012 * fps))
    high_env = np.convolve(high_e.astype(np.float64), np.ones(width) / width, mode="same")
    rows = []
    for time_s, velocity in hh_events:
        p = int(round(float(time_s) * fps))
        if p < 0 or p >= len(high_env):
            continue
        base = float(high_env[max(0, p - 1):min(len(high_env), p + 3)].max())
        if base <= 1e-9:
            continue
        look = high_env[p:min(len(high_env), p + int(0.85 * fps))]
        above = np.where(look < base * 0.25)[0] if look.size else np.zeros(0)
        decay = (float(above[0]) / fps) if above.size else 0.85
        if decay >= 0.30:
            lane = "crash"
        elif decay >= 0.11:
            lane = "open_hat"
        else:
            lane = "closed_hat"
        rows.append(_drum_event(
            lane, round(float(time_s), 4), float(velocity),
            bpm=bpm, source="htdemucs_6s-drums",
        ))
    return rows


def transcribe_drum_stem(
    drum_path: Path | str | np.ndarray,
    *,
    out_dir: Path | str | None = None,
    prefix: str = "studio_drum",
    bpm: float | None = None,
    duration: float | None = None,
    sr: int = 22050,
    method: str = "auto",
) -> dict:
    """Transcribe a separated drum stem into our studio 5-lane events + WAVs.

    ``drum_path`` may be a path or an already-decoded mono waveform at ``sr``;
    the Studio cascade passes the cached stem array to avoid a second read.
    """
    bpm_value = hc.validate_bpm(bpm)
    dur_value = hc.validate_duration(duration)
    if isinstance(drum_path, (str, Path)):
        source = hc.validate_audio_path(drum_path)
        x = hc.decode_audio(source, sr)
    else:
        x, sr = hc.validate_signal(drum_path, sr)
    duration = float(dur_value or (len(x) / float(sr)))
    if float(np.sqrt(np.mean(np.square(x)))) < 1e-4:
        return {
            "source": "htdemucs_6s-drums",
            "events": [],
            "lanes": {lane: [] for lane in DRUM_LANES},
            "stems": {},
            "duration": round(duration, 3),
            "kit": drum_kit_metadata(),
        }
    raw_events: list[dict] | None = None
    detector = "band-flux"
    model_mode = str(method or "auto").strip().lower()
    if model_mode in ("auto", "tcn"):
        try:
            drum_model = _load_drum_module()
            decoded = drum_model.transcribe(x, sr=sr)
        except Exception:
            decoded = None
        if decoded is not None:
            tcn_events: list[dict] = []
            for lane in ("kick", "snare"):
                for t, vel in decoded.get(lane) or []:
                    if t > duration:
                        continue
                    tcn_events.append(_drum_event(
                        lane, round(float(t), 4), float(vel),
                        bpm=bpm_value, source="htdemucs_6s-drums",
                    ))
            tcn_events.extend(_classify_hat_lanes_from_model(
                x, sr, decoded.get("hh") or [], bpm=bpm_value,
            ))
            tcn_events.sort(key=lambda item: (item["time"], DRUM_LANES.index(item["lane"])))
            if tcn_events or model_mode == "tcn":
                raw_events = tcn_events
                detector = "tcn"
    if raw_events is None:
        n_fft, hop = 1024, 256
        mag = hc._stft_mag(x, n_fft, hop)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        fps = sr / hop
        kick_flux, _, _ = _band_flux(mag, freqs, 32, 140)
        body_flux, _, _ = _band_flux(mag, freqs, 150, 450)
        snare_flux_raw, _, _ = _band_flux(mag, freqs, 1600, 6000)
        high_flux, high_e, _ = _band_flux(mag, freqs, 5500, 11000)

        kick_peaks = _peak_frames(kick_flux, fps, height=0.085, prominence=0.045, distance_s=0.10)
        snare_mix = 0.72 * snare_flux_raw + 0.28 * body_flux
        if snare_mix.max() > 0:
            snare_mix = snare_mix / max(1e-6, float(snare_mix.max()))
        snare_peaks = _peak_frames(snare_mix, fps, height=0.09, prominence=0.05, distance_s=0.085)
        kick_times = [p / fps for p in kick_peaks]
        snare_peaks = [
            p for p in snare_peaks
            if not any(abs(p / fps - t) < 0.035 and snare_mix[p] < 0.55 for t in kick_times)
        ]
        high_peaks = _peak_frames(high_flux, fps, height=0.055, prominence=0.03, distance_s=0.055)
        high_env = np.convolve(
            high_e.astype(np.float64),
            np.ones(max(1, int(0.012 * fps))) / max(1, int(0.012 * fps)),
            mode="same",
        )
        high_class = []
        for p in high_peaks:
            if p >= len(high_env):
                continue
            base = float(high_env[max(0, p - 1):min(len(high_env), p + 3)].max())
            if base <= 1e-9:
                continue
            look = high_env[p:min(len(high_env), p + int(0.85 * fps))]
            above = np.where(look < base * 0.25)[0] if look.size else np.zeros(0)
            decay = (float(above[0]) / fps) if above.size else 0.85
            high_class.append((p, decay, float(high_flux[p])))
        high_class.sort(key=lambda item: item[1], reverse=True)
        crash_peaks, open_peaks, closed_peaks = [], [], []
        for p, decay, _strength in high_class:
            if decay >= 0.30 and len(crash_peaks) < 16:
                crash_peaks.append(p)
            elif decay >= 0.11 and len(open_peaks) < 160:
                open_peaks.append(p)
            else:
                closed_peaks.append(p)

        def events_from_peaks(peaks, lane, source_flux, max_events=1600):
            rows = []
            for p in sorted(set(int(v) for v in peaks)):
                if p < 0 or p >= len(source_flux):
                    continue
                t = round(p / fps, 4)
                if t > duration:
                    continue
                velocity = float(np.clip(source_flux[p] * 1.25, 0.25, 1.0))
                rows.append(_drum_event(lane, t, velocity, bpm=bpm_value,
                                        source="htdemucs_6s-drums"))
            if len(rows) > max_events:
                rows.sort(key=lambda item: item["velocity"], reverse=True)
                rows = sorted(rows[:max_events], key=lambda item: item["time"])
            return rows

        lane_events = {
            "kick": events_from_peaks(kick_peaks, "kick", kick_flux),
            "snare": events_from_peaks(snare_peaks, "snare", snare_mix),
            "closed_hat": events_from_peaks(closed_peaks, "closed_hat", high_flux),
            "open_hat": events_from_peaks(open_peaks, "open_hat", high_flux),
            "crash": events_from_peaks(crash_peaks, "crash", high_flux),
        }
        raw_events = []
        for lane in DRUM_LANES:
            raw_events.extend(lane_events[lane])
        raw_events.sort(key=lambda item: (item["time"], DRUM_LANES.index(item["lane"])))
    # The TCN timestamps are already frame-accurate (~10 ms); snapping them to
    # a possibly uncertain external tempo grid moves onsets away from truth.
    # Keep only a tight 15 ms grid snap for TCN hits (legacy flux keeps wider).
    snap_tol = 0.015 if detector == "tcn" else None
    processed, post_report = postprocess_drum_events(
        raw_events, bpm=bpm_value, meter=(4, 4), grid=0.25,
        snap_tolerance_s=snap_tol,
    )
    lane_events = {
        lane: [event for event in processed if event["lane"] == lane]
        for lane in DRUM_LANES
    }
    stems_out = {}
    tail_s = {"kick": 0.28, "snare": 0.24, "closed_hat": 0.12,
              "open_hat": 0.42, "crash": 1.0}
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        try:
            import soundfile as sf
        except Exception:  # pragma: no cover
            sf = None
        for lane in DRUM_LANES:
            audio = _render_drum_lane(x, sr, lane_events[lane], lane, tail_s[lane])
            filename = f"{prefix}_{lane}.wav"
            target = out_path / filename
            if sf is not None:
                sf.write(str(target), audio, sr, subtype="PCM_16")
            else:
                from . import music_synth  # type: ignore
                music_synth.write_wav(target, audio)
            stems_out[lane] = {
                "path": str(target),
                "name": filename,
                "peak": round(float(np.max(np.abs(audio))) if audio.size else 0.0, 5),
            }
    all_events = processed
    return {
        "source": "htdemucs_6s-drums",
        "events": all_events,
        "lanes": lane_events,
        "stems": stems_out,
        "duration": round(duration, 3),
        "kit": drum_kit_metadata(),
        "postprocess": post_report,
        "detector": detector,
    }


# ---------------------------------------------------------------------------
# stem classification / transcription helpers
# ---------------------------------------------------------------------------
def _load_stem_arrays(stems: dict[str, Path] | None, sr: int = 22050) -> dict[str, np.ndarray]:
    """Decode each used stem once into 22.05 kHz mono arrays.

    ``vocals`` is deliberately skipped (the vocal lane comes from SheetSage2
    playback), and downstream stages reuse these arrays instead of reopening
    the WAV paths.
    """
    out: dict[str, np.ndarray] = {}
    for name, path in (stems or {}).items():
        if name not in ("piano", "guitar", "bass", "drums", "other"):
            continue
        try:
            out[name] = hc.decode_audio(path, sr)
        except Exception:
            continue
    return out


def _stem_active(arr: np.ndarray | None) -> bool:
    if arr is None or arr.size == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    # Demucs stems are not peak-normalised; low-level active stems sit around
    # 0.002-0.02 RMS, while near-silent stems are < 0.001 RMS / < 0.01 peak.
    return rms >= 0.0015 and peak >= 0.012


def _window_rms(arr: np.ndarray, sr: int, start: float, end: float) -> float:
    a = max(0, int(round(start * sr)))
    b = min(len(arr), max(a + 1, int(round(end * sr))))
    if b <= a:
        return 0.0
    seg = arr[a:b]
    return float(np.sqrt(np.mean(np.square(seg)))) if seg.size else 0.0


def classify_melody_notes(
    notes: list[dict],
    stem_arrays: dict[str, np.ndarray],
    *,
    sr: int = 22050,
) -> tuple[list[dict], list[dict], dict]:
    """Split recognized Ins melody notes into RH piano vs acoustic guitar."""
    piano = stem_arrays.get("piano")
    guitar = stem_arrays.get("guitar")
    piano_ok = _stem_active(piano)
    guitar_ok = _stem_active(guitar)
    piano_rms = float(np.sqrt(np.mean(np.square(piano)))) if piano_ok else 0.0
    guitar_rms = float(np.sqrt(np.mean(np.square(guitar)))) if guitar_ok else 0.0
    piano_g = max(1e-9, piano_rms)
    guitar_g = max(1e-9, guitar_rms)
    piano_notes, guitar_notes, details = [], [], []
    for raw in notes:
        note = pe.normalize_note(raw)
        if not piano_ok and not guitar_ok:
            inst, conf, evidence = "piano", 0.5, {"piano": 0.0, "guitar": 0.0, "method": "default-piano"}
        elif piano_ok and not guitar_ok:
            inst, conf, evidence = "piano", 1.0, {"piano": 1.0, "guitar": 0.0, "method": "piano-stem-only"}
        elif guitar_ok and not piano_ok:
            inst, conf, evidence = "guitar", 1.0, {"piano": 0.0, "guitar": 1.0, "method": "guitar-stem-only"}
        else:
            start = float(note["start"])
            end = max(start + 0.08, min(start + 1.0, float(note["end"])))
            p_rms = _window_rms(piano, sr, start, end) / max(1e-9, piano_rms)
            g_rms = _window_rms(guitar, sr, start, end) / max(1e-9, guitar_rms)
            p_sal = hc.note_evidence(
                piano, sr, start, note["pitch"], global_rms=piano_g)["salience"]
            g_sal = hc.note_evidence(
                guitar, sr, start, note["pitch"], global_rms=guitar_g)["salience"]
            p_score = 0.55 * p_rms + 0.45 * p_sal
            g_score = 0.55 * g_rms + 0.45 * g_sal
            total = p_score + g_score
            if total <= 1e-9:
                inst, conf = "piano", 0.5
            else:
                if p_score >= g_score:
                    inst = "piano"
                else:
                    inst = "guitar"
                conf = round(max(p_score, g_score) / total, 3)
            evidence = {"piano": round(p_score, 4), "guitar": round(g_score, 4),
                        "method": "stem-energy-salience"}
        annotated = {
            **note,
            "instrument": inst,
            "source": "sheetssage-ins",
            "confidence": float(conf),
            "stem_evidence": evidence,
        }
        details.append({
            "pitch": annotated["pitch"],
            "start": annotated["start"],
            "instrument": inst,
            "confidence": conf,
            "evidence": evidence,
        })
        if inst == "guitar":
            guitar_notes.append(annotated)
        else:
            piano_notes.append(annotated)
    report = {
        "total": len(details),
        "piano_r": len(piano_notes),
        "guitar": len(guitar_notes),
        "piano_stem_active": piano_ok,
        "guitar_stem_active": guitar_ok,
        "method": "stem-energy-salience" if (piano_ok and guitar_ok) else "fallback",
        "details": details[:200],
    }
    return piano_notes, guitar_notes, report


def recognize_guitar_raw_notes(
    stem_arrays: dict[str, np.ndarray] | None,
    guitar_ins: list[dict],
    *,
    bpm: float | None = None,
    duration: float | None = None,
    max_notes: int = 1500,
    basic_pitch_notes: list[dict] | None = None,
) -> list[dict]:
    """Production raw guitar recognition (Basic Pitch primary, comb fallback)."""
    notes = list(basic_pitch_notes or [])
    if not notes:
        notes = _basic_pitch_stem_notes(stem_arrays, "guitar", max_notes=max_notes)
    if notes:
        return _dedupe_notes(notes, onset_tol=0.04, max_notes=max_notes)
    guitar_stem_notes: list[dict] = []
    arr = (stem_arrays or {}).get("guitar")
    if arr is not None and _stem_active(arr):
        try:
            guitar_stem_notes = hc.transcribe_stem(
                arr, instrument="guitar", bpm=bpm, duration=duration,
                max_onsets=1200, max_notes=1200,
            )
        except Exception:
            guitar_stem_notes = []
    return assemble_guitar_raw_notes(
        guitar_ins, guitar_stem_notes, stem_arrays, max_notes=max_notes,
    )


def _dedupe_notes(rows: list[dict], *, onset_tol: float = 0.04, max_notes: int = 900) -> list[dict]:
    rows = sorted(rows, key=lambda n: (float(n.get("start", 0)), int(n.get("pitch", 0))))
    out, seen = [], []
    for row in rows:
        start = round(float(row.get("start", 0)), 2)
        pitch = int(row.get("pitch", 0))
        dup = False
        for s, p in seen[-80:]:
            if abs(s - start) <= onset_tol and p == pitch:
                dup = True
                break
        if dup:
            continue
        seen.append((start, pitch))
        out.append(row)
        if len(out) >= max_notes:
            break
    return out


def assemble_guitar_raw_notes(
    guitar_ins: list[dict],
    guitar_stem_notes: list[dict],
    stem_arrays: dict[str, np.ndarray] | None = None,
    *,
    max_notes: int = 700,
    ins_min_rms: float = 1.0,
) -> list[dict]:
    """Build the production raw guitar recognition set before display thinning.

    * Guitar-stem harmonic-comb notes come first (already ghost-suppressed).
    * SheetSage Ins notes are kept only when the local RMS around the onset in
      the separated guitar stem is meaningful (``ins_min_rms`` x stem RMS);
      this removes hallucinated lead-sheet notes without touching real ones.
    * Notes duplicating an existing stem note (same pitch, onset <= 40 ms) are
      merged/dropped; final list is deduped like the legacy raw lane.
    """
    stem_rows = list(guitar_stem_notes or [])
    rows = sorted(stem_rows, key=lambda n: (
        float(n.get("start", 0.0) or 0.0), int(n.get("pitch", 0) or 0)))
    seen: list[tuple[float, int]] = [
        (float(n.get("start", 0.0) or 0.0), int(n.get("pitch", 0) or 0))
        for n in rows
    ]
    guitar_arr = (stem_arrays or {}).get("guitar")
    for raw in guitar_ins or []:
        try:
            note = pe.normalize_note(raw) if isinstance(raw, dict) else None
        except Exception:
            note = raw if isinstance(raw, dict) else None
        if not isinstance(note, dict):
            continue
        try:
            start = float(note.get("start", 0.0) or 0.0)
            pitch = int(round(float(note.get("pitch", 0) or 0)))
        except (TypeError, ValueError):
            continue
        if guitar_arr is not None and ins_min_rms > 0.0:
            try:
                ev = hc.note_evidence(guitar_arr, 22050, start, pitch)
            except Exception:
                ev = {}
            if float(ev.get("rms", 0.0) or 0.0) < float(ins_min_rms):
                continue
        if any(abs(start - s) <= 0.04 and pitch == p for s, p in seen):
            continue
        seen.append((start, pitch))
        rows.append(note)
    return _dedupe_notes(rows, onset_tol=0.04, max_notes=max_notes)


def _note_velocity(raw, default: float = 0.75) -> float:
    value = raw.get("velocity", default if default <= 1.0 else 70)
    try:
        num = float(value)
    except (TypeError, ValueError):
        return round(default if default <= 1.0 else default / 127.0, 3)
    if not math.isfinite(num):
        return round(default if default <= 1.0 else default / 127.0, 3)
    if 0.0 < num <= 1.0:
        return round(max(0.02, min(1.0, num)), 3)
    return round(max(0.02, min(1.0, num / 127.0)), 3)


def _normalize_lane_notes(notes: list[dict], *, instrument: str, tuning: list[int] | None = None) -> list[dict]:
    rows = []
    for raw in notes:
        try:
            pitch = int(round(float(raw.get("pitch", 60))))
        except (TypeError, ValueError):
            continue
        if pitch < 0 or pitch > 127:
            continue
        try:
            start = float(raw.get("start", raw.get("time", 0.0)))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start):
            continue
        if "end" in raw:
            try:
                end = float(raw["end"])
            except (TypeError, ValueError):
                end = start + 0.25
        else:
            try:
                end = start + float(raw.get("duration", 0.25))
            except (TypeError, ValueError):
                end = start + 0.25
        if not math.isfinite(end) or end <= start:
            end = start + 0.05
        source = raw.get("source")
        if not source:
            if instrument == "vocal":
                source = "sheetssage-vocal"
            elif instrument in ("piano", "guitar", "bass"):
                source = "sheetssage-ins"
            else:
                source = instrument
        row = {
            "pitch": pitch,
            "start": round(max(0.0, start), 4),
            "end": round(max(start + 0.04, end), 4),
            "duration": round(max(0.04, end - start), 4),
            "velocity": _note_velocity(raw),
            "instrument": instrument,
            "source": source,
        }
        for key in ("confidence", "string", "fret", "stem_evidence", "rank"):
            if key in raw and raw[key] is not None:
                row[key] = raw[key]
        rows.append(row)
    if tuning is not None and rows:
        rows = hc.map_tab_notes(rows, tuning)
    rows.sort(key=lambda r: (r["start"], r["pitch"]))
    return rows


_GUITAR_SOURCE_PRIORITY = {"guitar-stem": 3, "sheetssage-ins": 2}


def _guitar_note_score(row: dict) -> tuple:
    source = str(row.get("source") or "").strip().lower()
    try:
        confidence = float(row.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    try:
        duration = float(row.get("duration", 0.0) or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return (
        0.35 if source == "sheetssage-ins" else 0.0,
        0.30 * max(0.0, min(1.0, confidence)),
        0.25 * _note_velocity(row),
        0.10 * max(0.0, min(1.0, duration)),
    )


def clean_guitar_lane(
    notes: list[dict],
    *,
    stems_available: bool = False,
    onset_tol: float = 0.075,
    repeat_tol: float = 0.33,
    octave_tol: float = 0.22,
    cluster_tol: float = 0.055,
    bar_seconds: float | None = None,
    max_notes_per_bar: int = 4,
    min_onset_gap: float = 0.24,
    max_notes_per_onset: int = 1,
) -> list[dict]:
    """Turn raw guitar detections into a sparse, playable TAB "main notes" lane.

    * Drop generated chord arpeggios when real notes/stems exist.
    * Merge close repeats of the same pitch (plucked strings sustain -- one
      held note instead of many duplicate attacks).
    * Suppress octave/harmonic duplicates and same-onset chord clusters.
    * Keep at most a few principal notes per bar, preferring melody, stronger
      confidence/velocity and longer sustains.
    """
    rows = [dict(row) for row in (notes or []) if isinstance(row, dict)]
    if not rows:
        return []
    recognized = [
        row for row in rows
        if str(row.get("source") or "").strip().lower() != "generated-chords"
    ]
    if recognized:
        source_rows = recognized
    elif stems_available:
        return []
    else:
        source_rows = rows
    source_rows.sort(key=lambda r: (
        float(r.get("start", 0.0) or 0.0),
        int(r.get("pitch", 0) or 0),
    ))

    def _end_of(row: dict) -> float:
        start = float(row.get("start", 0.0) or 0.0)
        try:
            end = float(row.get("end", start + float(row.get("duration", 0.0) or 0.0)) or 0.0)
        except (TypeError, ValueError):
            end = start
        return max(start + 0.04, end)

    # 1) Same-pitch duplicates / fast repeats -> one sustained note.
    merged: list[dict] = []
    for row in source_rows:
        try:
            start = float(row.get("start", 0.0) or 0.0)
            pitch = int(round(float(row.get("pitch", 0) or 0)))
        except (TypeError, ValueError):
            continue
        matched = None
        for other in reversed(merged[-160:]):
            if int(round(float(other.get("pitch", 0) or 0))) != pitch:
                continue
            if abs(float(other.get("start", 0.0) or 0.0) - start) <= repeat_tol:
                matched = other
                break
        if matched is not None:
            end = max(_end_of(matched), _end_of(row))
            start_keep = float(matched.get("start", 0.0) or 0.0)
            matched["end"] = round(end, 4)
            matched["duration"] = round(max(0.04, end - start_keep), 4)
            if _guitar_note_score(row) > _guitar_note_score(matched):
                for key in ("source", "confidence", "velocity",
                            "instrument", "string", "fret"):
                    if row.get(key) is not None and key not in (
                            "string", "fret"):
                        matched[key] = row[key]
            continue
        merged.append(row)

    # 2) Octave / harmonic duplicates (the comb tracker often reports the
    #    second harmonic as an extra note an octave above the string).
    def _pref(row: dict) -> tuple:
        source = str(row.get("source") or "").strip().lower()
        return (
            1 if source == "sheetssage-ins" else 0,
            _note_velocity(row),
            -int(round(float(row.get("pitch", 0) or 0))),
        )

    no_octaves: list[dict] = []
    for row in merged:
        try:
            start = float(row.get("start", 0.0) or 0.0)
            pitch = int(round(float(row.get("pitch", 0) or 0)))
        except (TypeError, ValueError):
            continue
        replaced = False
        skip = False
        for idx in range(len(no_octaves) - 1, max(-1, len(no_octaves) - 60), -1):
            other = no_octaves[idx]
            other_start = float(other.get("start", 0.0) or 0.0)
            if start - other_start > octave_tol:
                break
            other_pitch = int(round(float(other.get("pitch", 0) or 0)))
            if other_pitch != pitch and abs(other_pitch - pitch) % 12 == 0:
                if _pref(row) > _pref(other):
                    no_octaves[idx] = row
                    replaced = True
                skip = True
                break
        if skip:
            continue
        no_octaves.append(row)

    # 3) Same-onset clusters -> up to max_notes_per_onset principal notes.
    max_per_onset = max(1, int(max_notes_per_onset or 1))
    clustered: list[dict] = []
    for row in no_octaves:
        start = float(row.get("start", 0.0) or 0.0)
        # find the most recent cluster whose first onset is within tolerance
        group = None
        for g in reversed(clustered[-max_per_onset * 4:]):
            if abs(start - float(g[0].get("start", 0.0) or 0.0)) <= cluster_tol:
                group = g
                break
        if group is not None:
            group.append(row)
            group.sort(key=_guitar_note_score, reverse=True)
            del group[max_per_onset:]
            continue
        clustered.append([row])
    flat_clusters = [row for group in clustered for row in group]

    # 4) Sparse main notes: cap notes per bar with a minimum onset gap.
    try:
        bar_len = float(bar_seconds) if bar_seconds is not None else 0.0
    except (TypeError, ValueError):
        bar_len = 0.0
    if bar_len > 0.05 and max_notes_per_bar > 0:
        by_bar: dict[int, list[dict]] = {}
        for row in flat_clusters:
            start = float(row.get("start", 0.0) or 0.0)
            by_bar.setdefault(int(start // bar_len), []).append(row)
        thinned: list[dict] = []
        for bar_rows in by_bar.values():
            if max_per_onset > 1:
                # Group chord attacks (within 40 ms) and pick the strongest
                # onset groups while keeping a minimum spacing between groups.
                groups: list[dict] = []
                for row in sorted(bar_rows, key=lambda r: float(r.get("start", 0.0) or 0.0)):
                    start = float(row.get("start", 0.0) or 0.0)
                    if groups and start - groups[-1]["start"] <= 0.04:
                        groups[-1]["rows"].append(row)
                    else:
                        groups.append({"start": start, "rows": [row]})
                for grp in groups:
                    grp["rows"].sort(key=_guitar_note_score, reverse=True)
                    grp["score"] = _guitar_note_score(grp["rows"][0])
                groups.sort(key=lambda g: g["score"], reverse=True)
                picked_groups: list[dict] = []
                for grp in groups:
                    if any(abs(grp["start"] - pg["start"]) < min_onset_gap
                           for pg in picked_groups):
                        continue
                    picked_groups.append(grp)
                candidates = [r for grp in picked_groups for r in grp["rows"]]
                candidates.sort(key=_guitar_note_score, reverse=True)
                thinned.extend(candidates[:max_notes_per_bar])
            else:
                ranked = sorted(
                    bar_rows,
                    key=lambda r: (
                        -_guitar_note_score(r)[0], -_guitar_note_score(r)[1],
                        -_guitar_note_score(r)[2], -_guitar_note_score(r)[3],
                        float(r.get("start", 0.0) or 0.0),
                    ),
                )
                picked: list[dict] = []
                for row in ranked:
                    start = float(row.get("start", 0.0) or 0.0)
                    if any(abs(start - float(p.get("start", 0.0) or 0.0)) <
                           min_onset_gap for p in picked):
                        continue
                    picked.append(row)
                    if len(picked) >= max_notes_per_bar:
                        break
                thinned.extend(picked)
        flat_clusters = thinned

    flat_clusters.sort(key=lambda r: (float(r.get("start", 0.0) or 0.0),
                                      int(round(float(r.get("pitch", 0) or 0)))))
    return flat_clusters


# ---------------------------------------------------------------------------
# harmony chords (SheetSage chord.lab -> project timed harmony layer)
# ---------------------------------------------------------------------------
_CHORD_QUALITY_NAMES = {
    "maj": "", "major": "", "min": "m", "minor": "m", "m": "m",
    "maj7": "maj7", "min7": "m7", "m7": "m7", "dom7": "7", "7": "7",
    "dim": "dim", "dim7": "dim7", "aug": "aug", "sus2": "sus2", "sus4": "sus4",
    "min6": "m6", "maj6": "6", "6": "6", "min9": "m9", "maj9": "maj9", "9": "9",
    "hdim7": "m7b5", "m7b5": "m7b5",
}


def chord_display_name(label: str) -> str:
    """Convert a MIR-style label (``C:maj`` / ``A:min``) to UI notation."""
    text = str(label or "").strip()
    if not text or text.upper() in ("N", "X", "?"):
        return ""
    head = text.split("/", 1)[0]
    if ":" not in head:
        return text
    root, quality = head.split(":", 1)
    suffix = _CHORD_QUALITY_NAMES.get(quality.strip().lower(), quality.strip())
    return f"{root.strip()}{suffix}"


def load_chord_segments(
    session_dir: Path | str,
    *,
    tempo: float,
    meter=(4, 4),
    duration: float | None = None,
) -> list[dict]:
    """Read SheetSage's recognized ``chord.lab`` into timed harmony segments."""
    if isinstance(meter, str):
        pair = [int(x) for x in re.findall(r"\d+", meter)[:2]]
        meter = pair if len(pair) == 2 else None
    if not isinstance(meter, (list, tuple)) or len(meter) != 2:
        raise ValueError(f"meter must be [numerator, denominator] or 'n/d': {meter!r}")
    meter_num, meter_den = int(meter[0]), int(meter[1])
    beats_per_bar = max(1.0, meter_num * 4.0 / meter_den)
    try:
        tempo_value = float(tempo)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid tempo: {tempo!r}") from exc
    if not math.isfinite(tempo_value) or tempo_value < 20 or tempo_value > 300:
        raise ValueError(f"tempo out of range: {tempo!r}")
    rows = pe.load_chords_with_labels(Path(session_dir))
    out: list[dict] = []
    for index, row in enumerate(rows):
        try:
            start, end, label, _root, _intervals = row
            start_s, end_s = max(0.0, float(start)), float(end)
        except (TypeError, ValueError):
            continue
        if duration is not None:
            end_s = min(end_s, float(duration))
        if end_s <= start_s + 1e-3:
            continue
        name = chord_display_name(label)
        if not name:
            continue
        beat = start_s * tempo_value / 60.0
        end_beat = end_s * tempo_value / 60.0
        out.append({
            "id": f"ss_chord_{index}",
            "name": name,
            "label": str(label),
            "start": round(start_s, 4),
            "end": round(end_s, 4),
            "beat": round(beat, 4),
            "endBeat": round(end_beat, 4),
            "bar": int(math.floor(beat / beats_per_bar)) + 1,
            "beatInBar": round(beat % beats_per_bar, 2),
            "confidence": 0.9,
            "source": "veloxvoice",
            "instrument": "mix",
        })
    return out


# ---------------------------------------------------------------------------
# staff ABC + artifacts
# ---------------------------------------------------------------------------
_STAFF_VOICES = [
    ("Vocal", "Vocal", "treble", "Vocal", "Vocal"),
    ("RH", "RH", "treble", "RH", "R.H."),
    ("Guitar", "RH", "treble", "Guitar", "Gtr."),
    ("Electronic", "RH", "treble", "Electronic", "Synth"),
    ("LH", "LH", "bass", "LH", "L.H."),
    ("Bass", "Bass", "bass", "Bass", "Bass"),
]
_SLOT_FOR_VOICE = {"Vocal": "Vocal", "RH": "RH", "Guitar": "RH",
                   "Electronic": "RH", "LH": "LH", "Bass": "Bass"}


def build_studio_staff_abc(
    part_notes: dict[str, list[dict]],
    context: dict,
    duration: float,
    *,
    title: str = "Studio",
    measure_bounds=None,
):
    """Build a multi-voice ABC staff (Vocal/RH/Guitar/LH/Bass).

    Reuses ``piano_engine.build_staff_abc`` per voice for measure-aware
    quantization/ties and relabels the Guitar voice (piano_engine only knows
    Vocal/RH/LH/Bass, which we must keep intact).
    """
    ctx = _validate_context(context)
    headers, bodies, parts, measures, n_bars = [], [], [], [], 0
    for label, slot, clef, name, snm in _STAFF_VOICES:
        notes = part_notes.get(label) or []
        if not notes:
            continue
        abc, meta = pe.build_staff_abc(
            {slot: notes}, ctx, duration, title=title, measure_bounds=measure_bounds,
        )
        lines = abc.splitlines()
        voice_header = next((line for line in lines if line.startswith("V: ") and "clef=" in line), "")
        if not voice_header:
            continue
        voice_header = voice_header.replace(f"V: {slot} ", f"V: {label} ", 1)
        voice_header = re.sub(r'name="[^"]*"', f'name="{name}"', voice_header)
        voice_header = re.sub(r'snm="[^"]*"', f'snm="{snm}"', voice_header)
        headers.append(voice_header)
        k_index = next((i for i, line in enumerate(lines) if line.startswith("K:")), -1)
        body_lines = lines[k_index + 1:] if k_index >= 0 else lines
        if body_lines and body_lines[0].startswith("V:"):
            body_lines = [f"V: {label}"] + body_lines[1:]
        bodies.extend(body_lines)
        if not measures:
            measures = meta.get("measures") or []
        if not n_bars:
            n_bars = int(meta.get("bars") or 0)
        part_meta = next((p for p in (meta.get("parts") or []) if p.get("name") == slot), None)
        if part_meta:
            events = [{**ev, "voice": label} for ev in (part_meta.get("events") or [])]
            parts.append({"name": label, "clef": clef, "snm": snm, "events": events})
    abc = "\n".join([
        "X:1",
        f"T:{title}",
        f"M:{ctx['meter']}",
        "L:1/16",
        f"Q:{ctx['q_num']}/{ctx['q_den']}={int(round(ctx['tempo']))}",
        *headers,
        f"K:{ctx['key']}",
        *bodies,
    ]) + "\n"
    out_meta = {
        "version": 7,
        "engine": "studio_engine",
        "duration": round(float(duration), 4),
        "tempo": int(round(ctx["tempo"])),
        "meter": ctx["meter"],
        "key": ctx["key"],
        "bars": n_bars or max(1, int(math.ceil(float(duration) / max(0.1, ctx["bar_seconds"])))),
        "bar_seconds": round(float(ctx["bar_seconds"]), 6),
        "measures": measures,
        "parts": parts,
    }
    return abc, out_meta


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _session_audio_path(session_dir: Path) -> Path:
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        raise ValueError(f"session directory missing: {session_dir}")
    for path in sorted(session_dir.iterdir()):
        if pe.is_original_audio(path):
            return path
    raise ValueError(f"no original audio in session: {session_dir}")


def _load_session(session_dir: Path):
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        raise ValueError(f"session directory missing: {session_dir}")
    playback_path = session_dir / "playback.json"
    if not playback_path.is_file():
        raise ValueError(f"SheetSage playback.json missing in {session_dir}")
    playback = json.loads(playback_path.read_text(encoding="utf-8"))
    context = _validate_context(pe.score_context(session_dir))
    duration = float(playback.get("duration") or pe.session_duration(session_dir))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid session duration: {duration!r}")
    chords = validate_chords(pe.load_chords(session_dir))
    vocal = pe._playback_notes(playback, "vocal")
    ins = pe._playback_notes(playback, "ins")
    return session_dir, playback, context, duration, chords, vocal, ins


def _source_report(lanes: dict[str, list[dict]], drums_source: str) -> dict:
    report = {}
    for lane in ("vocal", "piano_r", "piano_l", "guitar", "electronic", "bass"):
        rows = lanes.get(lane) or []
        srcs = sorted({str(r.get("source") or "unknown") for r in rows})
        report[lane] = {"count": len(rows), "sources": srcs}
    report["drum"] = {"source": drums_source}
    return report


def build_studio_bundle(
    session_dir: Path | str,
    audio_path: Path | str | None = None,
    *,
    run_stems: bool = True,
    force_stems: bool = False,
    stems_model: str = "htdemucs_6s",
    device: str = "auto",
    stem_paths: dict[str, Path] | None = None,
    audio_source=None,
) -> dict:
    """Build the full studio bundle: RH/Guitar/LH/Bass staff + drums."""
    started = time.monotonic()
    session_dir, playback, context, duration, chords, vocal, ins = _load_session(Path(session_dir))
    audio = Path(audio_path) if audio_path else _session_audio_path(session_dir)
    if not audio.is_file():
        raise ValueError(f"audio file missing: {audio}")
    if audio_source is None:
        audio_source = AudioSource(audio)
    stems: dict[str, Path] = dict(stem_paths or {})
    stems_meta: dict = {}
    stems_error: str | None = None
    if not stems and run_stems:
        stems, stems_meta, stems_error = ensure_stems(
            audio, session_dir, model=stems_model, force=force_stems, device=device,
            audio_source=audio_source,
        )
    stem_arrays = _load_stem_arrays(stems)
    stems_ok = bool(stems) and stems_error is None
    piano_active = _stem_active(stem_arrays.get("piano"))
    guitar_active = _stem_active(stem_arrays.get("guitar"))
    with_rh = bool(vocal)
    gen_rh, gen_lh, gen_guitar, gen_bass, gen_drum = generate_accompaniment(
        chords, duration, context, with_rh=with_rh,
    )
    stage_seconds: dict[str, float] = {}
    t_stage = time.monotonic()
    piano_ins, guitar_ins, classification = classify_melody_notes(ins, stem_arrays)
    stage_seconds["classification"] = round(time.monotonic() - t_stage, 3)
    bpm = float(context["tempo"])
    bp_notes, bp_timings = (
        _run_basic_pitch_lanes(stem_arrays) if stems_ok else ({}, {})
    )

    # RH piano: when stems are available and the piano stem is active, use the
    # Basic Pitch polyphonic model (ONNX, ~200 ms/clip CPU) instead of the
    # SheetSage lead-sheet melody.  ByteDance CRNN remains as fallback when the
    # Basic Pitch model is unavailable; generated RH accompaniment stays UI-only.
    piano_bt_notes: list[dict] = []
    piano_stem = stems.get("piano")
    t_stage = time.monotonic()
    bp_piano_notes = list(bp_notes.get("piano") or [])
    if bp_piano_notes:
        piano_recognized = bp_piano_notes
        stage_seconds["piano"] = round(float(bp_timings.get("piano") or 0.0), 3)
    else:
        if stems_ok and piano_stem and piano_active:
            try:
                for note in pe.transcribe_a(
                    str(piano_stem), audio=stem_arrays.get("piano"),
                    sample_rate=22050,
                ):
                    try:
                        raw_vel = float(note.get("velocity", 0) or 0)
                    except (TypeError, ValueError):
                        raw_vel = 0.0
                    if raw_vel < 50.0:
                        continue
                    piano_bt_notes.append({
                        **note,
                        "instrument": "piano",
                        "source": "piano-bytedance",
                    })
            except Exception:
                piano_bt_notes = []
        stage_seconds["piano"] = round(time.monotonic() - t_stage, 3)
        piano_recognized = piano_bt_notes if piano_bt_notes else piano_ins
    piano_rh_raw = sorted(
        [*piano_recognized, *gen_rh],
        key=lambda n: (float(n.get("start", 0)), int(n.get("pitch", 0))),
    )

    # Guitar: Basic Pitch on the separated guitar stem is the primary raw
    # recognizer; deterministic harmonic-comb + SheetSage-Ins assembly remains
    # as the fallback when the model is unavailable.
    guitar_stem_notes: list[dict] = []
    guitar_stem = stems.get("guitar")
    t_stage = time.monotonic()
    bp_guitar_notes = list(bp_notes.get("guitar") or [])
    # When separated stems succeeded they are authoritative: do not invent
    # guitar / bass / LH / drum parts for instruments that are silent in the
    # actual recording.  In particular, never layer the generated chord
    # arpeggio onto recognized guitar notes -- it duplicated the LH rhythm and
    # put low bass-register fret numbers into the guitar TAB row.
    if stems_ok:
        if bp_guitar_notes:
            guitar_raw = recognize_guitar_raw_notes(
                stem_arrays, guitar_ins, bpm=bpm, duration=duration,
                max_notes=4000, basic_pitch_notes=bp_guitar_notes,
            )
            stage_seconds["guitar"] = round(float(bp_timings.get("guitar") or 0.0), 3)
        else:
            if guitar_stem and _stem_active(stem_arrays.get("guitar")):
                try:
                    guitar_stem_notes = hc.transcribe_stem(
                        stem_arrays["guitar"], instrument="guitar", bpm=bpm,
                        duration=duration, max_onsets=1200, max_notes=1200,
                    )
                except Exception:
                    guitar_stem_notes = []
            guitar_raw = assemble_guitar_raw_notes(
                guitar_ins, guitar_stem_notes, stem_arrays, max_notes=4000,
            )
            stage_seconds["guitar"] = round(time.monotonic() - t_stage, 3)
    else:
        guitar_raw = _dedupe_notes(
            [*guitar_ins, *guitar_stem_notes, *gen_guitar],
            max_notes=700,
        )
        stage_seconds["guitar"] = round(time.monotonic() - t_stage, 3)

    # LH piano: generated LH accompaniment when piano/accompaniment is present.
    if not stems_ok:
        lh_notes = list(gen_lh)
    elif piano_active or piano_ins:
        lh_notes = list(gen_lh)
    else:
        lh_notes = []

    # Bass: real bass stem if active.  If stems succeeded but the bass stem is
    # silent, keep bass empty; generated root/fifth only when stems are missing.
    bass_notes: list[dict] = []
    bass_source = "generated-chords" if not stems_ok else "bass-stem-silent"
    bass_stem = stems.get("bass")
    t_stage = time.monotonic()
    bp_bass_notes = list(bp_notes.get("bass") or [])
    if bp_bass_notes:
        bass_notes = bp_bass_notes
        bass_source = "bass-basic-pitch"
        stage_seconds["bass"] = round(float(bp_timings.get("bass") or 0.0), 3)
    else:
        if bass_stem and _stem_active(stem_arrays.get("bass")):
            try:
                bass_notes = hc.transcribe_stem(
                    stem_arrays["bass"], instrument="bass", bpm=bpm,
                    duration=duration, max_onsets=900, max_notes=1500,
                )
                if bass_notes:
                    bass_source = "bass-stem"
            except Exception:
                bass_notes = []
        if not bass_notes and not stems_ok:
            bass_notes = list(gen_bass)
            bass_source = "generated-chords"
        if not bass_notes and stems_ok:
            bass_source = "bass-stem-silent"
        stage_seconds["bass"] = round(time.monotonic() - t_stage, 3)

    # Electronic / synth layer: Demucs puts synths, pads and other electric
    # keys in the residual ``other`` stem.  Keep it as a separate named lane
    # with its own clef/symbol when it carries signal.
    electronic_notes: list[dict] = []
    other_stem = stems.get("other")
    t_stage = time.monotonic()
    if other_stem and _stem_active(stem_arrays.get("other")):
        try:
            electronic_notes = hc.transcribe_stem(
                stem_arrays["other"], instrument="electronic", bpm=bpm,
                duration=duration, max_onsets=700, max_notes=500,
            )
            for row in electronic_notes:
                row["source"] = "other-stem"
        except Exception:
            electronic_notes = []
    stage_seconds["electronic"] = round(time.monotonic() - t_stage, 3)

    # Drums: separated drums.wav when active; if stems succeeded but the drum
    # stem is silent, keep drums empty (no fabricated groove).  Generated
    # chord-groove is only a fallback when stem separation is unavailable.
    drum_result = None
    drum_stem = stems.get("drums")
    t_stage = time.monotonic()
    if drum_stem and _stem_active(stem_arrays.get("drums")):
        try:
            drum_result = transcribe_drum_stem(
                stem_arrays["drums"], out_dir=session_dir, prefix="studio_drum",
                bpm=bpm, duration=duration,
            )
        except Exception:
            drum_result = None
    if not drum_result or not (drum_result.get("events") or []):
        if stems_ok:
            drum_result = {
                "source": "htdemucs_6s-drums-silent",
                "events": [],
                "lanes": {lane: [] for lane in DRUM_LANES},
                "stems": {},
                "duration": round(duration, 3),
                "kit": drum_kit_metadata(),
                "postprocess": None,
            }
        else:
            drum_events = list(gen_drum)
            drum_result = {
                "source": "generated-chord-groove",
                "events": drum_events,
                "lanes": {lane: [e for e in drum_events if e["lane"] == lane] for lane in DRUM_LANES},
                "stems": {},
                "duration": round(duration, 3),
                "kit": drum_kit_metadata(),
                "postprocess": None,
            }
    stage_seconds["drums"] = round(time.monotonic() - t_stage, 3)

    t_stage = time.monotonic()
    guitar_raw_norm = _normalize_lane_notes(
        guitar_raw, instrument="guitar", tuning=hc.GUITAR_TUNING)
    guitar_recognized = [
        row for row in guitar_raw_norm
        if str(row.get("source") or "").strip().lower() != "generated-chords"
    ] or guitar_raw_norm
    guitar_display = clean_guitar_lane(
        [dict(row) for row in guitar_recognized],
        stems_available=stems_ok,
        bar_seconds=float(context["bar_seconds"]),
        repeat_tol=0.06,
        octave_tol=0.04,
        cluster_tol=0.0,
        max_notes_per_bar=7,
        min_onset_gap=0.10,
        max_notes_per_onset=2,
    )
    lanes_out = {
        "vocal": _normalize_lane_notes(vocal, instrument="vocal"),
        "piano_r": _normalize_lane_notes(piano_rh_raw, instrument="piano"),
        "piano_l": _normalize_lane_notes(lh_notes, instrument="piano"),
        "guitar": guitar_display,
        "guitar_raw": guitar_recognized,
        "electronic": _normalize_lane_notes(electronic_notes, instrument="electronic"),
        "bass": _normalize_lane_notes(bass_notes, instrument="bass", tuning=hc.BASS_TUNING),
    }
    stage_seconds["lanes"] = round(time.monotonic() - t_stage, 3)
    drums_out = {
        "source": drum_result.get("source"),
        "kit": drum_result.get("kit") or drum_kit_metadata(),
        "lanes": drum_result.get("lanes") or {},
        "events": drum_result.get("events") or [],
        "stems": drum_result.get("stems") or {},
        "duration": drum_result.get("duration", round(duration, 3)),
        "postprocess": drum_result.get("postprocess"),
    }
    sources = _source_report(lanes_out, drums_out["source"])
    sources["bass"]["source"] = bass_source
    sources["classification"] = {
        k: v for k, v in classification.items() if k != "details"
    }

    chords_out = load_chord_segments(
        session_dir, tempo=bpm, meter=context["meter"], duration=duration,
    )
    sources["harmony"] = {"count": len(chords_out), "source": "veloxvoice"}
    bars_count = len(playback.get("measures") or []) or max(
        4, int(math.ceil(duration * bpm / 60.0 / max(1.0, (int(context["meter"].split("/")[0]) * 4.0
                                                           / int(context["meter"].split("/")[1])))))
    )
    title = "Studio - Piano / Guitar / Bass / Drum"
    t_stage = time.monotonic()
    abc, meta = build_studio_staff_abc(
        {
            "Vocal": lanes_out["vocal"],
            "RH": lanes_out["piano_r"],
            "Guitar": lanes_out["guitar"],
            "Electronic": lanes_out["electronic"],
            "LH": lanes_out["piano_l"],
            "Bass": lanes_out["bass"],
        },
        context, duration, title=title, measure_bounds=pe.load_measure_bounds(session_dir),
    )
    stage_seconds["staff"] = round(time.monotonic() - t_stage, 3)
    stage_seconds["total"] = round(time.monotonic() - started, 3)
    meta.update({
        "title": title,
        "engine": "studio",
        "drums": {
            "source": drums_out["source"],
            "kit": drums_out["kit"],
            "events": len(drums_out["events"]),
            "stems": {lane: info.get("name") for lane, info in drums_out["stems"].items()},
        },
        "sources": sources,
        "stems": {**stems_meta, "error": stems_error},
        "classification": classification,
        "stage_seconds": stage_seconds,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    tracks = {
        "version": 1,
        "engine": "studio",
        "bpm": bpm,
        "meter": context["meter"],
        "key": context["key"],
        "bars": bars_count,
        "duration": round(duration, 3),
        "context": context,
        "lanes": lanes_out,
        "drums": drums_out,
        "chords": chords_out,
        "sources": sources,
        "classification": classification,
        "stems": {**stems_meta, "error": stems_error},
        "stage_seconds": stage_seconds,
        "elapsed_seconds": meta["elapsed_seconds"],
    }
    _write_json(session_dir / "studio_tracks.json", tracks)
    _write_json(session_dir / "studio_drums.json", drums_out)
    (session_dir / "studio_staff.abc").write_text(abc, encoding="utf-8")
    _write_json(session_dir / "studio_staff_events.json", meta)
    try:
        studio_midi.ensure_studio_midis(
            session_dir, tracks=tracks, lanes=lanes_out, drums=drums_out,
            force=True)
    except Exception as exc:  # noqa: BLE001 — MIDI export must not break staff
        print(f"[studio] MIDI export failed: {type(exc).__name__}: {exc}")
    return {
        "abc": abc,
        "meta": meta,
        "tracks": tracks,
        "drums": drums_out,
        "sources": sources,
        "classification": classification,
        "stems": {**stems_meta, "error": stems_error},
        "context": context,
        "duration": duration,
        "chords": chords_out,
        "bars": bars_count,
    }


# ---------------------------------------------------------------------------
# guitar engine
# ---------------------------------------------------------------------------
def build_guitar_bundle(
    session_dir: Path | str,
    audio_path: Path | str | None = None,
    *,
    run_stems: bool = False,
    audio_source=None,
) -> dict:
    """Guitar-focused engine: SheetSage Ins melody -> guitar + chord tab."""
    started = time.monotonic()
    session_dir, playback, context, duration, chords, vocal, ins = _load_session(Path(session_dir))
    audio = Path(audio_path) if audio_path else _session_audio_path(session_dir)
    stems: dict[str, Path] = {}
    if run_stems:
        stems, _meta, _err = ensure_stems(
            audio, session_dir, model="htdemucs_6s", audio_source=audio_source)
    else:
        # Reuse an existing htdemucs_6s cache without paying for separation
        # again; this lets the Guitar engine enrich SheetSage melody with the
        # optimized harmonic-comb guitar-stem tracker when stems are present.
        cached = session_dir / "stems" / "htdemucs_6s"
        if cached.is_dir():
            for stem_name in ("guitar", "bass", "piano", "vocals", "other"):
                stem_path = cached / f"{stem_name}.wav"
                if stem_path.is_file():
                    stems[stem_name] = stem_path
    gen_rh, gen_lh, gen_guitar, gen_bass, gen_drum = generate_accompaniment(
        chords, duration, context, with_rh=False,
    )
    guitar_ins = [
        {**pe.normalize_note(n), "instrument": "guitar", "source": "sheetssage-ins",
         "confidence": 0.8}
        for n in ins
    ]
    guitar_stem_notes: list[dict] = []
    if stems.get("guitar") and Path(stems["guitar"]).is_file():
        try:
            arr = hc.decode_audio(stems["guitar"])
            if _stem_active(arr):
                guitar_stem_notes = _basic_pitch_stem_notes(
                    {"guitar": arr}, "guitar", max_notes=1200,
                )
                if not guitar_stem_notes:
                    guitar_stem_notes = hc.transcribe_stem(
                        arr, instrument="guitar", bpm=float(context["tempo"]),
                        duration=duration, max_onsets=700, max_notes=450,
                    )
        except Exception:
            guitar_stem_notes = []
    if guitar_stem_notes and str(guitar_stem_notes[0].get("source") or "").endswith("basic-pitch"):
        guitar_raw = _dedupe_notes(guitar_stem_notes, onset_tol=0.04, max_notes=4000)
    else:
        guitar_raw = _dedupe_notes([*guitar_ins, *guitar_stem_notes, *gen_guitar], max_notes=700)
    guitar_lane = _normalize_lane_notes(guitar_raw, instrument="guitar", tuning=hc.GUITAR_TUNING)
    vocal_lane = _normalize_lane_notes(vocal, instrument="vocal")
    title = "Guitar - Acoustic / Tab"
    abc, meta = build_studio_staff_abc(
        {"Vocal": vocal_lane, "Guitar": guitar_lane},
        context, duration, title=title, measure_bounds=pe.load_measure_bounds(session_dir),
    )
    meta.update({
        "title": title,
        "engine": "guitar",
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    chord_segments = load_chord_segments(
        session_dir, tempo=float(context["tempo"]), meter=context["meter"], duration=duration,
    )
    tab = {
        "version": 1,
        "engine": "guitar",
        "tuning": hc.GUITAR_TUNING,
        "stringNames": ["e", "B", "G", "D", "A", "E"],
        "bpm": float(context["tempo"]),
        "meter": context["meter"],
        "key": context["key"],
        "duration": round(duration, 3),
        "notes": guitar_lane,
        "chords": chord_segments,
        "sources": {"guitar": sorted({n.get("source") for n in guitar_lane})},
    }
    _write_json(session_dir / "guitar_tab.json", tab)
    (session_dir / "guitar_staff.abc").write_text(abc, encoding="utf-8")
    _write_json(session_dir / "guitar_events.json", meta)
    return {
        "abc": abc,
        "meta": meta,
        "tracks": {"lanes": {"vocal": vocal_lane, "guitar": guitar_lane}},
        "tab": tab,
        "elapsed_seconds": meta["elapsed_seconds"],
    }


# ---------------------------------------------------------------------------
# ByteDance piano engine (piano_bytedance)
# ---------------------------------------------------------------------------
def _match_notes(a_notes: list[dict], b_notes: list[dict], *, onset_tol: float = 0.09):
    matched_a, matched_b = set(), set()
    pairs = []
    for i, a in enumerate(a_notes):
        best_j, best_delta = None, None
        for j, b in enumerate(b_notes):
            if j in matched_b:
                continue
            delta = abs(float(a["start"]) - float(b["start"]))
            if delta <= onset_tol and int(a["pitch"]) == int(b["pitch"]):
                if best_delta is None or delta < best_delta:
                    best_j, best_delta = j, delta
        if best_j is not None:
            matched_a.add(i)
            matched_b.add(best_j)
            pairs.append((i, best_j))
    return pairs, matched_a, matched_b


def finish_piano_bytedance(
    session_dir: Path | str,
    bytedance_notes: list[dict],
    *,
    audio_path: Path | str | None = None,
    audio_source=None,
) -> dict:
    """Compare ByteDance CRNN transcription with SheetSage melody.

    ``bytedance_notes`` must come from the ByteDance note+pedal CRNN that was
    run *before* this validation step (engine=piano_bytedance runs it first).
    Disagreements are adjudicated with harmonic-comb evidence on the audio.
    """
    if not isinstance(bytedance_notes, list):
        raise ValueError("bytedance_notes must be a list")
    session_dir, playback, context, duration, chords, vocal, ins = _load_session(Path(session_dir))
    audio = Path(audio_path) if audio_path else _session_audio_path(session_dir)
    if not audio.is_file():
        raise ValueError(f"audio file missing: {audio}")
    sr = 22050
    try:
        if audio_source is not None:
            audio_arr = audio_source.mono(sr)
        else:
            audio_arr = hc.decode_audio(audio, sr)
    except Exception:
        audio_arr = None

    a_notes = []
    for raw in bytedance_notes:
        try:
            a_notes.append(pe.normalize_note(raw))
        except Exception:
            continue
    b_notes = [pe.normalize_note(n) for n in ins]
    a_notes.sort(key=lambda n: (n["start"], n["pitch"]))
    b_notes.sort(key=lambda n: (n["start"], n["pitch"]))

    pairs, matched_a, matched_b = _match_notes(a_notes, b_notes)
    a_only = [i for i in range(len(a_notes)) if i not in matched_a]
    b_only = [j for j in range(len(b_notes)) if j not in matched_b]

    def evidence(note):
        if audio_arr is None:
            return {"salience": 0.0, "rms": 0.0, "supported": False}
        try:
            return hc.note_evidence(audio_arr, sr, float(note["start"]), int(note["pitch"]))
        except Exception:
            return {"salience": 0.0, "rms": 0.0, "supported": False}

    validated: list[dict] = []
    details: list[dict] = []
    for i, j in pairs:
        a, b = a_notes[i], b_notes[j]
        validated.append({
            "pitch": int(a["pitch"]),
            "start": round(min(a["start"], b["start"]), 4),
            "end": round(max(a["end"], b["end"]), 4),
            "velocity": int(a.get("velocity", b.get("velocity", 70))),
            "source": "agreed",
        })
        details.append({
            "status": "matched", "pitch": int(a["pitch"]), "start": round(a["start"], 4),
            "bytedance": True, "sheetsage": True,
        })
    kept_a = kept_b = dropped_a = dropped_b = 0
    # Octave conflicts: same time, pitch differs by an octave -> keep stronger.
    used_b = set()
    for i in a_only:
        a = a_notes[i]
        ev_a = evidence(a)
        octave_partner = None
        for j in b_only:
            if j in used_b:
                continue
            b = b_notes[j]
            if abs(float(a["start"]) - float(b["start"])) <= 0.10 and abs(int(a["pitch"]) - int(b["pitch"])) == 12:
                octave_partner = j
                break
        if octave_partner is not None:
            b = b_notes[octave_partner]
            ev_b = evidence(b)
            used_b.add(octave_partner)
            if ev_a.get("salience", 0) >= ev_b.get("salience", 0):
                validated.append({
                    "pitch": int(a["pitch"]), "start": round(a["start"], 4),
                    "end": round(a["end"], 4), "velocity": int(a.get("velocity", 70)),
                    "source": "octave_conflict_bytedance",
                })
                kept_a += 1
                dropped_b += 1
                details.append({
                    "status": "octave_conflict", "chosen": "bytedance",
                    "bytedance_pitch": int(a["pitch"]), "sheetsage_pitch": int(b["pitch"]),
                    "start": round(a["start"], 4),
                    "evidence": {"bytedance": ev_a, "sheetsage": ev_b},
                })
            else:
                validated.append({
                    "pitch": int(b["pitch"]), "start": round(b["start"], 4),
                    "end": round(b["end"], 4), "velocity": int(b.get("velocity", 70)),
                    "source": "octave_conflict_sheetsage",
                })
                dropped_a += 1
                kept_b += 1
                details.append({
                    "status": "octave_conflict", "chosen": "sheetsage",
                    "bytedance_pitch": int(a["pitch"]), "sheetsage_pitch": int(b["pitch"]),
                    "start": round(b["start"], 4),
                    "evidence": {"bytedance": ev_a, "sheetsage": ev_b},
                })
            continue
        if ev_a.get("supported"):
            validated.append({
                "pitch": int(a["pitch"]), "start": round(a["start"], 4),
                "end": round(a["end"], 4), "velocity": int(a.get("velocity", 70)),
                "source": "bytedance_confirmed",
            })
            kept_a += 1
            details.append({
                "status": "bytedance_only_confirmed", "pitch": int(a["pitch"]),
                "start": round(a["start"], 4), "evidence": ev_a,
            })
        else:
            dropped_a += 1
            details.append({
                "status": "bytedance_only_rejected", "pitch": int(a["pitch"]),
                "start": round(a["start"], 4), "evidence": ev_a,
            })
    for j in b_only:
        if j in used_b:
            continue
        b = b_notes[j]
        ev_b = evidence(b)
        if ev_b.get("supported"):
            validated.append({
                "pitch": int(b["pitch"]), "start": round(b["start"], 4),
                "end": round(b["end"], 4), "velocity": int(b.get("velocity", 70)),
                "source": "sheetsage_confirmed",
            })
            kept_b += 1
            details.append({
                "status": "sheetsage_only_confirmed", "pitch": int(b["pitch"]),
                "start": round(b["start"], 4), "evidence": ev_b,
            })
        else:
            dropped_b += 1
            details.append({
                "status": "sheetsage_only_rejected", "pitch": int(b["pitch"]),
                "start": round(b["start"], 4), "evidence": ev_b,
            })

    # Dedupe validated notes, then split to RH/LH/Bass by register.
    deduped = []
    seen = set()
    for note in sorted(validated, key=lambda n: (n["start"], n["pitch"])):
        key = (round(float(note["start"]), 2), int(note["pitch"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(note)
    if not deduped:
        # Never emit an empty staff: fall back to SheetSage melody, then
        # ByteDance raw notes, and record the fallback in the comparison.
        fallback = b_notes or a_notes
        deduped = [
            {"pitch": int(n["pitch"]), "start": round(float(n["start"]), 4),
             "end": round(float(n["end"]), 4),
             "velocity": int(n.get("velocity", 70)), "source": "fallback"}
            for n in fallback
        ]
        comparison_note = "fallback-no-confirmed-notes"
    else:
        comparison_note = None
    rh, lh, bass = pe.split_piano_notes(deduped)
    abc, meta = pe.write_staff_artifacts(
        session_dir, "piano_bytedance",
        {"RH": rh, "LH": lh, "Bass": bass},
        context, duration,
        title="Piano ByteDance - CRNN + code validation",
        measure_bounds=pe.load_measure_bounds(session_dir),
        bass_source="recognized",
    )
    comparison = {
        "engine": "piano_bytedance",
        "bytedance_first": True,
        "fallback": comparison_note,
        "bytedance_raw": len(a_notes),
        "sheetsage_melody": len(b_notes),
        "matched": len(pairs),
        "bytedance_only": len(a_only),
        "sheetsage_only": len(b_only),
        "kept_bytedance": kept_a + len(pairs),
        "kept_sheetsage": kept_b + len(pairs),
        "confirmed_bytedance_only": kept_a,
        "confirmed_sheetsage_only": kept_b,
        "dropped_bytedance_only": dropped_a,
        "dropped_sheetsage_only": dropped_b,
        "validated_total": len(deduped),
        "resolution": "matched + harmonic-comb evidence on disagreements",
        "details": details[:500],
        "at": time.time(),
    }
    _write_json(session_dir / "piano_bytedance_notes.json", {
        "version": 1,
        "notes": deduped,
        "rh": rh,
        "lh": lh,
        "bass": bass,
        "comparison": {k: v for k, v in comparison.items() if k != "details"},
    })
    _write_json(session_dir / "piano_bytedance_comparison.json", comparison)
    meta.update({
        "engine": "piano_bytedance",
        "comparison": {k: v for k, v in comparison.items() if k != "details"},
    })
    return {
        "abc": abc,
        "meta": meta,
        "comparison": comparison,
        "notes": deduped,
        "comparison_url": "/piano_bytedance_comparison.json",
        "notes_url": "/piano_bytedance_notes.json",
    }


def run_piano_bytedance(session_dir: Path | str, audio_path: Path | str | None = None) -> dict:
    """Standalone helper: ByteDance CRNN first, then SheetSage comparison."""
    session_dir = Path(session_dir)
    audio = Path(audio_path) if audio_path else _session_audio_path(session_dir)
    a_notes = pe.transcribe_a(str(audio))
    return finish_piano_bytedance(session_dir, a_notes, audio_path=audio)
