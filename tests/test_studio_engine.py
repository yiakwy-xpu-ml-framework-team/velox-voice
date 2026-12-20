"""Tests for studio_engine post-processing, drum kit map and validation.

These tests are intentionally quantitative where possible: they compare our
post-processed studio output against raw detector output / a default baseline
on synthetic ground truth and assert measurable improvement (F1 / grid error /
classification accuracy), plus verify the original drum kit metadata contains
no third-party branding.
"""
from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from veloxvoice.audio.music import harmonic_comb as hc
from veloxvoice.audio.music import studio_engine as se


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(data.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return path


def _tone(sr: int, seconds: float, freq: float, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    env = np.exp(-t * 4.0)
    env[:max(1, int(0.005 * sr))] *= np.linspace(0.0, 1.0, max(1, int(0.005 * sr)))
    return (amp * np.sin(2 * np.pi * freq * t) * env).astype(np.float32)


def _add_at(buf: np.ndarray, sr: int, start: float, sig: np.ndarray) -> None:
    i = int(round(start * sr))
    n = min(len(sig), len(buf) - i)
    if i >= 0 and n > 0:
        buf[i:i + n] += sig[:n]


def _match_metrics(events: list[dict], truth: list[dict], tolerance: float = 0.06):
    """Greedy one-to-one lane+pitch matching -> precision/recall/F1 + grid MAE."""
    def norm(rows):
        return [
            {"lane": str(e["lane"]), "midi": int(e.get("midi", se.DRUM_MIDI.get(e["lane"], 0))),
             "time": float(e["time"])}
            for e in rows
        ]

    det = sorted(norm(events), key=lambda e: e["time"])
    gt = sorted(norm(truth), key=lambda e: e["time"])
    used = set()
    matched_pairs = []
    for item in det:
        best = None
        best_d = None
        for j, ref in enumerate(gt):
            if j in used or ref["lane"] != item["lane"] or ref["midi"] != item["midi"]:
                continue
            delta = abs(ref["time"] - item["time"])
            if delta <= tolerance and (best_d is None or delta < best_d):
                best, best_d = j, delta
        if best is not None:
            used.add(best)
            matched_pairs.append((item, gt[best]))
    tp = len(matched_pairs)
    precision = tp / len(det) if det else 0.0
    recall = tp / len(gt) if gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mae_ms = (
        1000.0 * sum(abs(item["time"] - ref["time"]) for item, ref in matched_pairs) / len(matched_pairs)
        if matched_pairs else float("inf")
    )
    return {"precision": precision, "recall": recall, "f1": f1,
            "grid_mae_ms": mae_ms, "tp": tp, "det": len(det), "truth": len(gt)}


def _synth_drum_stem(sr: int = 22050, duration: float = 4.0) -> np.ndarray:
    """Kick/snare/hat pattern at 120 BPM (beat = 0.5 s)."""
    rng = np.random.default_rng(42)
    x = np.zeros(int(sr * duration), dtype=np.float32)
    beat = 0.5
    for k in range(4):
        t = k * beat
        tt = np.arange(int(0.22 * sr)) / sr
        kick = np.sin(2 * np.pi * (55 + 40 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 16) * 0.9
        _add_at(x, sr, t, kick.astype(np.float32))
    for k in range(4):
        t = k * beat + 0.5 * beat
        tt = np.arange(int(0.18 * sr)) / sr
        snare = rng.standard_normal(len(tt)) * np.exp(-tt * 24) * 0.3
        snare += np.sin(2 * np.pi * 190 * tt) * np.exp(-tt * 20) * 0.35
        _add_at(x, sr, t, snare.astype(np.float32))
    for k in range(16):
        t = k * 0.25
        tt = np.arange(int(0.045 * sr)) / sr
        hat = rng.standard_normal(len(tt)) * np.exp(-tt * 90) * 0.12
        _add_at(x, sr, t, hat.astype(np.float32))
    for t in (0.875, 2.125):
        tt = np.arange(int(0.25 * sr)) / sr
        op = rng.standard_normal(len(tt)) * np.exp(-tt * 13) * 0.2
        _add_at(x, sr, t, op.astype(np.float32))
    return x


def _make_session(tmp_path: Path, *, audio: np.ndarray, duration: float,
                  chords: list[tuple], ins_notes: list[dict],
                  tempo: int = 120):
    sess = tmp_path / "session"
    sess.mkdir(parents=True)
    _write_wav(sess / "song.wav", audio, sr=22050)
    (sess / "score.abc").write_text(
        f"X:1\nT:test\nM:4/4\nL:1/16\nQ:1/4={tempo}\nK:C\nV:Ins\nC4 D4 E4 F4|\n",
        encoding="utf-8",
    )
    (sess / "playback.json").write_text(json.dumps({
        "version": 1,
        "duration": duration,
        "tracks": [
            {"name": "Ins", "notes": ins_notes},
            {"name": "Vocal", "notes": []},
        ],
        "measures": [{"bar": i, "start": i * 2.0, "end": (i + 1) * 2.0}
                     for i in range(max(1, int(math.ceil(duration / 2.0))))],
    }), encoding="utf-8")
    with (sess / "chord.lab").open("w", encoding="utf-8") as fh:
        for start, end, root, intervals in chords:
            # Minimal MIR chord label understood by mir_eval.chord.encode.
            names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
            quality = "min" if 3 in intervals else "maj"
            fh.write(f"{start:.3f}\t{end:.3f}\t{names[int(root) % 12]}:{quality}\n")
    return sess


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_drum_kit_metadata_is_our_own():
    kit = se.drum_kit_metadata()
    assert kit["name"] == se.STUDIO_KIT_NAME == "Velox Studio Drum Kit"
    assert kit["lanes"] == list(se.DRUM_LANES)
    assert set(kit["keys"]) == set(se.DRUM_LANES)
    # Original 5-line layout: crash above hats above snare above kick.
    steps = {lane: kit["keys"][lane]["step"] for lane in se.DRUM_LANES}
    assert steps["crash"] > steps["open_hat"] == steps["closed_hat"] > steps["snare"] > steps["kick"]
    assert kit["keys"]["open_hat"]["head"] == "circle-x"
    assert kit["keys"]["closed_hat"]["head"] == "x"
    assert kit["keys"]["crash"]["head"] == "x"


def test_generate_accompaniment_returns_five_distinct_lanes():
    ctx = {
        "meter": "4/4", "tempo": 120, "q_num": 1, "q_den": 4, "key": "C",
        "units_per_bar": 16, "unit_seconds": 60.0 / 120 / 4, "bar_seconds": 2.0,
    }
    chords = [(0.0, 2.0, 0, [0, 4, 7]), (2.0, 4.0, 9, [0, 3, 7]),
              (4.0, 6.0, 5, [0, 4, 7]), (6.0, 8.0, 7, [0, 4, 7])]
    rh, lh, guitar, bass, drum = se.generate_accompaniment(
        chords, 8.0, ctx, with_rh=True,
    )
    assert all(isinstance(lane, list) and lane for lane in (rh, lh, guitar, bass, drum))
    assert all(45 <= n["pitch"] <= 60 for n in lh)
    assert all(40 <= n["pitch"] <= 68 for n in guitar)
    assert all(36 <= n["pitch"] <= 55 for n in bass)
    assert {e["lane"] for e in drum} >= {"kick", "snare", "closed_hat", "crash", "open_hat"}
    assert all("position" in e and "head" in e and "voice" in e for e in drum)


def test_postprocess_drum_events_improves_f1_and_grid_error():
    bpm = 120.0
    truth = []
    for t in (0.0, 1.0, 2.0, 3.0):
        truth.append(se._drum_event("kick", t, 0.9, bpm=bpm))
    for t in (0.5, 1.5, 2.5, 3.5):
        truth.append(se._drum_event("snare", t, 0.85, bpm=bpm))
    for i in range(16):
        if i == 15:
            continue
        truth.append(se._drum_event("closed_hat", i * 0.25, 0.5, bpm=bpm))
    truth.append(se._drum_event("open_hat", 3.75, 0.55, bpm=bpm))
    truth.append(se._drum_event("crash", 0.0, 0.8, bpm=bpm))
    truth.sort(key=lambda e: (e["time"], se.DRUM_LANES.index(e["lane"])))

    jitter = [0.020, -0.015, 0.010, -0.020]
    raw = []
    for i, item in enumerate(truth):
        drifted = max(0.0, round(item["time"] + jitter[i % len(jitter)], 4))
        raw.append({**item, "time": drifted})
    # Duplicate same-lane hit (double trigger) near the 2nd kick.
    raw.append(se._drum_event("kick", 1.015, 0.86, bpm=bpm))
    # Cross-lane low-band bleed: weak snare right after a kick.
    raw.append(se._drum_event("snare", 1.020, 0.20, bpm=bpm))
    # Weak noise hit.
    raw.append(se._drum_event("closed_hat", 2.37, 0.05, bpm=bpm))
    raw.sort(key=lambda e: (e["time"], se.DRUM_LANES.index(e["lane"])))

    before = _match_metrics(raw, truth, tolerance=0.06)
    cleaned, report = se.postprocess_drum_events(raw, bpm=bpm, meter=(4, 4), grid=0.25)
    after = _match_metrics(cleaned, truth, tolerance=0.06)

    assert before["f1"] < 1.0
    assert after["f1"] > before["f1"]
    assert after["f1"] >= 0.98
    assert after["precision"] > before["precision"]
    assert after["recall"] >= 0.98
    assert after["grid_mae_ms"] < before["grid_mae_ms"] * 0.5
    assert after["grid_mae_ms"] <= 8.0
    assert report["removed_duplicates"] >= 1
    assert report["removed_bleed"] >= 1
    assert report["removed_weak"] >= 1
    assert report["snapped_count"] > 0
    assert report["kept_count"] < report["raw_count"]


def test_transcribe_drum_stem_runs_postprocess_and_writes_stems(tmp_path):
    source = tmp_path / "drums.wav"
    _write_wav(source, _synth_drum_stem(duration=4.0), sr=22050)
    result = se.transcribe_drum_stem(
        source, out_dir=tmp_path / "out", prefix="studio_drum", bpm=120.0, duration=4.0,
    )
    assert result["source"] == "htdemucs_6s-drums"
    assert result["postprocess"]["method"].startswith("bleed-dedupe-weak-gridsnap")
    assert result["postprocess"]["kept_count"] == len(result["events"])
    assert result["events"]
    assert {"kick", "snare", "closed_hat"} <= {e["lane"] for e in result["events"]}
    assert all(e["snapped"] in (True, False) for e in result["events"])
    assert all(e["head"] in ("normal", "x", "circle-x") for e in result["events"])
    assert set(result["stems"]) == set(se.DRUM_LANES)
    for lane, info in result["stems"].items():
        assert Path(info["path"]).is_file()
    # Post-processed times should snap to the detected 16th grid (0.125 s at
    # 120 BPM); residual relative to that grid is sub-millisecond.
    snapped = [e for e in result["events"] if e["snapped"]]
    assert snapped
    phase = float(result["postprocess"]["phase_seconds"])
    residual = max(
        abs(e["time"] - (phase + round((e["time"] - phase) / 0.125) * 0.125))
        for e in snapped
    )
    assert residual <= 1e-3
    assert abs(phase) <= 0.08


def test_melody_classification_beats_all_piano_baseline():
    sr = 22050
    duration = 3.0
    piano = np.zeros(int(sr * duration), dtype=np.float32)
    guitar = np.zeros(int(sr * duration), dtype=np.float32)
    notes = [
        {"pitch": 60, "start": 0.20, "end": 0.60, "velocity": 100},  # piano
        {"pitch": 64, "start": 0.80, "end": 1.20, "velocity": 100},  # guitar
        {"pitch": 67, "start": 1.40, "end": 1.80, "velocity": 100},  # piano
        {"pitch": 72, "start": 2.00, "end": 2.40, "velocity": 100},  # guitar
    ]
    for idx, note in enumerate(notes):
        freq = 440.0 * 2 ** ((note["pitch"] - 69) / 12.0)
        target = piano if idx in (0, 2) else guitar
        _add_at(target, sr, note["start"], _tone(sr, 0.45, freq, 0.42))
    # Ensure both stems pass the active RMS gate.
    piano += (0.004 * np.sin(2 * np.pi * 110 * np.arange(len(piano)) / sr)).astype(np.float32)
    guitar += (0.004 * np.sin(2 * np.pi * 220 * np.arange(len(guitar)) / sr)).astype(np.float32)

    p_notes, g_notes, report = se.classify_melody_notes(
        notes, {"piano": piano, "guitar": guitar},
    )
    truth = ["piano", "guitar", "piano", "guitar"]
    # Verify classification result by matching annotated notes back to starts.
    assigned = {}
    for n in [*p_notes, *g_notes]:
        assigned[round(float(n["start"]), 2)] = n["instrument"]
    ours = [assigned[round(n["start"], 2)] for n in notes]
    ours_acc = sum(a == b for a, b in zip(ours, truth)) / len(truth)
    baseline_acc = truth.count("piano") / len(truth)  # default all-piano
    assert ours_acc == 1.0
    assert ours_acc > baseline_acc
    assert report["piano_stem_active"] and report["guitar_stem_active"]
    assert report["piano_r"] == 2 and report["guitar"] == 2
    assert report["method"] == "stem-energy-salience"


def test_piano_bytedance_validation_beats_raw_bytedance_and_sheetsage(tmp_path):
    sr = 22050
    duration = 2.0
    audio = np.zeros(int(sr * duration), dtype=np.float32)
    _add_at(audio, sr, 0.20, _tone(sr, 0.45, 440.0 * 2 ** ((60 - 69) / 12.0), 0.45))
    _add_at(audio, sr, 0.80, _tone(sr, 0.45, 440.0 * 2 ** ((64 - 69) / 12.0), 0.45))
    truth = [
        {"pitch": 60, "start": 0.20, "end": 0.60, "velocity": 100},
        {"pitch": 64, "start": 0.80, "end": 1.20, "velocity": 100},
    ]
    sheetsage_melody = [
        {"pitch": 60, "start": 0.20, "end": 0.60, "velocity": 100},
        {"pitch": 67, "start": 1.40, "end": 1.70, "velocity": 100},  # silence -> reject
    ]
    bytedance = [
        {"pitch": 60, "start": 0.20, "end": 0.60, "velocity": 100},
        {"pitch": 64, "start": 0.80, "end": 1.20, "velocity": 100},
        {"pitch": 72, "start": 1.00, "end": 1.20, "velocity": 100},  # false positive -> reject
    ]
    session = _make_session(
        tmp_path, audio=audio, duration=duration,
        chords=[(0.0, 2.0, 0, [0, 4, 7])], ins_notes=sheetsage_melody,
    )
    result = se.finish_piano_bytedance(session, bytedance)
    comp = result["comparison"]
    assert comp["bytedance_first"] is True
    assert comp["matched"] == 1
    assert comp["confirmed_bytedance_only"] == 1
    assert comp["confirmed_sheetsage_only"] == 0
    assert comp["dropped_bytedance_only"] == 1
    assert comp["dropped_sheetsage_only"] == 1
    validated_pitch_start = sorted((n["pitch"], round(n["start"], 2)) for n in result["notes"])
    assert validated_pitch_start == [(60, 0.2), (64, 0.8)]

    def metrics(rows):
        matched = 0
        used = set()
        for note in rows:
            for j, ref in enumerate(truth):
                if j in used or int(note["pitch"]) != ref["pitch"]:
                    continue
                if abs(float(note["start"]) - ref["start"]) <= 0.08:
                    used.add(j)
                    matched += 1
                    break
        p = matched / len(rows) if rows else 0
        r = matched / len(truth)
        return p, r, (2 * p * r / (p + r) if p + r else 0)

    raw_a = metrics(bytedance)
    raw_b = metrics(sheetsage_melody)
    ours = metrics(result["notes"])
    assert ours[2] > raw_a[2]
    assert ours[2] > raw_b[2]
    assert ours[0] == 1.0 and ours[1] == 1.0
    assert (session / "piano_bytedance_staff.abc").is_file()
    assert (session / "piano_bytedance_comparison.json").is_file()
    assert len(result["abc"]) > 20


def test_harmonic_comb_validates_inputs():
    with pytest.raises(ValueError):
        hc.decode_audio("/definitely/missing/audio.wav")
    with pytest.raises(ValueError):
        hc.validate_signal(np.zeros((2, 10)), 22050)
    with pytest.raises(ValueError):
        hc.validate_signal(np.ones(10), 1000)
    with pytest.raises(ValueError):
        hc.transcribe_notes(np.zeros(2205, dtype=np.float32), bpm=0)
    with pytest.raises(ValueError):
        hc.map_tab_notes([{"pitch": 60}], [40])
    with pytest.raises(ValueError):
        se.postprocess_drum_events([{"lane": "kick", "time": 0.0}], bpm=0)


def test_studio_bundle_includes_clock_and_chord_segments(tmp_path):
    sr = 22050
    audio = np.zeros(int(sr * 2.0), dtype=np.float32)
    _add_at(audio, sr, 0.0, _tone(sr, 0.4, 261.63, 0.35))
    _add_at(audio, sr, 1.0, _tone(sr, 0.4, 392.0, 0.35))
    session = _make_session(
        tmp_path, audio=audio, duration=2.0,
        chords=[(0.0, 1.0, 0, [0, 4, 7]), (1.0, 2.0, 7, [0, 4, 7])],
        ins_notes=[{"pitch": 60, "start": 0.0, "end": 0.4, "velocity": 100}],
        tempo=120,
    )
    result = se.build_studio_bundle(session, run_stems=False)
    tracks = result["tracks"]
    assert tracks["bpm"] == pytest.approx(120.0)
    assert tracks["key"] == "C"
    assert tracks["meter"] == "4/4"
    assert tracks["bars"] >= 1
    names = [seg["name"] for seg in (tracks.get("chords") or [])]
    assert names == ["C", "G"]
    assert tracks["chords"][0]["source"] == "veloxvoice"
    assert "V: Guitar" in result["abc"]
    assert (session / "studio_tracks.json").is_file()


def test_guitar_bundle_writes_six_string_tab_and_abc(tmp_path):
    sr = 22050
    audio = np.zeros(int(sr * 2.0), dtype=np.float32)
    _add_at(audio, sr, 0.0, _tone(sr, 0.45, 261.63, 0.4))
    _add_at(audio, sr, 1.0, _tone(sr, 0.45, 329.63, 0.4))
    session = _make_session(
        tmp_path, audio=audio, duration=2.0,
        chords=[(0.0, 1.0, 0, [0, 4, 7]), (1.0, 2.0, 7, [0, 4, 7])],
        ins_notes=[
            {"pitch": 60, "start": 0.0, "end": 0.45, "velocity": 100},
            {"pitch": 64, "start": 1.0, "end": 1.45, "velocity": 100},
        ],
        tempo=120,
    )
    result = se.build_guitar_bundle(session, audio_path=session / "song.wav",
                                    run_stems=False)
    tab = result["tab"]
    assert tab["engine"] == "guitar"
    assert tab["stringNames"] == ["e", "B", "G", "D", "A", "E"]
    assert tab["tuning"] == se.hc.GUITAR_TUNING
    assert tab["notes"]
    assert all(1 <= n["string"] <= 6 and 0 <= n["fret"] <= 22
               for n in tab["notes"])
    assert (session / "guitar_tab.json").is_file()
    assert (session / "guitar_staff.abc").is_file()
    assert "V: Guitar" in result["abc"]
    events = json.loads((session / "guitar_events.json").read_text(encoding="utf-8"))
    assert events["engine"] == "guitar"
    assert any(part["name"] == "Guitar" for part in events["parts"])


def test_studio_stems_silence_do_not_fabricate_parts(tmp_path):
    sr = 22050
    duration = 2.0
    audio = np.zeros(int(sr * duration), dtype=np.float32)
    _add_at(audio, sr, 0.0, _tone(sr, 0.45, 261.63, 0.4))
    _add_at(audio, sr, 1.0, _tone(sr, 0.45, 329.63, 0.4))
    session = _make_session(
        tmp_path, audio=audio, duration=duration,
        chords=[(0.0, 2.0, 0, [0, 4, 7])],
        ins_notes=[{"pitch": 60, "start": 0.0, "end": 0.45, "velocity": 100}],
        tempo=120,
    )
    stems = tmp_path / "stems"
    stems.mkdir()
    silent = np.zeros(int(sr * duration), dtype=np.float32)
    piano = np.zeros_like(silent)
    _add_at(piano, sr, 0.0, _tone(sr, 0.45, 261.63, 0.4))
    _add_at(piano, sr, 1.0, _tone(sr, 0.45, 329.63, 0.4))
    stem_paths = {}
    for name, data in (("piano", piano), ("guitar", silent), ("bass", silent),
                       ("drums", silent), ("vocals", silent), ("other", silent),
                       ("instrumental", piano)):
        path = _write_wav(stems / f"{name}.wav", data, sr=sr)
        stem_paths[name] = path
    result = se.build_studio_bundle(session, run_stems=False, stem_paths=stem_paths)
    lanes = result["tracks"]["lanes"]
    assert lanes["piano_r"]
    assert lanes["piano_l"], "piano accompaniment kept when piano stem is active"
    assert lanes["guitar"] == []
    assert lanes["bass"] == []
    assert result["drums"]["source"] == "htdemucs_6s-drums-silent"
    assert result["drums"]["events"] == []
    assert result["sources"]["bass"]["source"] == "bass-stem-silent"
    assert "V: Guitar" not in result["abc"]
    assert "V: Bass" not in result["abc"]
    assert "V: RH" in result["abc"] and "V: LH" in result["abc"]


def test_clean_guitar_lane_drops_generated_fill_and_merges_duplicates():
    rows = [
        {"pitch": 60, "start": 0.0, "end": 0.2, "velocity": 0.4,
         "source": "generated-chords"},
        {"pitch": 60, "start": 0.0, "end": 0.3, "velocity": 0.7,
         "source": "sheetssage-ins"},
        {"pitch": 60, "start": 0.05, "end": 0.45, "velocity": 0.8,
         "source": "guitar-stem"},
        {"pitch": 41, "start": 0.5, "end": 0.7, "velocity": 0.4,
         "source": "generated-chords"},
    ]
    cleaned = se.clean_guitar_lane(rows, stems_available=True)
    assert len(cleaned) == 1
    assert cleaned[0]["pitch"] == 60
    assert cleaned[0]["source"] == "sheetssage-ins"
    assert cleaned[0]["start"] == pytest.approx(0.0)
    assert cleaned[0]["end"] == pytest.approx(0.45)
    assert se.clean_guitar_lane([rows[0], rows[3]], stems_available=True) == []
    fallback = se.clean_guitar_lane([rows[0], rows[3]], stems_available=False)
    assert len(fallback) == 2


def test_clean_guitar_lane_merges_repeats_and_keeps_few_main_notes_per_bar():
    rows = [
        # repeated plucks of the same pitch collapse into one sustained note
        {"pitch": 60, "start": 0.10, "end": 0.30, "velocity": 0.8,
         "source": "sheetssage-ins", "confidence": 0.9},
        {"pitch": 60, "start": 0.32, "end": 0.52, "velocity": 0.8,
         "source": "sheetssage-ins", "confidence": 0.9},
        # octave harmonic duplicate is removed
        {"pitch": 72, "start": 0.11, "end": 0.31, "velocity": 0.6,
         "source": "guitar-stem", "confidence": 0.8},
        # many attacks inside one bar are capped to a few principal notes
        {"pitch": 64, "start": 0.60, "end": 0.80, "velocity": 0.7,
         "source": "guitar-stem", "confidence": 0.8},
        {"pitch": 67, "start": 1.00, "end": 1.20, "velocity": 0.7,
         "source": "guitar-stem", "confidence": 0.8},
        {"pitch": 69, "start": 1.40, "end": 1.60, "velocity": 0.7,
         "source": "guitar-stem", "confidence": 0.8},
        {"pitch": 72, "start": 1.80, "end": 2.00, "velocity": 0.7,
         "source": "guitar-stem", "confidence": 0.8},
        {"pitch": 74, "start": 1.95, "end": 2.15, "velocity": 0.7,
         "source": "sheetssage-ins", "confidence": 0.9},
    ]
    cleaned = se.clean_guitar_lane(
        rows, stems_available=True, bar_seconds=2.0,
        max_notes_per_bar=3, min_onset_gap=0.24,
    )
    assert len(cleaned) == 3
    assert all(n["pitch"] != 72 or n["start"] >= 1.8 for n in cleaned)
    # the merged repeated note spans through the second attack
    first = next(n for n in cleaned if n["pitch"] == 60)
    assert first["start"] == pytest.approx(0.10)
    assert first["end"] == pytest.approx(0.52)


def test_studio_midi_exports_per_lane_and_mix():
    from io import BytesIO

    import pretty_midi

    from veloxvoice.audio.music import studio_midi

    lanes = {
        "vocal": [],
        "piano_r": [{"pitch": 64, "start": 0.1, "end": 0.5, "velocity": 0.7}],
        "piano_l": [{"pitch": 48, "start": 0.1, "end": 0.5, "velocity": 0.6}],
        "guitar": [{"pitch": 60, "start": 0.0, "end": 0.4, "velocity": 0.8}],
        "bass": [{"pitch": 36, "start": 0.0, "end": 0.6, "velocity": 0.9}],
        "electronic": [],
    }
    drums = {
        "events": [
            {"lane": "kick", "time": 0.0, "midi": 36, "velocity": 0.9},
            {"lane": "closed_hat", "time": 0.25, "midi": 42, "velocity": 0.7},
        ]
    }
    blobs = studio_midi.build_studio_midis(lanes, drums)
    assert {"studio_mix", "studio_piano", "studio_guitar",
            "studio_bass", "studio_drums"} <= set(blobs)
    parsed = {
        key: pretty_midi.PrettyMIDI(BytesIO(data))
        for key, data in blobs.items()
    }
    assert len(parsed["studio_piano"].instruments) == 1
    assert len(parsed["studio_piano"].instruments[0].notes) == 2
    assert parsed["studio_guitar"].instruments[0].program == 25
    assert parsed["studio_bass"].instruments[0].program == 32
    drum_inst = parsed["studio_drums"].instruments[0]
    assert drum_inst.is_drum and len(drum_inst.notes) == 2
    mix = parsed["studio_mix"].instruments
    assert {inst.name for inst in mix} >= {"Piano", "Guitar", "Bass", "Drums"}
    assert any(inst.is_drum for inst in mix)
