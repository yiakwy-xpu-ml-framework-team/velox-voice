"""Tests for the Basic Pitch ONNX guitar/bass/piano backend."""
from __future__ import annotations

import numpy as np
import pytest

from tools.music import basic_pitch_model as bp


def test_instrument_configuration_is_compact_and_instrument_specific():
    assert bp.INSTRUMENTS["guitar"]["low"] == 40
    assert bp.INSTRUMENTS["guitar"]["high"] == 88
    assert bp.INSTRUMENTS["guitar"]["guitar"] is True
    assert bp.INSTRUMENTS["bass"]["low"] == 28
    assert bp.INSTRUMENTS["bass"]["high"] == 60
    assert bp.INSTRUMENTS["bass"]["min_confidence"] == pytest.approx(0.5)
    assert bp.INSTRUMENTS["piano"]["low"] == 21
    assert bp.INSTRUMENTS["piano"]["high"] == 108


def test_decode_events_onset_pitch_and_release_trim():
    frames = np.zeros((64, 1), dtype=np.float32)
    onsets = np.zeros((64, 1), dtype=np.float32)
    frames[5:48, 0] = 0.8
    onsets[10, 0] = 0.9
    duration = 64 * bp.STEP
    rows = bp._decode_events(
        frames, onsets, low=69, duration=duration,
        guitar=False, release_trim_s=0.05,
    )
    assert len(rows) == 1
    note = rows[0]
    assert note["midi"] == 69
    raw_start = 10 * bp.STEP + 0.009
    raw_end = 48 * bp.STEP + 0.009
    assert note["time"] == pytest.approx(raw_start, abs=1e-3)
    assert note["end"] == pytest.approx(min(duration, raw_end - 0.05), abs=1e-3)
    assert note["end"] > note["time"]


def test_decode_events_rejects_weak_onset():
    frames = np.zeros((40, 1), dtype=np.float32)
    onsets = np.zeros((40, 1), dtype=np.float32)
    frames[5:20, 0] = 0.2
    onsets[10, 0] = 0.2
    rows = bp._decode_events(
        frames, onsets, low=60, duration=40 * bp.STEP, guitar=False,
    )
    assert rows == []


def test_basic_pitch_synthetic_tone_if_model_available():
    if not bp.available():
        pytest.skip("Basic Pitch ONNX model/onnxruntime not installed")
    sr = bp.RATE
    t = np.arange(int(sr * 0.8), dtype=np.float32) / sr
    tone = (0.4 * np.sin(2 * np.pi * 440.0 * t) * np.exp(-t * 2.0)).astype(np.float32)
    rows = bp.transcribe(tone, sr=sr, instrument="guitar")
    assert rows
    assert any(abs(int(row["pitch"]) - 69) <= 1 for row in rows)
    assert all(row["source"] == "guitar-basic-pitch" for row in rows)
    assert all(row["end"] > row["start"] for row in rows)


def test_slakh_eval_prefers_raw_guitar_and_uses_event_duration():
    from tools.music.studio_bench.eval_slakh import studio_estimate

    tracks = {
        "lanes": {
            "guitar": [{"start": 0.0, "end": 0.5, "pitch": 60}],
            "guitar_raw": [
                {"start": 0.0, "end": 0.5, "pitch": 60},
                {"start": 0.25, "end": 0.75, "pitch": 64},
            ],
            "piano_r": [], "piano_l": [], "bass": [],
        },
        "drums": {"events": [
            {"lane": "kick", "time": 1.0, "duration": 0.05},
            {"lane": "snare", "time": 2.0},
        ]},
    }
    notes, drums = studio_estimate(tracks)
    assert len(notes["guitar"]) == 2
    assert drums["kick"] == [(1.0, 0.05)]
    assert drums["snare"] == [(2.0, 0.05)]
