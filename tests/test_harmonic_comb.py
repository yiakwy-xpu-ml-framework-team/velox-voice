"""Tests for the dependency-light harmonic-comb pitch tracker.

The optimized implementation batches onset windows and replaces per-onset
convolutions with a cumulative-sum moving average; these tests pin the
reference behavior, schema, and guitar/bass tab mapping.
"""
from __future__ import annotations

import numpy as np
import pytest

from veloxvoice.audio.music import harmonic_comb as hc


def _harmonic_tone(freq: float, *, sr: int = 22050, seconds: float = 1.2,
                   harmonics: int = 4) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    x = np.zeros_like(t, dtype=np.float32)
    for k in range(1, harmonics + 1):
        x += (0.35 / k) * np.sin(2 * np.pi * freq * k * t)
    attack = min(len(x), max(1, int(0.01 * sr)))
    x[:attack] *= np.linspace(0.0, 1.0, attack)
    x *= np.exp(-t * 2.5)
    return x.astype(np.float32)


def test_salience_batch_matches_reference_convolution():
    rng = np.random.default_rng(7)
    chunks = rng.standard_normal((3, 4096)).astype(np.float32) * 0.15
    got = hc._salience_batch(chunks)
    kernel = np.ones(41, dtype=np.float32) / 41.0
    for i, chunk in enumerate(chunks):
        windowed = chunk * np.hanning(len(chunk)).astype(np.float32)
        mag = np.abs(np.fft.rfft(windowed)).astype(np.float32)
        logmag = np.log1p(mag * 12.0)
        baseline = np.convolve(logmag, kernel, mode="same")
        ref = np.maximum(0.0, logmag - baseline).astype(np.float32)
        assert np.allclose(got[i], ref, atol=2e-5, rtol=1e-4)


def test_pitch_candidates_batch_matches_single_frame():
    sr = 22050
    first = _harmonic_tone(220.0, sr=sr, seconds=0.8)
    second = _harmonic_tone(329.63, sr=sr, seconds=0.8)
    x = np.concatenate([first, second])
    starts = [int(0.02 * sr), int(0.25 * sr), int(0.82 * sr), len(x) + 10]
    batch = hc._pitch_candidates_batch(
        x, sr, starts, fmin_midi=40, fmax_midi=88, top_k=2)
    single = [hc._pitch_candidates(
        x, sr, start, fmin_midi=40, fmax_midi=88, top_k=2)
        for start in starts]
    assert batch == single
    assert batch[0] and batch[0][0][0] in (57, 45, 69)
    assert batch[3] == []


def test_transcribe_notes_returns_expected_schema_and_pitch():
    sr = 22050
    x = _harmonic_tone(220.0, sr=sr, seconds=1.2)  # A3 = MIDI 57
    result = hc.transcribe_notes(
        x, sr=sr, bpm=120.0, duration=1.2, max_onsets=50,
        fmin_midi=40, fmax_midi=88, top_k=2, instrument="guitar",
    )
    assert result["duration"] == pytest.approx(1.2, abs=1e-3)
    assert result["sampleRate"] == sr
    assert result["bpm"] == 120.0
    assert result["instrument"] == "guitar"
    assert result["notes"], "expected at least one detected note"
    first = result["notes"][0]
    assert set(first) >= {
        "pitch", "time", "end", "duration", "velocity",
        "confidence", "rank", "instrument",
    }
    assert abs(first["pitch"] - 57) <= 12
    assert 0.0 <= first["time"] <= 1.2
    assert first["end"] >= first["time"]


def test_transcribe_stem_maps_guitar_and_bass_tab():
    sr = 22050
    guitar = _harmonic_tone(220.0, sr=sr, seconds=1.2)
    rows = hc.transcribe_stem(
        guitar, instrument="guitar", sr=sr, bpm=120.0, duration=1.2,
        max_onsets=30, max_notes=25, min_confidence=0.25,
    )
    assert rows
    assert len(rows) <= 25
    assert all(1 <= row["string"] <= 6 for row in rows)
    assert all(0 <= row["fret"] <= 22 for row in rows)
    assert all(40 <= row["pitch"] <= 88 for row in rows)
    assert rows == sorted(rows, key=lambda r: (r["start"], r["pitch"]))

    bass = _harmonic_tone(65.41, sr=sr, seconds=1.2)  # C2 ~ MIDI 36
    bass_rows = hc.transcribe_stem(
        bass, instrument="bass", sr=sr, bpm=120.0, duration=1.2,
        max_onsets=30, max_notes=25, min_confidence=0.25,
    )
    assert bass_rows
    assert all(1 <= row["string"] <= 6 for row in bass_rows)
    assert all(28 <= row["pitch"] <= 60 for row in bass_rows)

    synth_rows = hc.transcribe_stem(
        guitar, instrument="electronic", sr=sr, bpm=120.0, duration=1.2,
        max_onsets=30, max_notes=25, min_confidence=0.25,
    )
    assert synth_rows
    assert all(row["source"] == "electronic-stem" for row in synth_rows)
    assert all(28 <= row["pitch"] <= 96 for row in synth_rows)


def test_note_evidence_supports_harmonic_stack_and_rejects_unrelated_pitch():
    sr = 22050
    x = _harmonic_tone(220.0, sr=sr, seconds=0.8, harmonics=4)
    supported = hc.note_evidence(x, sr, 0.0, 57)
    rejected = hc.note_evidence(x, sr, 0.0, 75)
    assert supported["supported"] is True
    assert supported["salience"] > rejected["salience"]
    assert rejected["supported"] is False
    with pytest.raises(ValueError):
        hc.note_evidence(x, sr, -1.0, 57)
    with pytest.raises(ValueError):
        hc.note_evidence(x, sr, 0.0, 200)


def test_map_tab_notes_transposes_and_rejects_bad_tuning():
    rows = hc.map_tab_notes(
        [{"pitch": 60, "start": 0.0, "end": 0.4},
         {"pitch": 30, "start": 0.1, "end": 0.5}],
        hc.GUITAR_TUNING,
    )
    assert rows[0]["string"] == 2 and rows[0]["fret"] == 1
    assert 40 <= rows[1]["pitch"] <= 64
    with pytest.raises(ValueError):
        hc.map_tab_notes([{"pitch": 60}], [40])
    with pytest.raises(ValueError):
        hc.map_tab_notes([{"pitch": 200}], hc.GUITAR_TUNING)
    with pytest.raises(ValueError):
        hc.transcribe_stem(np.zeros(2205, dtype=np.float32), instrument="violin")


def test_guitar_extra_candidate_requires_own_fundamental_attack(monkeypatch):
    # Simulate the comb picking G#4 plus a C#4 fifth ghost; only the pitch with
    # an actual fundamental attack should survive the secondary-candidate gate.
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    x = (0.35 * np.sin(2 * np.pi * 415.3 * t)).astype(np.float32)
    monkeypatch.setattr(
        hc, "detect_onsets",
        lambda arr, rate, max_onsets=1400: ([0.1], np.ones(100, dtype=np.float32)))
    monkeypatch.setattr(
        hc, "_pitch_candidates_batch",
        lambda *args, **kwargs: [[(68, 1.0), (61, 0.95)]])
    plain = hc.transcribe_notes(
        x, sr=sr, instrument="guitar", top_k=2,
        extra_candidate_conf=0.5, max_notes_per_onset=2)
    assert sorted(n["pitch"] for n in plain["notes"]) == [61, 68]
    gated = hc.transcribe_notes(
        x, sr=sr, instrument="guitar", top_k=2,
        extra_candidate_conf=0.5, max_notes_per_onset=2,
        min_candidate_fundamental_rise=1.25,
        min_candidate_fundamental_ratio=0.25)
    assert [n["pitch"] for n in gated["notes"]] == [68]
