"""Instrument-agnostic polyphonic transcription backend (Basic Pitch ONNX).

Reference eager/ONNX inference wrapper for VeloxStudio guitar, bass and piano
stems.  The model is Spotify's Basic Pitch ICASSP 2022 network (Bittner et al.,
"A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and
Multipitch Estimation"), distributed under Apache-2.0 (see
``tools/music/LICENSE-basic-pitch``).

Weights default to ``<repo>/data/model/music/basic_pitch/nmp.onnx`` (override
``VELOX_MUSIC_MODEL_ROOT`` or ``VELOX_BASIC_PITCH_MODEL``).  The ONNX graph is
the original ICASSP 2022 export; this module implements the STFT framing,
activation decoding, guitar harmonic/ringing suppression, and release-tail
trimming around it.

**Status: reference backend.**  It lives in ``tools/music/`` alongside the
other unoptimized models (drum TCN) and requires ``onnxruntime`` at runtime.
Callers should fall back to the deterministic harmonic-comb tracker when the
model or ``onnxruntime`` is unavailable.
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

RATE = 22050
HOP = 256
STEP = HOP / RATE
WINDOW = 43844
MARGIN = 16
FRAMES = 140
PITCH_MIN = 21
PITCH_MAX = 108
MODEL_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = Path(
    os.environ.get("VELOX_MUSIC_MODEL_ROOT")
    or _REPO_ROOT / "data" / "model" / "music"
).expanduser()
MODEL_PATH = Path(
    os.environ.get("VELOX_BASIC_PITCH_MODEL")
    or _MODEL_ROOT / "basic_pitch" / "nmp.onnx"
).expanduser()

_INPUT_NAME = "serving_default_input_2:0"
_OUTPUT_NAMES = ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"]
_THREAD_LOCAL = threading.local()

INSTRUMENTS = {
    "guitar": {"low": 40, "high": 88, "guitar": True, "min_confidence": 0.0},
    "bass": {"low": 28, "high": 60, "guitar": False, "min_confidence": 0.5},
    "piano": {"low": PITCH_MIN, "high": PITCH_MAX, "guitar": False, "min_confidence": 0.0},
    "electronic": {"low": 28, "high": 96, "guitar": False, "min_confidence": 0.0},
}


def available() -> bool:
    """Best-effort check for an importable runtime and the ONNX weights."""
    try:
        if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size < 100_000:
            return False
    except OSError:
        return False
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


# NOTE (yiakwy) : remove onnx rt and use veloxVoice
# NOTE (yiakwy) : 1.8M model capable running in CPU side
def _session():
    """Return a thread-local ONNX Runtime session for the Basic Pitch graph."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is not None:
        return session
    import onnxruntime as ort

    raw_threads = os.environ.get("VELOX_BASIC_PITCH_THREADS", "").strip()
    if raw_threads:
        threads = int(raw_threads)
    else:
        # The graph is small and launched once per 140-frame window; several
        # threads per stem let batched windows scale on CPU hosts (8 threads
        # on a 20-core GB10, fewer on smaller machines).
        threads = min(8, max(1, (os.cpu_count() or 4) // 2))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(16, threads))
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    available_providers = set(ort.get_available_providers())
    device_pref = os.environ.get("VELOX_BASIC_PITCH_DEVICE", "auto").strip().lower()
    use_cuda = (device_pref in ("auto", "cuda", "gpu") or
                device_pref.startswith("cuda:"))
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if use_cuda and "CUDAExecutionProvider" in available_providers
                 else ["CPUExecutionProvider"])
    try:
        session = ort.InferenceSession(str(MODEL_PATH), opts, providers=providers)
    except Exception:
        if providers == ["CPUExecutionProvider"]:
            raise
        # Optional GPU EP unavailable at runtime: keep the Studio lane alive
        # on the CPU fallback.
        session = ort.InferenceSession(
            str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    _THREAD_LOCAL.session = session
    return session


def _decode_audio(source, sr: int = RATE) -> np.ndarray:
    """Decode a path or validate a mono waveform at 22.05 kHz float32."""
    from veloxvoice.audio.music.harmonic_comb import decode_mono, resample_pcm

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"audio file does not exist or is empty: {path}")
        samples = decode_mono(path, RATE)
    else:
        samples = np.asarray(source, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(f"audio must be 1-D mono, got shape {samples.shape}")
        rate = int(sr)
        if rate != RATE:
            samples = resample_pcm(samples, rate, RATE)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        return samples
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains NaN/Inf")
    return samples


def _activations(samples: np.ndarray, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    """Run Basic Pitch in frame-aligned windows; return (note, onset) grids."""
    low = max(PITCH_MIN, int(low))
    high = min(PITCH_MAX, int(high))
    if high <= low:
        raise ValueError(f"invalid pitch range: {low}..{high}")
    session = _session()
    frames = int((len(samples) + HOP - 1) // HOP)
    if frames <= 0:
        empty = np.zeros((0, high - low + 1), dtype=np.float32)
        return empty, empty
    notes = np.empty((2, frames, high - low + 1), dtype=np.float32)
    raw_batch = os.environ.get("VELOX_BASIC_PITCH_BATCH", "16").strip() or "16"
    try:
        batch_size = max(1, int(raw_batch))
    except ValueError:
        batch_size = 16
    starts = list(range(0, frames, FRAMES))
    batch = np.zeros((batch_size, WINDOW, 1), dtype=np.float32)
    for base in range(0, len(starts), batch_size):
        chunk = starts[base:base + batch_size]
        inp = batch[:len(chunk)]
        inp.fill(0.0)
        for j, window_start in enumerate(chunk):
            offset = (window_start - MARGIN) * HOP
            left = max(-offset, 0)
            right = min(WINDOW, len(samples) - offset)
            if right > left:
                inp[j, left:right, 0] = samples[offset + left:offset + right]
        block = session.run(_OUTPUT_NAMES, {_INPUT_NAME: inp})
        for j, window_start in enumerate(chunk):
            count = min(FRAMES, frames - window_start)
            if count <= 0:
                continue
            for k, values in enumerate(block):
                notes[k, window_start:window_start + count] = (
                    values[j, MARGIN:MARGIN + count,
                           low - PITCH_MIN:high - PITCH_MIN + 1]
                )
    return notes[0], notes[1]


def _attacks(notes: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for note in notes:
        if not groups or note["time"] - groups[-1][0]["time"] > 0.047:
            groups.append([])
        groups[-1].append(note)
    return groups


def _rapid_passages(groups: list[list[dict]]):
    """Yield runs of mostly single, closely spaced attacks (guitar context)."""
    start = 0
    for end in range(1, len(groups) + 1):
        if end < len(groups):
            gap = groups[end][0]["time"] - groups[end - 1][0]["time"]
            if (gap <= 0.245
                    and groups[end][0]["time"] - groups[start][0]["time"] < 4.0):
                continue
        run = groups[start:end]
        if len(run) >= 6 and sum(len(g) > 1 for g in run) <= len(run) * 0.2:
            yield run
        start = end


def _merge_ringing(notes: list[dict], samples: np.ndarray) -> list[dict]:
    """Suppress a ringing string re-triggered by another string's attack.

    In largely arpeggiated passages, verify a secondary onset against the
    first two partials in adjacent 80 ms windows; dense strums can mask them,
    so keep the model's decisions there.
    """
    groups = _attacks(notes)
    prior: dict[int, dict] = {}
    result: list[dict] = []
    half = int(0.08 * RATE)
    window = np.hanning(half)
    for i, group in enumerate(groups):
        loudest = max(n["confidence"] for n in group)
        nearby = groups[max(0, i - 8):i + 9]
        sparse = sum(len(g) == 1 for g in nearby) > len(nearby) / 2
        for note in group:
            pitch = note["midi"]
            prev = prior.get(pitch)
            center = round(note["time"] * RATE)
            if (sparse and prev and note["time"] - prev["end"] < 0.08
                    and note["confidence"] < loudest - 0.05
                    and half <= center <= len(samples) - half):
                pair = samples[center - half:center + half].reshape(2, half) * window
                spectrum = abs(np.fft.rfft(pair, n=4096))
                fundamental = 440.0 * 2 ** ((pitch - 69) / 12.0) * 4096 / RATE
                indices = np.rint([fundamental, 2 * fundamental]).astype(int)
                energy = spectrum[:, indices].sum(axis=1)
                if energy[1] < 1.35 * energy[0]:
                    prev["end"] = note["end"]
                    continue
            result.append(note)
            prior[pitch] = note
    return result


def _decode_events(
    frames: np.ndarray,
    onsets: np.ndarray,
    low: int,
    duration: float,
    *,
    guitar: bool = False,
    release_trim_s: float = 0.05,
) -> list[dict]:
    """Decode onset/frame activation grids into note events."""
    from scipy.signal import find_peaks

    notes: list[dict] = []
    for key, (pitch, onset) in enumerate(zip(frames.T, onsets.T)):
        # A sharp rise catches softer plucks where the onset head is uncertain.
        rise = pitch - np.pad(pitch, (4, 0))[:-4]
        strength = np.maximum(onset, rise * 0.95)
        if float(strength.max()) < 0.43:
            continue
        peaks, _ = find_peaks(np.pad(strength, 1), height=0.43, distance=7)
        attacks: list[int] = []
        for raw_start in peaks - 1:
            start = int(raw_start)
            before = min(pitch[max(start - 6, 0):start + 1]) if start >= 6 else 0.0
            level = max(pitch[start:start + 7])
            change = level - before
            # Other strings often excite a second onset on a ringing tail.
            if before > 0.29 and strength[start] + 0.66 * change < 0.78:
                continue
            if level < 0.31 or (strength[start] + 0.6 * change < 0.57):
                continue
            # Suppress weak octave / fifth / double-octave overtones of a
            # substantially louder lower fundamental.
            if any(key >= gap and frames[start:start + 7, key - gap].max() > level + 0.19
                   for gap in (12, 19, 24)):
                continue
            attacks.append(start)
        if not attacks:
            continue
        quiet = np.flatnonzero(
            np.convolve((pitch < 0.25).astype(int), np.ones(4, dtype=int), "valid") == 4
        )
        for i, start in enumerate(attacks):
            j = quiet.searchsorted(start + 3)
            stop = int(quiet[j]) if j < len(quiet) else len(pitch)
            if i + 1 < len(attacks):
                stop = min(stop, attacks[i + 1])
            if stop - start < 5:
                continue
            level = float(pitch[start:min(stop, start + 14)].mean())
            if level < 0.32 and not (level > 0.27 and strength[start] > 0.6):
                continue
            confidence = 0.65 * level + 0.35 * float(strength[start])
            start_time = round(float(start) * STEP + 0.009, 5)
            end_time = min(duration, float(stop) * STEP + 0.009)
            if end_time <= start_time:
                continue
            trimmed = max(start_time + 0.03, end_time - max(0.0, float(release_trim_s)))
            notes.append({
                "time": start_time,
                "end": round(trimmed, 5),
                "midi": int(key + low),
                "confidence": round(confidence, 4),
            })
    notes.sort(key=lambda n: (n["time"], n["midi"]))
    if not guitar:
        return notes

    # In a fast single-note run, an isolated octave leap can come from a
    # louder second partial; only lower it with independent model evidence.
    for prev, note, nxt in zip(notes, notes[1:], notes[2:]):
        t, pitch = note["time"], note["midi"]
        if (pitch >= low + 12 and 0.055 < t - prev["time"] < 0.24
                and 0.055 < nxt["time"] - t < 0.24
                and abs(prev["midi"] - pitch + 12) <= 4
                and abs(nxt["midi"] - pitch + 12) <= 4):
            i, k = round(t / STEP), pitch - low - 12
            if frames[i:i + 6, k].max() > 0.25 and onsets[i - 3:i + 3, k].max() > 0.48:
                note["midi"] -= 12

    # Low-confidence overtones and subharmonics on the same attack: keep quiet
    # voices only when they have substantial sustain.
    groups = _attacks(notes)
    for group in groups:
        loudest = max(n["confidence"] for n in group)
        for note in group:
            if (note["confidence"] < min(0.48, loudest - 0.18)
                    and note["end"] - note["time"] < 0.20):
                note["confidence"] = 0.0

    # In dense melodic passages an overtone may get its own attack; prefer the
    # fundamental when both pitches have support, but keep real chords.
    for run in _rapid_passages(groups):
        for group in run:
            if len(group) == 2:
                lo, hi = sorted(group, key=lambda n: n["midi"])
                if (hi["midi"] - lo["midi"] in (12, 19, 24)
                        and hi["confidence"] < lo["confidence"] + 0.08):
                    hi["confidence"] = 0.0
    return [note for note in notes if note["confidence"] > 0.0]


def transcribe(
    source,
    *,
    instrument: str = "guitar",
    sr: int = RATE,
    max_notes: int = 4000,
    release_trim_s: float = 0.05,
    merge_ringing: bool = True,
):
    """Transcribe a mono stem/recording into note event dicts.

    Returns ``None`` when the model or onnxruntime is unavailable so callers
    can fall back to the deterministic harmonic-comb tracker.
    """
    if not available():
        return None
    inst = str(instrument or "guitar").strip().lower()
    if inst not in INSTRUMENTS:
        raise ValueError(f"instrument must be one of {sorted(INSTRUMENTS)}, got {instrument!r}")
    cfg = INSTRUMENTS[inst]
    samples = _decode_audio(source, sr=sr)
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-6:
        return []
    duration = float(len(samples) / RATE)
    frames, onsets = _activations(samples, cfg["low"], cfg["high"])
    notes = _decode_events(
        frames, onsets, cfg["low"], duration,
        guitar=bool(cfg["guitar"]), release_trim_s=release_trim_s,
    )
    if merge_ringing and notes:
        notes = _merge_ringing(notes, samples)
    rows: list[dict] = []
    source_tag = f"{inst}-basic-pitch"
    min_conf = float(cfg.get("min_confidence", 0.0) or 0.0)
    kept = [n for n in notes if float(n.get("confidence", 1.0)) >= min_conf]
    for note in kept[:max(1, int(max_notes))]:
        start = max(0.0, float(note["time"]))
        end = max(start + 0.03, min(duration, float(note["end"])))
        confidence = max(0.0, min(1.0, float(note["confidence"])))
        rows.append({
            "pitch": int(note["midi"]),
            "start": round(start, 4),
            "end": round(end, 4),
            "duration": round(max(0.03, end - start), 4),
            "velocity": round(max(0.15, min(0.98, 0.35 + 0.6 * confidence)), 3),
            "confidence": round(confidence, 4),
            "instrument": inst,
            "source": source_tag,
        })
    rows.sort(key=lambda row: (row["start"], row["pitch"]))
    return rows


# Backwards-friendly alias for callers that describe stems explicitly.
transcribe_stem = transcribe
