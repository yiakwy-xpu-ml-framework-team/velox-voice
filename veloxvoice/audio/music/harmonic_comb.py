"""Dependency-light 4096-point harmonic-comb pitch tracker for studio stems.

This is the remote home of the deterministic onset + harmonic-comb

"top-2 pitch candidates" tracker that originally lived in
``velox-forge/backend/apis/music_dsp.py``.

It is intentionally conservative and validates every input so the remote
studio engine can call it safely on separated stems while the DGX agent
experiments with stronger polyphonic models (Basic Pitch / MT3 / etc.):

* :func:`transcribe_notes` – onset STFT (1024/512) followed by a 4096-point
  FFT harmonic comb (h1..h6) per onset, returning the two strongest
  non-adjacent MIDI candidates.
* :func:`note_evidence` – harmonic salience / energy for a single candidate
  note; used by ``piano_bytedance`` to adjudicate disagreements.
* :func:`map_tab_notes` – greedy string/fret assignment for guitar and bass.

Only numpy (+ scipy at call time for peak picking and shared audio I/O for
decoding) is required.  Invalid paths, empty arrays, bad sample rates and
out-of-range parameters raise ``ValueError`` instead of producing silent
garbage.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 22050
N_FFT = 4096
HOP = 512

AUDIO_SUFFIXES = {
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".opus",
    ".aif", ".aiff", ".mp4", ".mov", ".webm", ".mkv",
}

GUITAR_TUNING = [64, 59, 55, 50, 45, 40]   # high -> low: e B G D A E
BASS_TUNING = [48, 43, 38, 33, 28, 23]     # six-string bass: C G D A E B

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate_audio_path(path: Path | str, *, suffixes: set[str] | None = None) -> Path:
    if path is None:
        raise ValueError("audio path is required")
    value = Path(path)
    if not value.exists():
        raise ValueError(f"audio file does not exist: {value}")
    if not value.is_file():
        raise ValueError(f"audio path is not a file: {value}")
    if value.stat().st_size <= 0:
        raise ValueError(f"audio file is empty: {value}")
    allowed = suffixes or AUDIO_SUFFIXES
    if value.suffix.lower() not in allowed:
        raise ValueError(
            f"unsupported audio suffix {value.suffix!r}; expected one of {sorted(allowed)}"
        )
    return value


def validate_signal(x, sr: int = SR) -> tuple[np.ndarray, int]:
    if x is None:
        raise ValueError("audio signal is required")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"audio signal must be 1-D mono, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("audio signal is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio signal contains NaN/Inf")
    try:
        rate = int(sr)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid sample rate: {sr!r}") from exc
    if rate < 4000 or rate > 192000:
        raise ValueError(f"sample rate out of range (4000..192000): {rate}")
    return arr, rate


def validate_bpm(bpm) -> float | None:
    if bpm is None:
        return None
    try:
        value = float(bpm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid bpm: {bpm!r}") from exc
    if not math.isfinite(value) or value < 20.0 or value > 300.0:
        raise ValueError(f"bpm out of range (20..300): {bpm!r}")
    return value


def validate_duration(duration) -> float | None:
    if duration is None:
        return None
    try:
        value = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid duration: {duration!r}") from exc
    if not math.isfinite(value) or value <= 0.0 or value > 7200.0:
        raise ValueError(f"duration out of range (0..7200s): {duration!r}")
    return value


# ---------------------------------------------------------------------------
# decoding / STFT / onset detection
# ---------------------------------------------------------------------------
def decode_mono(source, sr: int = SR, *, max_seconds: float | None = None) -> np.ndarray:
    """Decode an audio path to mono float32 via ffmpeg (soundfile fallback)."""
    import subprocess

    target = int(sr)
    cmd = ["ffmpeg", "-v", "error"]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-i", str(source), "-ac", "1", "-ar", str(target),
            "-f", "f32le", "-"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, check=True,
                              timeout=600)
        return np.frombuffer(proc.stdout, dtype=np.float32)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
            FileNotFoundError):
        import soundfile as sf
        from scipy.signal import resample_poly

        data, rate = sf.read(str(source), dtype="float32", always_2d=True)
        pcm = data.mean(axis=1)
        if int(rate) != target:
            g = math.gcd(int(rate), target)
            pcm = resample_poly(pcm, target // g, int(rate) // g)
        if max_seconds is not None:
            pcm = pcm[: int(max_seconds * target)]
        return pcm.astype(np.float32)


def resample_pcm(x, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample mono float PCM with scipy's rational polyphase filter."""
    from scipy.signal import resample_poly

    arr = np.asarray(x, dtype=np.float32)
    if int(orig_sr) == int(target_sr):
        return arr
    g = math.gcd(int(orig_sr), int(target_sr))
    return resample_poly(
        arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)


def decode_audio(path: Path | str, sr: int = SR) -> np.ndarray:
    source = validate_audio_path(path)
    rate = int(sr)
    if rate < 4000 or rate > 192000:
        raise ValueError(f"sample rate out of range: {rate}")
    try:
        data = decode_mono(source, rate)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"audio decode failed for {source.name}: {exc}") from exc
    arr, _ = validate_signal(data, rate)
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr.astype(np.float32)


def _stft_mag(x: np.ndarray, n_fft: int = 1024, hop: int = HOP) -> np.ndarray:
    arr, _ = validate_signal(x)
    if n_fft < 64 or n_fft & (n_fft - 1):
        raise ValueError(f"n_fft must be a power of two >= 64: {n_fft}")
    if hop < 1 or hop > n_fft:
        raise ValueError(f"hop must be in 1..n_fft: {hop}")
    window = np.hanning(n_fft).astype(np.float32)
    pad = n_fft // 2
    y = np.pad(arr, (pad, pad))
    frames = max(1, 1 + (len(y) - n_fft) // hop)
    out = np.empty((n_fft // 2 + 1, frames), dtype=np.float32)
    chunk = 256
    offsets = np.arange(n_fft)
    for start in range(0, frames, chunk):
        end = min(frames, start + chunk)
        idx = np.arange(start, end)[:, None] * hop + offsets[None, :]
        idx = np.clip(idx, 0, len(y) - 1)
        spec = np.fft.rfft(y[idx] * window, axis=1)
        out[:, start:end] = np.abs(spec).astype(np.float32).T
    return out


def detect_onsets(
    x,
    sr: int = SR,
    *,
    max_onsets: int = 1400,
    fps_hop: int = 512,
) -> tuple[list[float], np.ndarray]:
    arr, rate = validate_signal(x, sr)
    if not isinstance(max_onsets, int) or max_onsets < 1 or max_onsets > 5000:
        raise ValueError(f"max_onsets out of range (1..5000): {max_onsets!r}")
    n_fft, hop = 1024, int(fps_hop)
    mag = _stft_mag(arr, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    mask = (freqs >= 45.0) & (freqs <= 5000.0)
    log_mag = np.log1p(mag[mask] * 6.0)
    flux = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1])).sum(axis=0)
    flux = np.convolve(flux, np.ones(3) / 3.0, mode="same")
    peak = float(flux.max()) if flux.size else 0.0
    if peak <= 0:
        return [], flux
    flux = flux / peak
    fps = rate / hop
    try:
        from scipy.signal import find_peaks
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("scipy is required for onset detection") from exc
    peaks, _ = find_peaks(
        flux,
        height=0.055,
        prominence=0.035,
        distance=max(1, int(round(0.055 * fps))),
    )
    if len(peaks) > max_onsets:
        strengths = flux[peaks]
        keep = np.argsort(strengths)[-max_onsets:]
        peaks = np.sort(peaks[keep])
    times = [round(float(p) / fps, 4) for p in peaks]
    return times, flux


# ---------------------------------------------------------------------------
# harmonic comb
# ---------------------------------------------------------------------------
HARMONIC_WEIGHTS = ((1, 1.0), (2, 0.82), (3, 0.62), (4, 0.5), (5, 0.38), (6, 0.28))


_SALIENCE_WINDOW = 41
_SALIENCE_HALF = _SALIENCE_WINDOW // 2


def _salience_batch(chunks: np.ndarray) -> np.ndarray:
    """Vectorized log-magnitude salience with a 41-bin moving-average floor.

    The old per-onset reference used ``np.log1p(mag * 12)`` followed by a
    width-41 zero-padded moving average.  We compute the same floor with a
    cumulative sum; this avoids an O(bins * 41) convolution per onset and lets
    ``transcribe_notes`` process a whole batch of onset windows in one FFT.
    """
    chunks = np.asarray(chunks, dtype=np.float32)
    if chunks.ndim == 1:
        chunks = chunks[None, :]
    n_fft = chunks.shape[1]
    window = np.hanning(n_fft).astype(np.float32)
    mag = np.abs(np.fft.rfft(chunks * window, axis=1)).astype(np.float32)
    logmag = np.log1p(mag * 12.0)
    padded = np.pad(logmag, ((0, 0), (_SALIENCE_HALF, _SALIENCE_HALF)),
                    mode="constant")
    cs = np.concatenate(
        [np.zeros((padded.shape[0], 1), dtype=np.float64),
         np.cumsum(padded, axis=1, dtype=np.float64)],
        axis=1,
    )
    bins = logmag.shape[1]
    baseline = (cs[:, _SALIENCE_WINDOW:_SALIENCE_WINDOW + bins] - cs[:, :bins])
    baseline /= float(_SALIENCE_WINDOW)
    return np.maximum(0.0, logmag - baseline.astype(np.float32)).astype(np.float32)


def _salience_spectrum(chunk: np.ndarray) -> np.ndarray:
    return _salience_batch(np.asarray(chunk, dtype=np.float32)[None, :])[0]


@lru_cache(maxsize=32)
def _harmonic_tables(rate: int, n_fft: int, fmin_midi: int, fmax_midi: int):
    """Precompute static harmonic-comb sample indices for one pitch range.

    ``transcribe_notes`` evaluates the same 60 MIDI bins at every onset; doing
    the ``np.round`` / ``np.clip`` index arithmetic once per (rate, n_fft,
    range) removes thousands of tiny temporary arrays from the hot loop.
    """
    midis = np.arange(fmin_midi, fmax_midi + 1, dtype=np.int32)
    f0s = 440.0 * np.power(2.0, (midis - 69) / 12.0)
    df = float(rate) / float(n_fft)
    last = n_fft // 2
    tables = []
    for harmonic, weight in HARMONIC_WEIGHTS:
        freqs = f0s * harmonic
        valid = freqs < (rate / 2.0 - 100.0)
        base = np.clip(np.round(freqs / df).astype(np.int32), 1,
                       max(1, last - 2))
        tables.append((
            float(weight),
            valid,
            np.clip(base - 1, 0, last),
            base,
            np.clip(base + 1, 0, last),
            np.clip(base + 2, 0, last),
        ))
    return midis, tuple(tables)


def _signal_light(x, sr: int = SR) -> tuple[np.ndarray, int]:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"audio signal must be 1-D mono, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("audio signal is empty")
    rate = int(sr)
    if rate < 4000 or rate > 192000:
        raise ValueError(f"sample rate out of range (4000..192000): {rate}")
    return arr, rate


def pitch_candidates(
    x,
    sr: int,
    start: int,
    n_fft: int = N_FFT,
    fmin_midi: int = 33,
    fmax_midi: int = 92,
    top_k: int = 2,
) -> list[tuple[int, float]]:
    """Top-k (midi, relative confidence) candidates at one onset frame."""
    arr, rate = validate_signal(x, sr)
    return _pitch_candidates(arr, rate, start, n_fft, fmin_midi, fmax_midi, top_k)


def _pitch_candidates(
    x,
    sr: int,
    start: int,
    n_fft: int = N_FFT,
    fmin_midi: int = 33,
    fmax_midi: int = 92,
    top_k: int = 2,
) -> list[tuple[int, float]]:
    arr, rate = x, int(sr)
    if not isinstance(start, (int, np.integer)) or start < 0:
        raise ValueError(f"start frame must be >= 0, got {start!r}")
    if start >= len(arr):
        return []
    if fmin_midi < 12 or fmax_midi > 120 or fmax_midi <= fmin_midi:
        raise ValueError(f"invalid midi range: {fmin_midi}..{fmax_midi}")
    if not isinstance(top_k, int) or top_k < 1 or top_k > 8:
        raise ValueError(f"top_k out of range (1..8): {top_k!r}")
    if n_fft < 512 or n_fft & (n_fft - 1):
        raise ValueError(f"n_fft must be a power of two >= 512: {n_fft}")

    chunk = arr[start:start + n_fft]
    if len(chunk) < n_fft:
        chunk = np.pad(chunk, (0, n_fft - len(chunk)))
    salience = _salience_spectrum(chunk)
    midis, tables = _harmonic_tables(rate, n_fft, fmin_midi, fmax_midi)
    scores = np.zeros(len(midis), dtype=np.float64)
    for weight, valid, i_m1, i_0, i_p1, i_p2 in tables:
        local = np.maximum.reduce([
            salience[i_m1], salience[i_0], salience[i_p1], salience[i_p2],
        ])
        scores += np.where(valid, weight * local, 0.0)
    if scores.max() <= 1e-6:
        return []
    return _pick_candidates(scores, midis, top_k)


def _pick_candidates(scores: np.ndarray, midis: np.ndarray,
                     top_k: int) -> list[tuple[int, float]]:
    order = np.argsort(scores)[::-1]
    picked: list[tuple[int, float]] = []
    top = float(scores[order[0]])
    for i in order:
        midi = int(midis[i])
        if any(abs(midi - p) < 2 for p, _ in picked):
            continue
        picked.append((midi, float(scores[i] / top)))
        if len(picked) >= top_k:
            break
    return picked


def _pitch_candidates_batch(
    x: np.ndarray,
    sr: int,
    starts: list[int],
    n_fft: int = N_FFT,
    fmin_midi: int = 33,
    fmax_midi: int = 92,
    top_k: int = 2,
) -> list[list[tuple[int, float]]]:
    """Batched version of :func:`_pitch_candidates` for ordered onsets.

    One FFT processes up to 128 onset windows at once; candidate scoring and
    selection follow exactly the same rules as the single-frame function.
    """
    arr = np.asarray(x, dtype=np.float32)
    rate = int(sr)
    if fmin_midi < 12 or fmax_midi > 120 or fmax_midi <= fmin_midi:
        raise ValueError(f"invalid midi range: {fmin_midi}..{fmax_midi}")
    if not isinstance(top_k, int) or top_k < 1 or top_k > 8:
        raise ValueError(f"top_k out of range (1..8): {top_k!r}")
    if n_fft < 512 or n_fft & (n_fft - 1):
        raise ValueError(f"n_fft must be a power of two >= 512: {n_fft}")
    midis, tables = _harmonic_tables(rate, n_fft, fmin_midi, fmax_midi)
    out: list[list[tuple[int, float]]] = [[] for _ in starts]
    valid_positions = [
        i for i, start in enumerate(starts)
        if isinstance(start, (int, np.integer)) and start >= 0 and start < len(arr)
    ]
    if not valid_positions:
        return out
    offsets = np.arange(n_fft, dtype=np.int64)
    last = len(arr) - 1
    chunk = 128
    for base in range(0, len(valid_positions), chunk):
        positions = valid_positions[base:base + chunk]
        starts_arr = np.asarray([int(starts[i]) for i in positions], dtype=np.int64)
        idx = starts_arr[:, None] + offsets[None, :]
        mask = idx <= last
        chunks = (arr[np.minimum(idx, last)] * mask).astype(np.float32)
        salience = _salience_batch(chunks)
        scores = np.zeros((len(positions), len(midis)), dtype=np.float64)
        for weight, valid, i_m1, i_0, i_p1, i_p2 in tables:
            local = np.maximum.reduce([
                salience[:, i_m1], salience[:, i_0],
                salience[:, i_p1], salience[:, i_p2],
            ])
            scores += np.where(valid[None, :], weight * local, 0.0)
        row_max = scores.max(axis=1) if scores.size else np.zeros(len(positions))
        for row, pos in enumerate(positions):
            if row_max[row] <= 1e-6:
                continue
            out[pos] = _pick_candidates(scores[row], midis, top_k)
    return out


def note_evidence(x, sr: int, start_s: float, pitch: int, *,
                  global_rms: float | None = None) -> dict:
    """Audio evidence for one candidate note (used for piano validation).

    Callers scoring many notes against one array can pass the precomputed
    ``global_rms`` to avoid an O(len(audio)) scan per note.
    """
    arr, rate = _signal_light(x, sr)
    try:
        t = float(start_s)
        p = int(round(float(pitch)))
    except (TypeError, ValueError) as exc:
        raise ValueError("start_s and pitch must be numeric") from exc
    if not math.isfinite(t) or t < 0 or p < 12 or p > 120:
        raise ValueError(f"invalid note evidence query: start={start_s!r} pitch={pitch!r}")
    start = max(0, int(round((t + 0.012) * rate)))
    if start >= len(arr):
        return {"salience": 0.0, "onset": 0.0, "rms": 0.0, "supported": False}
    chunk = arr[start:start + N_FFT]
    if len(chunk) < N_FFT:
        chunk = np.pad(chunk, (0, N_FFT - len(chunk)))
    salience = _salience_spectrum(chunk)
    df = rate / float(N_FFT)
    f0 = 440.0 * 2.0 ** ((p - 69) / 12.0)
    total, weights = 0.0, 0.0
    last = len(salience) - 1
    for harmonic, weight in HARMONIC_WEIGHTS[:4]:
        freq = f0 * harmonic
        if freq >= rate / 2.0 - 100.0:
            continue
        idx = int(round(freq / df))
        local = float(np.max(salience[np.clip(idx - 1, 0, last):np.clip(idx + 2, 0, last) + 1]))
        total += weight * local
        weights += weight
    harmonic_score = total / max(1e-9, weights)
    # Short-window RMS near the onset, relative to the global RMS.
    near = arr[max(0, start - 128):min(len(arr), start + 2048)]
    rms = float(np.sqrt(np.mean(np.square(near)))) if near.size else 0.0
    if global_rms is None:
        global_rms = float(np.sqrt(np.mean(np.square(arr)))) or 1e-9
    else:
        global_rms = float(global_rms) or 1e-9
    return {
        "salience": round(harmonic_score, 4),
        "rms": round(rms / global_rms, 4),
        "onset": round(min(1.0, rms / max(1e-9, global_rms * 2.5)), 4),
        "supported": bool(harmonic_score >= 0.30),
    }


# ---------------------------------------------------------------------------
# transcription
# ---------------------------------------------------------------------------
def _onset_fundamental_strength(x: np.ndarray, rate: int, start: int,
                                pitch: int, window: int = 1024) -> float:
    """Magnitude of a pitch's fundamental near an onset (short Hann FFT)."""
    if x is None or len(x) == 0 or start < 0 or start >= len(x):
        return 0.0
    seg = np.asarray(x[start:start + window], dtype=np.float32)
    if seg.size < window:
        seg = np.pad(seg, (0, window - seg.size))
    if not np.any(seg):
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(window).astype(np.float32),
                              n=8192))
    f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    df = float(rate) / 8192.0
    center = int(round(f0 / df))
    lo = max(1, center - 1)
    hi = min(len(spec), center + 2)
    if hi <= lo:
        return 0.0
    return float(spec[lo:hi].max() / max(1, seg.size))


def transcribe_notes(
    source,
    *,
    sr: int = SR,
    bpm: float | None = None,
    duration: float | None = None,
    max_onsets: int = 1400,
    fmin_midi: int = 33,
    fmax_midi: int = 92,
    top_k: int = 2,
    instrument: str | None = None,
    min_onset_flux: float = 0.0,
    extra_candidate_conf: float = 0.42,
    skip_octave_candidates: bool = False,
    max_notes_per_onset: int = 2,
    min_candidate_fundamental_rise: float = 0.0,
    min_candidate_fundamental_ratio: float = 0.0,
) -> dict:
    """Detect note events (seconds) using onset + 4096-point harmonic comb."""
    rate = int(sr)
    bpm_value = validate_bpm(bpm)
    duration_value = validate_duration(duration)
    if isinstance(source, (str, Path)):
        arr = decode_audio(source, rate)
    else:
        arr, rate = validate_signal(source, rate)
    actual_duration = (
        round(len(arr) / float(rate), 3) if duration_value is None else float(duration_value)
    )
    onset_times, flux = detect_onsets(arr, rate, max_onsets=max_onsets)
    if not onset_times:
        return {"notes": [], "duration": actual_duration, "onsets": [], "sampleRate": rate,
                "bpm": bpm_value, "instrument": instrument}
    fps = rate / 512.0
    if min_onset_flux and min_onset_flux > 0.0:
        kept_onsets = []
        for t in onset_times:
            frame = min(len(flux) - 1, max(0, int(round(float(t) * fps))))
            if float(flux[frame]) >= float(min_onset_flux):
                kept_onsets.append(t)
        onset_times = kept_onsets
        if not onset_times:
            return {"notes": [], "duration": actual_duration, "onsets": [], "sampleRate": rate,
                    "bpm": bpm_value, "instrument": instrument}
    notes: list[dict] = []
    min_rise = max(0.0, float(min_candidate_fundamental_rise or 0.0))
    min_ratio = max(0.0, float(min_candidate_fundamental_ratio or 0.0))
    starts = [max(0, int(round((t + 0.012) * rate))) for t in onset_times]
    candidates_batch = _pitch_candidates_batch(
        arr, rate, starts, fmin_midi=fmin_midi, fmax_midi=fmax_midi, top_k=top_k,
    )
    for i, t in enumerate(onset_times):
        next_t = onset_times[i + 1] if i + 1 < len(onset_times) else min(actual_duration, t + 0.8)
        length = max(0.09, min(1.1, next_t - t))
        candidates = candidates_batch[i]
        if not candidates:
            continue
        frame = min(len(flux) - 1, int(round(t * fps)))
        flux_value = float(flux[frame] if 0 <= frame < len(flux) else 0.5)
        velocity = float(np.clip(0.45 + 0.5 * flux_value, 0.3, 0.98))
        accepted_pitches: list[int] = []
        top_post = None
        for rank, (pitch, confidence) in enumerate(candidates):
            if len(accepted_pitches) >= max(1, int(max_notes_per_onset)):
                break
            if rank > 0 and confidence < float(extra_candidate_conf):
                continue
            if rank > 0 and skip_octave_candidates and any(
                    abs(int(pitch) - int(prev)) % 12 == 0 for prev in accepted_pitches):
                continue
            if rank > 0 and (min_rise > 0.0 or min_ratio > 0.0):
                # Reject harmonic/fifth ghosts and ringing tails of the
                # previous note: a secondary chord tone must have its own
                # fundamental attack at this onset and be reasonably loud
                # relative to the primary note.
                s0 = starts[i]
                post = _onset_fundamental_strength(arr, rate, s0, int(pitch))
                pre = _onset_fundamental_strength(
                    arr, rate, max(0, s0 - 1024), int(pitch))
                if top_post is None:
                    top_post = _onset_fundamental_strength(
                        arr, rate, s0, int(candidates[0][0]))
                rise = post / (pre + 1e-9)
                ratio = post / (top_post + 1e-9)
                if (min_rise > 0.0 and rise < min_rise) or (
                        min_ratio > 0.0 and ratio < min_ratio):
                    continue
            accepted_pitches.append(int(pitch))
            row = {
                "pitch": int(pitch),
                "time": round(float(t), 4),
                "end": round(float(min(actual_duration, t + length)), 4),
                "duration": round(float(length), 4),
                "velocity": round(velocity if rank == 0 else velocity * 0.7, 3),
                "confidence": round(float(confidence), 3),
                "rank": rank,
            }
            if instrument:
                row["instrument"] = instrument
            notes.append(row)
    return {
        "notes": notes,
        "duration": actual_duration,
        "onsets": onset_times,
        "sampleRate": rate,
        "bpm": bpm_value,
        "instrument": instrument,
    }


def map_tab_notes(
    notes: list[dict],
    tuning: list[int] | tuple[int, ...],
    max_fret: int = 22,
) -> list[dict]:
    """Assign string/fret playable positions (1-based string from the top)."""
    if not isinstance(notes, list):
        raise ValueError("notes must be a list of note dicts")
    if not isinstance(tuning, (list, tuple)) or not (2 <= len(tuning) <= 8):
        raise ValueError("tuning must be a list of 2..8 open-string MIDI pitches")
    try:
        open_pitches = [int(round(float(v))) for v in tuning]
    except (TypeError, ValueError) as exc:
        raise ValueError("tuning must contain numeric MIDI pitches") from exc
    if any(p < 0 or p > 127 for p in open_pitches):
        raise ValueError("tuning pitches must be in 0..127")
    if not isinstance(max_fret, int) or max_fret < 1 or max_fret > 36:
        raise ValueError(f"max_fret out of range (1..36): {max_fret!r}")
    low, high = min(open_pitches), max(open_pitches) + max_fret
    out = []
    for note in notes:
        if not isinstance(note, dict) or "pitch" not in note:
            raise ValueError("each note must be a dict with a pitch field")
        pitch = int(round(float(note["pitch"])))
        if pitch < 0 or pitch > 127:
            raise ValueError(f"note pitch out of range: {note['pitch']!r}")
        while pitch < low:
            pitch += 12
        while pitch > high:
            pitch -= 12
        candidates = []
        for index, open_pitch in enumerate(open_pitches):
            fret = pitch - open_pitch
            if 0 <= fret <= max_fret:
                candidates.append((fret, abs(index - (len(open_pitches) - 1) / 2.0), index))
        if not candidates:
            candidates = [(0, 0, 0)]
        fret, _, index = min(candidates)
        out.append({**note, "pitch": pitch, "string": index + 1, "fret": int(fret)})
    return out


def transcribe_stem(
    source,
    *,
    instrument: str = "guitar",
    sr: int = SR,
    bpm: float | None = None,
    duration: float | None = None,
    max_onsets: int = 900,
    max_notes: int = 800,
    min_confidence: float = 0.38,
) -> list[dict]:
    """Transcribe a separated stem into playable notes with string/fret."""
    inst = str(instrument or "guitar").lower()
    if inst not in ("guitar", "bass", "piano", "electronic"):
        raise ValueError(
            f"instrument must be guitar|bass|piano|electronic, got {instrument!r}")
    min_fund_rise, min_fund_ratio = 0.0, 0.0
    if inst == "bass":
        fmin, fmax, tuning = 28, 60, BASS_TUNING
        # Monophonic bass line: strongest comb candidate only, with a weak
        # onset-flux floor to suppress sustain/reverb false triggers.
        top_k, extra_conf, min_flux, skip_oct = 1, 0.42, 0.15, False
    elif inst == "guitar":
        fmin, fmax, tuning = 40, 88, GUITAR_TUNING
        # Calibrated on guitar stems: reject weak onsets, reject octave ghosts
        # of an already-accepted pitch, accept a second distinct chord tone only
        # when its comb confidence is high AND its fundamental has its own
        # attack (rejects perfect-fifth harmonic ghosts and ringing tails).
        top_k, extra_conf, min_flux, skip_oct = 4, 0.80, 0.20, True
        min_fund_rise, min_fund_ratio = 1.25, 0.25
    elif inst == "electronic":
        fmin, fmax, tuning = 28, 96, None
        top_k, extra_conf, min_flux, skip_oct = 2, 0.42, 0.0, False
    else:
        fmin, fmax, tuning = 33, 96, None
        top_k, extra_conf, min_flux, skip_oct = 2, 0.42, 0.0, False
    result = transcribe_notes(
        source, sr=sr, bpm=bpm, duration=duration, max_onsets=max_onsets,
        fmin_midi=fmin, fmax_midi=fmax, top_k=top_k, instrument=inst,
        min_onset_flux=min_flux, extra_candidate_conf=extra_conf,
        skip_octave_candidates=skip_oct, max_notes_per_onset=2,
        min_candidate_fundamental_rise=min_fund_rise,
        min_candidate_fundamental_ratio=min_fund_ratio,
    )
    rows = []
    for note in result["notes"]:
        if note.get("confidence", 0.0) < min_confidence:
            continue
        row = {
            "pitch": int(note["pitch"]),
            "start": float(note["time"]),
            "end": float(note["end"]),
            "duration": float(note["duration"]),
            "velocity": float(note["velocity"]),
            "confidence": float(note["confidence"]),
            "source": f"{inst}-stem",
        }
        rows.append(row)
    rows.sort(key=lambda n: (n["start"], n["pitch"]))
    # Deduplicate same-onset octave/neighbour picks and cap the result.
    deduped = []
    seen = set()
    for row in rows:
        key = (round(row["start"], 2), int(row["pitch"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
        if len(deduped) >= max_notes:
            break
    if tuning is not None:
        deduped = map_tab_notes(deduped, tuning)
    return deduped
