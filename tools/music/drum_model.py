"""Lightweight supervised drum-onset model for VeloxStudio (VeloxVoice `studio` multi-track mode).

The model is a small dilated temporal convolutional network (TCN) over a
64-band log-mel spectrogram (22.05 kHz, 10 ms hop) that predicts frame-level
onset probabilities for kick / snare / hi-hat.  It was trained on synthetic
mixtures rendered from the isolated ``*_train.wav`` one-shots shipped with
IDMT-SMT-Drums v2; see ``tools/music/train_drum_tcn.py``.

Weights default to ``<repo>/data/model/music/drum_onset_tcn.pt`` (override
``VELOX_MUSIC_MODEL_ROOT`` or ``VELOX_DRUM_TCN_CHECKPOINT``).  Training and
download instructions: ``data/model/music/README.md``.

**Status: reference backend (not yet promoted to the JIT model tree).**  This
is an eager PyTorch implementation living in ``tools/music/`` alongside its
trainer; it supports CUDA (Hopper / DGX Spark), MPS (Mac Studio with torch) and
CPU through ``veloxvoice.runtime.device.resolve_torch_device``.  An optimized
MLX / CUDA-JIT backend must be added under ``veloxvoice/models/studio/`` (with
parity + speed gates) before promotion per
``.opencode/skills/veloxvoice-music/references/model-placement.md``.

Torch is imported lazily so CPU/MLX-only installs can still import the studio
engine and fall back to the original band-flux detector.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 22050
HOP = 220
N_FFT = 1024
N_MELS = 64
FPS = SR / HOP
CLASSES = ("kick", "snare", "hh")
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_MODEL_ROOT = Path(
    os.environ.get("VELOX_MUSIC_MODEL_ROOT")
    or _REPO_ROOT / "data" / "model" / "music"
).expanduser()
MODEL_PATH = Path(
    os.environ.get("VELOX_DRUM_TCN_CHECKPOINT")
    or _MODEL_ROOT / "drum_onset_tcn.pt"
).expanduser()
DEFAULT_THRESHOLDS = (0.92, 0.95, 0.85)
MIN_PEAK_DISTANCE_S = 0.06


def available() -> bool:
    return MODEL_PATH.is_file()


def _torch():
    try:
        import torch
    except Exception:  # pragma: no cover - optional dependency
        return None
    return torch


def _build_classes(torch):
    import torch.nn as nn

    class STFTMel(nn.Module):
        def __init__(self, sr=SR, n_fft=N_FFT, hop=HOP, n_mels=N_MELS):
            super().__init__()
            self.n_fft = n_fft
            self.hop = hop
            self.register_buffer("window", torch.hann_window(n_fft))
            n_freq = n_fft // 2 + 1
            fmin, fmax = 30.0, sr / 2.0
            mels = torch.linspace(0, 1, n_mels + 2)
            mel_lo = 2595.0 * math.log10(1 + fmin / 700.0)
            mel_hi = 2595.0 * math.log10(1 + fmax / 700.0)
            m_pts = mel_lo + (mel_hi - mel_lo) * mels
            hz = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
            freqs = torch.linspace(0, sr / 2.0, n_freq)
            fb = torch.zeros(n_mels, n_freq)
            for i in range(n_mels):
                lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
                up = (freqs - lo) / max(float(ce - lo), 1e-6)
                down = (hi - freqs) / max(float(hi - ce), 1e-6)
                fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
            self.register_buffer("fb", fb)

        def forward(self, wav):
            spec = torch.stft(
                wav, n_fft=self.n_fft, hop_length=self.hop, window=self.window,
                center=True, return_complex=True, pad_mode="reflect",
            )
            mag = spec.abs() ** 2
            mel = torch.matmul(self.fb, mag).transpose(1, 2).contiguous()
            return torch.log1p(mel * 1000.0)

    class DrumOnsetTCN(nn.Module):
        def __init__(self, n_mels=N_MELS, ch=128, n_classes=3):
            super().__init__()
            layers = []
            in_ch = n_mels
            for d in (1, 2, 4, 8, 16, 1):
                layers += [
                    nn.Conv1d(in_ch, ch, kernel_size=3, padding=d, dilation=d),
                    nn.BatchNorm1d(ch),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.1),
                ]
                in_ch = ch
            self.body = nn.Sequential(*layers)
            self.head = nn.Conv1d(ch, n_classes, kernel_size=1)

        def forward(self, x):
            return self.head(self.body(x))

    return STFTMel, DrumOnsetTCN


def _device(torch):
    pref = os.environ.get("VELOX_DRUM_DEVICE", "").strip() or "auto"
    try:
        from veloxvoice.runtime.device import resolve_torch_device
        resolved = resolve_torch_device(pref, allow_mps=True)
    except Exception:
        if pref not in ("auto", "default") and pref != "cuda":
            resolved = pref
        elif pref.startswith("cuda") and torch.cuda.is_available():
            resolved = pref
        else:
            has_mps = bool(
                getattr(torch, "backends", None) is not None
                and getattr(torch.backends, "mps", None) is not None
                and torch.backends.mps.is_available()
            )
            resolved = "mps" if has_mps and pref in ("auto", "default") else (
                "cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(resolved)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the TCN + mel frontend.  Returns ``(model, mel, device)``."""
    torch = _torch()
    if torch is None or not available():
        return None
    STFTMel, DrumOnsetTCN = _build_classes(torch)
    device = _device(torch)
    blob = torch.load(str(MODEL_PATH), map_location=device, weights_only=True)
    cfg = blob.get("config") or {}
    model = DrumOnsetTCN(
        n_mels=int(cfg.get("n_mels", N_MELS)),
        ch=int(cfg.get("ch", 128)),
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    mel = STFTMel().to(device)
    return model, mel, device


def _decode_probs(probs, thresholds=DEFAULT_THRESHOLDS,
                  min_dist=MIN_PEAK_DISTANCE_S):
    from scipy.signal import find_peaks

    out = {}
    for idx, cls in enumerate(CLASSES):
        p = probs[idx]
        peaks, _ = find_peaks(
            p, height=float(thresholds[idx]),
            distance=max(1, int(round(min_dist * FPS))),
        )
        out[cls] = [(float(peak) / FPS, float(np.clip(p[peak], 0.0, 1.0)))
                    for peak in peaks]
    return out


def transcribe(x, sr: int = SR, *, thresholds=DEFAULT_THRESHOLDS,
               chunk_frames: int = 4000, overlap: int = 64):
    """Return dict lane -> [(time_s, velocity), ...] for kick/snare/hh.

    ``x`` is a mono float waveform sampled at ``sr`` (22050 expected).  Returns
    ``None`` when the model is unavailable so callers can fall back.
    """
    torch = _torch()
    loaded = load_model()
    if torch is None or loaded is None:
        return None
    model, mel_ext, device = loaded
    if sr != SR:
        raise ValueError(f"drum_model expects sr={SR}, got {sr}")
    wav = np.asarray(x, dtype=np.float32)
    if wav.ndim != 1 or wav.size == 0:
        return {cls: [] for cls in CLASSES}
    # Training mixtures are peak-normalised to 0.92; matching that here makes
    # the model gain-invariant (e.g. quiet separated drum stems).
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-5:
        wav = wav * (0.92 / peak)
    with torch.inference_mode():
        w = torch.from_numpy(wav).unsqueeze(0).to(device)
        feats_all = mel_ext(w)[0]
        total = feats_all.shape[0]
        # The whole-sequence path avoids chunk/stitch launches (the TCN is a
        # tiny 0.27M model; typical 3-5 min tracks need ~30k frames).  Keep
        # the chunked path for very long inputs to bound peak memory.
        whole_limit = max(chunk_frames, int(
            os.environ.get("VELOX_DRUM_WHOLE_FRAMES", "80000") or 80000))
        if total <= whole_limit:
            logits = model(feats_all.T.unsqueeze(0))
            probs = torch.sigmoid(logits[0]).cpu().numpy()
        else:
            probs = np.zeros((len(CLASSES), total), dtype=np.float32)
            step = max(1, chunk_frames - overlap)
            start = 0
            half = overlap // 2
            while start < total:
                end = min(total, start + chunk_frames)
                logits = model(feats_all[start:end].T.unsqueeze(0))
                p = torch.sigmoid(logits[0]).cpu().numpy()
                left = half if start > 0 else 0
                right = half if end < total else 0
                dst_end = end - right
                probs[:, start + left:dst_end] = p[:, left:p.shape[1] - right]
                if end >= total:
                    break
                start += step
    return _decode_probs(probs, thresholds=thresholds)
