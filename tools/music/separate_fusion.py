#!/usr/bin/env python3
"""Fusion 4-stem separation: Mel-Band RoFormer vocals + htdemucs on instrumental.

Pipeline (production ``model="fusion_4stem"``):

1. **Vocal / instrumental split** with the MIT-licensed Mel-Band RoFormer
   checkpoint (``vocals_mel_band_roformer.ckpt``) via python-audio-separator.
   Model instance is cached across calls in the server process.
2. **Instrument split** with Demucs v4 ``htdemucs`` (single 4-source model,
   not the 6-source variant) applied to the *instrumental* stem produced in
   step 1.  Giving the separator a vocal-free input removes most vocal bleed
   from ``other`` (and improves drums/bass), which is why the fusion beats
   either model alone.  The Demucs model is cached across calls.
3. Final 4 stems under ``out_dir/stems/fusion_4stem``:
   ``vocals.wav`` (RoFormer), ``drums.wav`` / ``bass.wav`` / ``other.wav``
   (htdemucs on the instrumental).

The returned dict matches ``separate_vocals.separate_stems`` and includes a
``stage_seconds`` breakdown (vocal / instrument / write) for benchmarking.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

MODEL_NAME = "fusion_4stem"
SOURCES = ("drums", "bass", "other", "vocals")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = Path(
    os.environ.get("VELOX_MUSIC_MODEL_ROOT")
    or _REPO_ROOT / "data" / "model" / "music"
).expanduser()
os.environ.setdefault("TORCH_HOME", str(_MODEL_ROOT / "torch"))


def _resolve_device(device: str | None) -> str:
    try:
        if str(_REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT))
        from veloxvoice.runtime.device import resolve_torch_device
        return resolve_torch_device(device, allow_mps=False)
    except Exception:
        requested = str(device or "auto").strip().lower()
        if requested in ("", "auto", "cuda") or requested.startswith("cuda"):
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return requested


MODEL_DIR = Path(
    os.environ.get("VELOX_ROFORMER_MODEL_DIR")
    or _MODEL_ROOT / "separators"
).expanduser()
MELBAND_CKPT = "vocals_mel_band_roformer.ckpt"
MELBAND_CONFIG = "vocals_mel_band_roformer.yaml"

_LOCK = threading.Lock()
_MELBAND_SEPARATOR = None
_DEMUCS_MODEL = None
_DEMUCS_DEVICE = None


def _sample_rate(path: Path) -> int | None:
    try:
        import soundfile as sf
        return int(sf.info(str(path)).samplerate)
    except Exception:
        return None


def _prepare_input(audio: Path, work: Path) -> Path:
    """Return a 44.1 kHz stereo 24-bit WAV path for the separator."""
    try:
        import soundfile as sf
        info = sf.info(str(audio))
        if (audio.suffix.lower() == ".wav" and int(info.samplerate) == 44100
                and int(info.channels) == 2):
            return audio
    except Exception:
        pass
    target = work / "input.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(audio), "-ar", "44100", "-ac", "2",
         "-c:a", "pcm_s24le", str(target)],
        check=True,
    )
    return target


def _melband_separator():
    """Return a cached audio-separator instance with MelBand loaded."""
    global _MELBAND_SEPARATOR
    if _MELBAND_SEPARATOR is not None:
        return _MELBAND_SEPARATOR
    import importlib.util
    from audio_separator.separator import Separator

    tool = Path(__file__).with_name("separate_roformer.py")
    spec = importlib.util.spec_from_file_location("velox_separate_roformer", tool)
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)

    sr._ensure_download_checks(MODEL_DIR)
    ckpt, _config = sr._ensure_model_files("mel_band_roformer")
    out_root = MODEL_DIR / "_fusion_work_out"
    out_root.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        log_level=logging.ERROR,
        model_file_dir=str(ckpt.parent),
        output_dir=str(out_root),
        output_format="WAV",
        use_soundfile=True,
        use_native_fp16=True,
        use_autocast=False,
        normalization_threshold=1.0,
        amplification_threshold=0.0,
        sample_rate=44100,
        mdxc_params={"batch_size": 2},
    )
    sep.load_model(ckpt.name)
    _MELBAND_SEPARATOR = sep
    return sep


def _demucs_model(device: str):
    """Return a cached Demucs v4 htdemucs (4-source) model."""
    global _DEMUCS_MODEL, _DEMUCS_DEVICE
    if _DEMUCS_MODEL is not None:
        return _DEMUCS_MODEL
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    _DEMUCS_MODEL = model
    _DEMUCS_DEVICE = device
    return model


def _separate_vocals(input_wav: Path, work: Path, stage: dict) -> tuple[Path, Path]:
    t0 = time.monotonic()
    out_root = MODEL_DIR / "_fusion_work_out"
    out_root.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        sep = _melband_separator()
        outputs = sep.separate(str(input_wav))
    raw = [Path(p) for p in outputs]
    raw = [p if p.is_absolute() else out_root / p for p in raw]
    raw = [p for p in raw if p.is_file()]
    vocals = next((p for p in raw if "(vocals)" in p.name.lower()
                   or p.name.lower().startswith("vocals")), None)
    instrumental = next((p for p in raw if "(other)" in p.name.lower()
                         or "(instrumental)" in p.name.lower()
                         or "instrumental" in p.name.lower()), None)
    if vocals is None or instrumental is None:
        raise RuntimeError(f"MelBand RoFormer produced {[p.name for p in raw]}")
    vocal_dst = work / "vocals.wav"
    inst_dst = work / "instrumental.wav"
    shutil.move(str(vocals), vocal_dst)
    shutil.move(str(instrumental), inst_dst)
    for p in raw:
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    stage["vocal_seconds"] = round(time.monotonic() - t0, 3)
    return vocal_dst, inst_dst


def _separate_instrument(instrumental: Path, stem_dir: Path, work: Path,
                         device: str, stage: dict) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.separate import load_track

    t0 = time.monotonic()
    model = _demucs_model(device)
    wav = load_track(str(instrumental), model.audio_channels, model.samplerate)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / ref.std()
    with torch.no_grad():
        sources = apply_model(
            model, wav[None], device=device, shifts=1, split=True,
            overlap=0.15, progress=False,
        )[0]
    sources = sources * ref.std() + ref.mean()
    src_np = sources.detach().cpu().float().numpy()
    files = {}
    for idx, name in enumerate(model.sources):
        if name not in ("drums", "bass", "other"):
            continue
        target = stem_dir / f"{name}.wav"
        sf.write(str(target), src_np[idx].T, model.samplerate, subtype="PCM_24")
        files[name] = target
    stage["instrument_seconds"] = round(time.monotonic() - t0, 3)
    for name, total in (("instrumental_input", instrumental),):
        # keep work file until finally block; nothing to do here
        pass


def separate_stems(audio: str | Path, out_dir: str | Path,
                   device: str = "auto", model: str = MODEL_NAME,
                   force: bool = False) -> dict:
    """Run the fusion pipeline and return a ``separate_stems`` result dict."""
    if model != MODEL_NAME:
        raise ValueError(f"unsupported fusion model {model!r}; expected {MODEL_NAME!r}")
    device = _resolve_device(device)
    audio, out_dir = Path(audio), Path(out_dir)
    if not audio.is_file():
        raise FileNotFoundError(f"audio not found: {audio}")
    stem_dir = out_dir / "stems" / MODEL_NAME
    if force and stem_dir.exists():
        shutil.rmtree(stem_dir, ignore_errors=True)
    stem_dir.mkdir(parents=True, exist_ok=True)
    marker = stem_dir / "stems.model"
    if (not force and marker.is_file()
            and marker.read_text(encoding="utf-8").strip() == MODEL_NAME
            and all((stem_dir / f"{name}.wav").is_file() for name in SOURCES)):
        return {
            "model": MODEL_NAME,
            "stems": {name: stem_dir / f"{name}.wav" for name in SOURCES},
            "sample_rate": _sample_rate(stem_dir / "vocals.wav"),
            "separation_seconds": 0.0,
            "cache_hit": True,
            "stage_seconds": {},
        }
    for name in SOURCES:
        (stem_dir / f"{name}.wav").unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    work = out_dir / "_fusion_work" / f"{MODEL_NAME}-{uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    stage: dict = {}
    try:
        input_wav = _prepare_input(audio, work)
        vocals, instrumental = _separate_vocals(input_wav, work, stage)
        shutil.copy2(vocals, stem_dir / "vocals.wav")
        _separate_instrument(instrumental, stem_dir, work, device, stage)
        missing = [name for name in SOURCES
                   if not (stem_dir / f"{name}.wav").is_file()]
        if missing:
            raise RuntimeError(f"fusion separation missing stems: {missing}")
        elapsed = time.monotonic() - t0
        marker.write_text(MODEL_NAME + "\n", encoding="utf-8")
        return {
            "model": MODEL_NAME,
            "stems": {name: stem_dir / f"{name}.wav" for name in SOURCES},
            "sample_rate": _sample_rate(stem_dir / "vocals.wav"),
            "separation_seconds": round(elapsed, 2),
            "cache_hit": False,
            "stage_seconds": stage,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            (out_dir / "_fusion_work").rmdir()
        except OSError:
            pass
