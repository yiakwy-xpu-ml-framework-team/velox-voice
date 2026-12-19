#!/usr/bin/env python3
"""Vocal / accompaniment separation for the music lane.

Default model: ``htdemucs_6s`` (VeloxStudio's 6-stem model; override with
``VELOX_DEMUCS_MODEL`` or ``-n``).  ``htdemucs_ft`` remains an optional fast
2-stem fallback.  For maximum singing-vocal quality use the Mel-Band RoFormer
backend (``--stems -n mel_band_roformer``), implemented in
``separate_roformer.py`` with the optional ``requirements/audio-separator.txt``
dependencies.  ``fusion_4stem`` (Mel-Band RoFormer + htdemucs 4-stem on the
instrumental) is the MUSDB/4-stem backend.

Outputs two stems next to the output directory root (legacy lyrics lane):

    vocals.wav         singing voice only
    instrumental.wav   accompaniment (drums + bass + other mixed)

``--stems`` writes the generic job layout instead:

    stems/<model>/{vocals,instrumental}.wav                  # htdemucs_ft
    stems/<model>/{drums,bass,other,vocals,guitar,piano,
                   instrumental}.wav                        # htdemucs_6s
    stems/mel_band_roformer/{vocals,instrumental}.wav        # RoFormer

Usage:
    python tools/music/separate_vocals.py song.mp3 -o out_dir [--device cuda]
    python tools/music/separate_vocals.py song.mp3 -o out_dir --stems \
        -n htdemucs_6s [--force]
    python tools/music/separate_vocals.py song.mp3 -o out_dir --stems \
        -n mel_band_roformer [--force]

Used by the AMR demo lyrics lane and the ``/v1/audio/music/stems`` job;
also usable standalone.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from uuid import uuid4

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = Path(
    os.environ.get("VELOX_MUSIC_MODEL_ROOT")
    or _REPO_ROOT / "data" / "model" / "music"
).expanduser()
# Keep torch.hub / Demucs checkpoints under data/model/music/torch by default.
os.environ.setdefault("TORCH_HOME", str(_MODEL_ROOT / "torch"))


def _resolve_device(device: str | None) -> str:
    """Resolve auto/cuda/cpu/mps for torch tooling (CUDA -> CPU fallback)."""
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
                return "cuda" if requested != "auto" and torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return requested

MODEL = os.environ.get("VELOX_DEMUCS_MODEL", "htdemucs_6s")
STEM_MODELS = ("htdemucs_ft", "htdemucs_6s")
# High-quality 2-stem options live in separate_roformer.py.  ``--stems``
# dispatches to them lazily so a Demucs-only install still imports.
ROFORMER_MODELS = ("mel_band_roformer",)
FUSION_MODELS = ("fusion_4stem",)
STEM_SOURCES = {
    "htdemucs_ft": ("vocals", "instrumental"),
    "htdemucs_6s": ("drums", "bass", "other", "vocals", "guitar",
                    "piano", "instrumental"),
}


def _load_roformer_module():
    import importlib.util

    tool = Path(__file__).with_name("separate_roformer.py")
    spec = importlib.util.spec_from_file_location(
        "velox_separate_roformer", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_fusion_module():
    import importlib.util

    tool = Path(__file__).with_name("separate_fusion.py")
    spec = importlib.util.spec_from_file_location(
        "velox_separate_fusion", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_torchaudio_save() -> None:
    """Save with soundfile instead of TorchCodec.

    torchaudio >= 2.9 routes ``save`` through torchcodec, which is not
    installed in the VeloxVoice venv.  Demucs only needs to write ordinary
    PCM WAV stems, and soundfile is already a dependency, so replace the
    writer instead of pulling in another native codec stack.
    """
    import soundfile as sf
    import torchaudio

    def _save(path, src, sample_rate, **kwargs):
        array = src.detach().cpu().float().numpy()
        if array.ndim == 1:
            array = array[None, :]
        bits = int(kwargs.get("bits_per_sample") or 16)
        subtype = "PCM_24" if bits >= 24 else "PCM_16"
        sf.write(str(path), array.T, int(sample_rate), subtype=subtype)

    torchaudio.save = _save


def _sample_rate(path: Path) -> int | None:
    try:
        import soundfile as sf
        return int(sf.info(str(path)).samplerate)
    except Exception:
        return None


def _write_instrumental(stem_dir: Path) -> None:
    """Sum the non-vocal htdemucs_6s stems into instrumental.wav."""
    import numpy as np
    import soundfile as sf

    names = ("drums", "bass", "other", "guitar", "piano")
    mix = None
    sample_rate = None
    for name in names:
        path = stem_dir / f"{name}.wav"
        if not path.is_file():
            raise RuntimeError(f"demucs produced no {name} stem under {stem_dir}")
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        if mix is None:
            mix = np.zeros_like(data)
            sample_rate = rate
        if data.shape != mix.shape:
            raise RuntimeError(f"stem shape mismatch: {name}")
        mix += data
    if mix is None or sample_rate is None:
        raise RuntimeError("no non-vocal stems to mix")
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak
    sf.write(str(stem_dir / "instrumental.wav"), mix, sample_rate,
             subtype="PCM_24")


def separate_stems(audio: str | Path, out_dir: str | Path,
                   device: str = "auto", model: str = MODEL,
                   force: bool = False) -> dict:
    """Run Demucs and return all stems for ``model``.

    Layout:

        out_dir/stems/<model>/vocals.wav
        out_dir/stems/<model>/instrumental.wav
        out_dir/stems/<model>/drums.wav
        out_dir/stems/<model>/bass.wav
        out_dir/stems/<model>/other.wav
        out_dir/stems/<model>/guitar.wav
        out_dir/stems/<model>/piano.wav

    ``htdemucs_ft`` is a 2-stem run (vocals + instrumental).  ``htdemucs_6s``
    is a 6-source run; its instrumental is the sum of drums/bass/other/guitar/
    piano.  ``mel_band_roformer`` is dispatched to ``separate_roformer.py``
    and produces the best singing-vocal 2-stem result.  Results are cached
    by model and reused unless ``force`` is set.
    """
    device = _resolve_device(device)
    if model in ROFORMER_MODELS:
        return _load_roformer_module().separate_stems(
            audio, out_dir, device=device, model=model, force=force)
    if model in FUSION_MODELS:
        return _load_fusion_module().separate_stems(
            audio, out_dir, device=device, model=model, force=force)
    if model not in STEM_MODELS:
        raise ValueError(
            f"unsupported stem model {model!r}; choose "
            f"{', '.join(STEM_MODELS + ROFORMER_MODELS + FUSION_MODELS)}")
    audio, out_dir = Path(audio), Path(out_dir)
    if not audio.is_file():
        raise FileNotFoundError(f"audio not found: {audio}")

    stem_dir = out_dir / "stems" / model
    if force and stem_dir.exists():
        shutil.rmtree(stem_dir, ignore_errors=True)
    stem_dir.mkdir(parents=True, exist_ok=True)
    expected = STEM_SOURCES[model]
    marker = stem_dir / "stems.model"
    if (not force and marker.is_file() and
            marker.read_text(encoding="utf-8").strip() == model and
            all((stem_dir / f"{name}.wav").is_file()
                for name in expected)):
        return {
            "model": model,
            "stems": {name: stem_dir / f"{name}.wav" for name in expected},
            "sample_rate": _sample_rate(stem_dir / "vocals.wav"),
            "separation_seconds": 0.0,
            "cache_hit": True,
        }

    # A stale partial run must not be mistaken for a complete cache.
    for name in expected:
        (stem_dir / f"{name}.wav").unlink(missing_ok=True)
    marker.unlink(missing_ok=True)

    from demucs.separate import main as demucs_main

    _patch_torchaudio_save()
    # Keep this separate from the legacy 2-stem lyrics work dir; the two jobs
    # may be started independently.
    work = out_dir / "_demucs_work_stems" / f"{model}-{uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        if model == "htdemucs_6s":
            demucs_main(["-n", model, "-d", device, "--int24",
                         "-o", str(work), str(audio)])
            raw_dir = work / model / audio.stem
            for source in ("drums", "bass", "other", "vocals",
                           "guitar", "piano"):
                source_path = raw_dir / f"{source}.wav"
                if not source_path.is_file():
                    raise RuntimeError(
                        f"demucs produced no {source} stem under {raw_dir}")
                shutil.move(str(source_path), stem_dir / f"{source}.wav")
            _write_instrumental(stem_dir)
        else:
            demucs_main(["--two-stems", "vocals", "-n", model, "-d", device,
                         "--int24", "-o", str(work), str(audio)])
            raw_dir = work / model / audio.stem
            raw_vocals = raw_dir / "vocals.wav"
            raw_instrumental = raw_dir / "no_vocals.wav"
            if not raw_vocals.is_file() or not raw_instrumental.is_file():
                raise RuntimeError(f"demucs produced no stems under {raw_dir}")
            shutil.move(str(raw_vocals), stem_dir / "vocals.wav")
            shutil.move(str(raw_instrumental), stem_dir / "instrumental.wav")

        elapsed = time.monotonic() - t0
        marker.write_text(model + "\n", encoding="utf-8")
        return {
            "model": model,
            "stems": {name: stem_dir / f"{name}.wav" for name in expected},
            "sample_rate": _sample_rate(stem_dir / "vocals.wav"),
            "separation_seconds": round(elapsed, 2),
            "cache_hit": False,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            (out_dir / "_demucs_work_stems").rmdir()
        except OSError:
            pass


def separate(audio: str | Path, out_dir: str | Path,
             device: str = "auto", model: str = MODEL) -> tuple[Path, Path]:
    """Separate ``audio`` into vocals.wav + instrumental.wav under ``out_dir``.

    Returns (vocals_path, instrumental_path). Cached: existing stems are
    reused when they were produced by the same model, so repeated calls
    (e.g. server retries) cost nothing.
    """
    audio, out_dir = Path(audio), Path(out_dir)
    if not audio.is_file():
        raise FileNotFoundError(f"audio not found: {audio}")
    device = _resolve_device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals = out_dir / "vocals.wav"
    instrumental = out_dir / "instrumental.wav"
    marker = out_dir / "vocals.model"
    cached_model = (marker.read_text(encoding="utf-8").strip()
                    if marker.is_file() else None)
    if (vocals.is_file() and instrumental.is_file() and
            cached_model == model):
        return vocals, instrumental

    from demucs.separate import main as demucs_main

    _patch_torchaudio_save()
    work = out_dir / "_demucs_work"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    t0 = time.monotonic()
    demucs_main(["--two-stems", "vocals", "-n", model, "-d", device,
                 "--int24", "-o", str(work), str(audio)])
    elapsed = time.monotonic() - t0

    stems = work / model / audio.stem
    raw_vocals = stems / "vocals.wav"
    raw_no_vocals = stems / "no_vocals.wav"
    if not raw_vocals.is_file() or not raw_no_vocals.is_file():
        raise RuntimeError(f"demucs produced no stems under {stems}")
    shutil.move(str(raw_vocals), vocals)
    shutil.move(str(raw_no_vocals), instrumental)
    marker.write_text(model + "\n", encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(f"[separate] {model}: {elapsed:.1f}s -> {vocals.name}, "
          f"{instrumental.name}", file=sys.stderr)
    return vocals, instrumental


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", help="input song (mp3/wav/flac/...)")
    ap.add_argument("-o", "--out-dir", default=None,
                    help="output directory (default: alongside the input)")
    ap.add_argument("-d", "--device", default="auto", help="auto | cuda | cpu | mps")
    ap.add_argument("-n", "--model", default=MODEL, help="demucs model name")
    ap.add_argument("--stems", action="store_true",
                    help="write stems/<model>/{vocals,drums,...}.wav")
    ap.add_argument("--force", action="store_true",
                    help="ignore the stem cache")
    args = ap.parse_args()
    audio = Path(args.audio)
    out_dir = Path(args.out_dir) if args.out_dir else audio.parent
    if args.stems:
        result = separate_stems(audio, out_dir, device=args.device,
                                model=args.model, force=args.force)
        print(json.dumps({
            "model": result["model"],
            "sample_rate": result.get("sample_rate"),
            "separation_seconds": result.get("separation_seconds"),
            "cache_hit": result.get("cache_hit"),
            "stems": {name: str(path)
                      for name, path in result["stems"].items()},
        }, ensure_ascii=False, indent=1))
    else:
        vocals, instrumental = separate(audio, out_dir, device=args.device,
                                        model=args.model)
        print(vocals)
        print(instrumental)


if __name__ == "__main__":
    main()
