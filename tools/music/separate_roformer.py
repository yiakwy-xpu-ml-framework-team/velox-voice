#!/usr/bin/env python3
"""RoFormer vocal / instrumental separation for the music lane.

This is the high-quality counterpart to :mod:`separate_vocals` (Demucs).
It uses `python-audio-separator`_ and a Mel-Band RoFormer checkpoint:

    vocals_mel_band_roformer.ckpt   (MIT, Kimberley Jensen)
    vocals_mel_band_roformer.yaml

The model is a 2-stem music separator, not a speech denoiser.  It is the
best measured option for singing in this repo as of 2026-11-27: cleaner
vocals than ``htdemucs_ft`` and much less bleed than Inworld Voice
Isolator (which is designed for speech, not music).

Outputs, matching the generic ``/v1/audio/music/stems`` layout::

    out_dir/stems/mel_band_roformer/vocals.wav
    out_dir/stems/mel_band_roformer/instrumental.wav
    out_dir/stems/mel_band_roformer/stems.model

The weights are *not* in git.  Provision them with
``scripts/fetch_roformer_models.sh`` (default:
``<repo>/data/model/music/separators``).  Set ``VELOX_ROFORMER_MODEL_DIR``
or ``VELOX_MUSIC_MODEL_ROOT`` to use another directory.

.. _python-audio-separator: https://github.com/nomadkaraoke/python-audio-separator
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = Path(
    os.environ.get("VELOX_MUSIC_MODEL_ROOT")
    or _REPO_ROOT / "data" / "model" / "music"
).expanduser()
DEFAULT_MODEL_DIR = Path(
    os.environ.get("VELOX_ROFORMER_MODEL_DIR")
    or _MODEL_ROOT / "separators"
).expanduser()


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

# The MIT checkpoint is intentionally the only default.  The ``becruily``
# Mel-Band fine-tune had slightly less bleed in our 30 s test, but its HF
# repository has no license, so it is not exposed as a production model.
ROFORMER_MODELS = {
    "mel_band_roformer": {
        "checkpoint": "vocals_mel_band_roformer.ckpt",
        "config": "vocals_mel_band_roformer.yaml",
        "sources": ("vocals", "instrumental"),
        "license": "MIT",
        "checkpoint_sha256":
            "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
        "config_sha256":
            "b958b29c8f7195f0d86bee6759a33980db675c4ecaf2fcaa80fa125828e6cd38",
    },
}

STEM_MODELS = tuple(ROFORMER_MODELS)
STEM_SOURCES = {name: spec["sources"] for name, spec in ROFORMER_MODELS.items()}


class RoformerUnavailable(RuntimeError):
    """The optional separator or its weights are not installed."""

    unavailable = True

    def __init__(self, message: str, missing: str | None = None) -> None:
        super().__init__(message)
        self.missing = missing


def _model_dir() -> Path:
    return Path(os.environ.get("VELOX_ROFORMER_MODEL_DIR")
                or DEFAULT_MODEL_DIR).expanduser()


def missing_model_files(model: str) -> list[Path]:
    spec = ROFORMER_MODELS[model]
    root = _model_dir()
    return [root / spec["checkpoint"], root / spec["config"]]


def _ensure_model_files(model: str) -> tuple[Path, Path]:
    checkpoint, config = missing_model_files(model)
    missing = [str(path) for path in (checkpoint, config) if not path.is_file()]
    if missing:
        raise RoformerUnavailable(
            "RoFormer model files are missing: " + ", ".join(missing) +
            ". Run scripts/fetch_roformer_models.sh or set "
            "VELOX_ROFORMER_MODEL_DIR.",
            missing=missing[0],
        )
    return checkpoint, config


def _ensure_download_checks(root: Path) -> None:
    """Avoid a first-load network stall on raw.githubusercontent.com.

    ``audio-separator`` downloads ``download_checks.json`` from GitHub when it
    is absent.  On a restricted DGX network that can take minutes.  Build a
    local registry from the package's bundled ``models.json`` instead; the
    RoFormer entry is all this path needs.
    """
    path = root / "download_checks.json"
    if path.is_file() and path.stat().st_size > 0:
        return
    try:
        import json
        from importlib import resources

        models = json.loads(
            resources.files("audio_separator").joinpath("models.json")
            .read_text(encoding="utf-8"))
        registry = {
            "vr_download_list": {},
            "mdx_download_list": {},
            "mdx_download_vip_list": {},
            "mdx23c_download_list": {},
            "mdx23c_download_vip_list": {},
            "demucs_download_list": {},
            "roformer_download_list": models.get("roformer_download_list", {}),
        }
        path.write_text(json.dumps(registry, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 — surfaced as unavailable
        raise RoformerUnavailable(
            "RoFormer could not initialise its model registry: "
            f"{type(exc).__name__}: {exc}. Run "
            "scripts/fetch_roformer_models.sh.",
            missing=str(path),
        ) from exc


def _sample_rate(path: Path) -> int | None:
    try:
        import soundfile as sf
        return int(sf.info(str(path)).samplerate)
    except Exception:
        return None


def _convert_input(audio: Path, work: Path) -> Path:
    """Decode any input format to a 44.1 kHz stereo WAV for the separator."""
    target = work / "input.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(audio), "-ar", "44100", "-ac", "2", str(target)],
        check=True,
    )
    if not target.is_file():
        raise RuntimeError(f"ffmpeg produced no WAV for {audio}")
    return target


def _classify_output(path: Path) -> str | None:
    name = path.name.lower()
    if "(vocals)" in name or name.startswith("vocals"):
        return "vocals"
    if ("(instrumental)" in name or "(other)" in name or
            name.startswith("instrumental") or name.startswith("other")):
        return "instrumental"
    return None


def separate_stems(audio: str | Path, out_dir: str | Path,
                   device: str = "auto", model: str = "mel_band_roformer",
                   force: bool = False) -> dict:
    """Run a RoFormer checkpoint and return the 2-stem result.

    The returned dict matches ``separate_vocals.separate_stems`` so the
    ``/v1/audio/music/stems`` job does not need a model-specific branch.
    Results are cached per model under ``out_dir/stems/<model>``.
    """
    if model not in ROFORMER_MODELS:
        raise ValueError(
            f"unsupported RoFormer model {model!r}; choose "
            f"{', '.join(ROFORMER_MODELS)}")
    device = _resolve_device(device)
    audio, out_dir = Path(audio), Path(out_dir)
    if not audio.is_file():
        raise FileNotFoundError(f"audio not found: {audio}")

    stem_dir = out_dir / "stems" / model
    expected = ROFORMER_MODELS[model]["sources"]
    if force and stem_dir.exists():
        shutil.rmtree(stem_dir, ignore_errors=True)
    stem_dir.mkdir(parents=True, exist_ok=True)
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

    checkpoint, _config = _ensure_model_files(model)
    _ensure_download_checks(checkpoint.parent)
    for name in expected:
        (stem_dir / f"{name}.wav").unlink(missing_ok=True)
    marker.unlink(missing_ok=True)

    try:
        from audio_separator.separator import Separator
    except (ModuleNotFoundError, ImportError) as exc:
        missing = getattr(exc, "name", None) or type(exc).__name__
        raise RoformerUnavailable(
            f"RoFormer separation is unavailable: missing {missing}. "
            "Install requirements/audio-separator.txt.",
            missing=missing,
        ) from exc

    work = out_dir / "_roformer_work" / f"{model}-{uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        input_wav = _convert_input(audio, work)
        # The package checks the checkpoint/config SHA-256 before loading.
        # Both are pinned in ROFORMER_MODELS; a corrupted download is
        # rejected rather than silently producing silence.
        separator = Separator(
            log_level=logging.INFO,
            model_file_dir=str(checkpoint.parent),
            output_dir=str(work),
            output_format="WAV",
            use_soundfile=True,
            use_autocast=(device != "cpu"),
            normalization_threshold=1.0,
            amplification_threshold=0.0,
            sample_rate=44100,
        )
        separator.load_model(checkpoint.name)
        outputs = separator.separate(str(input_wav))
        raw = [Path(item) for item in outputs]
        raw = [item if item.is_absolute() else work / item for item in raw]
        mapped: dict[str, Path] = {}
        for path in raw:
            kind = _classify_output(path)
            if kind and kind not in mapped:
                mapped[kind] = path
        missing = [name for name in expected if name not in mapped]
        if missing:
            raise RuntimeError(
                "RoFormer produced no " + ", ".join(missing) +
                f" stem; outputs were {[p.name for p in raw]}")
        for name in expected:
            shutil.move(str(mapped[name]), stem_dir / f"{name}.wav")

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
            (out_dir / "_roformer_work").rmdir()
        except OSError:
            pass


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio")
    ap.add_argument("-o", "--out-dir", default=None)
    ap.add_argument("-d", "--device", default="auto")
    ap.add_argument("-n", "--model", default="mel_band_roformer",
                    choices=STEM_MODELS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    audio = Path(args.audio)
    out_dir = Path(args.out_dir) if args.out_dir else audio.parent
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


if __name__ == "__main__":
    main()
