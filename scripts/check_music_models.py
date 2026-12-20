#!/usr/bin/env python3
"""Check and provision VeloxVoice music model weights.

Default model root: <repo>/data/model/music (override VELOX_MUSIC_MODEL_ROOT).
See data/model/music/README.md for the weight manifest, sources and licenses.

Core (checked and auto-downloaded when missing unless --no-download):
  * SheetSage2/{config.json,model.safetensors}   huggingface m-a-p/SheetSage2
  * MERT-v2-FullSong/model.safetensors           huggingface m-a-p/MERT-v2-FullSong
  * torch/hub/checkpoints/5c90dfd2-34c22ccb.th   Demucs htdemucs_6s
  * basic_pitch/nmp.onnx                         Basic Pitch ONNX (warning fallback)
  * drum_onset_tcn.pt                            self-trained TCN
      Downloaded from VELOX_DRUM_TCN_URL or Hugging Face
      VELOX_MUSIC_MODELS_HF_REPO (repo root file) when configured; otherwise
      a warning (Studio drums fall back to band-flux).

Optional (only with --all, or selected by --demucs-model):
  * Demucs htdemucs_ft (4 files), htdemucs (fusion_4stem instrument stage)
  * Mel-Band RoFormer (scripts/fetch_roformer_models.sh)
  * ByteDance piano note_pedal.pth (piano_bytedance baseline)

Used by scripts/run_music_server.sh and launch_music_server.py before start.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SHEETSAGE_REPO = "m-a-p/SheetSage2"
MERT_REPO = "m-a-p/MERT-v2-FullSong"
SHEETSAGE_FILES = (
    # config.json metadata (base_model_revision) may change upstream; check
    # size only.  The 229 MB payload is pinned by sha256.
    ("config.json", None, 2060),
    ("model.safetensors", "b235f68091a5f5b644000f2b5acb57d1e70432aca2b34ab1b9cf27236e1f4274", 228738564),
)
MERT_FILES = (
    ("model.safetensors", "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d", 2529812848),
)

DEMUCS_BASE = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"
DEMUCS_FILES = {
    "htdemucs_6s": (
        ("5c90dfd2-34c22ccb.th", "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd", 54996327),
    ),
    "htdemucs": (
        ("955717e8-8726e21a.th", "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4", 84141911),
    ),
    "htdemucs_ft": (
        ("f7e0c4bc-ba3fe64a.th", "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066", 84141271),
        ("d12395a8-e57c48e6.th", "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6", 84141271),
        ("92cfc3b6-ef3bcb9c.th", "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2", 84141271),
        ("04573f0d-f3cf25b2.th", "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49", 84141271),
    ),
}

PIANO_URL = (
    "https://zenodo.org/record/4034264/files/"
    "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)
PIANO_MIN_BYTES = 160_000_000

BASIC_PITCH_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/"
    "fa5997af0a8210982619003269994a1be25eddf3/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)
BASIC_PITCH_SHA256 = (
    "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
)
BASIC_PITCH_MIN_BYTES = 200_000
ROFORMER_FILES = (
    "vocals_mel_band_roformer.ckpt",
    "vocals_mel_band_roformer.yaml",
    "download_checks.json",
)

DRUM_MIN_BYTES = 100_000

# Runtime packages needed by the music server (module -> pip requirement).
REQUIRED_IMPORTS = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("soundfile", "soundfile"),
    ("torch", "torch"),
    ("safetensors", "safetensors"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"),
    ("websockets", "websockets"),
)
OPTIONAL_IMPORTS = (
    ("demucs", "requirements/vocal-separation.txt (default Studio stems)"),
    ("onnxruntime", "requirements/server.txt (Basic Pitch guitar/bass/piano)"),
    ("mir_eval", "mir_eval"),
    ("pretty_midi", "pretty_midi"),
)


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else default


def _hf_urls(repo: str, filename: str) -> list[str]:
    # Match scripts/fetch_roformer_models.sh: default to hf-mirror.com (lab
    # networks often cannot reach huggingface.co directly); HF_ENDPOINT
    # overrides the primary endpoint, huggingface.co is the fallback.
    configured = (os.environ.get("HF_ENDPOINT", "").strip()
                  or "https://hf-mirror.com")
    endpoints = [configured]
    if "https://huggingface.co" not in endpoints:
        endpoints.append("https://huggingface.co")
    return [
        f"{ep.rstrip('/')}/{repo}/resolve/main/{filename}"
        for ep in endpoints
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid(path: Path, sha256: str | None, size: int | None,
           verify_hashes: bool) -> bool:
    if not path.is_file():
        return False
    if size and path.stat().st_size != size:
        return False
    if sha256 and (verify_hashes or path.stat().st_size <= 1_000_000):
        return _sha256(path) == sha256
    return True


def _download_file(urls: list[str], dest: Path,
                   expected_sha: str | None = None,
                   expected_size: int | None = None,
                   min_bytes: int = 0) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": "veloxvoice-model-fetch/1.0"}
    errors: list[str] = []
    for url in urls:
        try:
            print(f"[fetch] {url}", flush=True)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as handle:
                total = int(resp.headers.get("Content-Length") or 0)
                got = 0
                mark = 0
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    got += len(chunk)
                    if total and (got - mark >= 256 * 1024 * 1024 or got == total):
                        pct = 100.0 * got / total
                        print(f"        {got / 1e6:.0f}/{total / 1e6:.0f} MB ({pct:.0f}%)",
                              flush=True)
                        mark = got
            if expected_size and got != expected_size:
                raise RuntimeError(f"size mismatch: got {got}, expected {expected_size}")
            if got < min_bytes:
                raise RuntimeError(f"file too small: {got} < {min_bytes}")
            if expected_sha:
                actual = _sha256(part)
                if actual != expected_sha:
                    raise RuntimeError(
                        f"sha256 mismatch: got {actual}, expected {expected_sha}")
            part.replace(dest)
            return True, f"downloaded ({got / 1e6:.1f} MB)"
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            part.unlink(missing_ok=True)
            errors.append(f"{url}: {exc}")
    return False, "; ".join(errors) or "no download URL configured"


def ensure(path: Path, urls: list[str], *, label: str, no_download: bool,
           verify_hashes: bool, sha256: str | None = None,
           size: int | None = None, min_bytes: int = 0) -> tuple[str, str]:
    """Return (status, message) with status in ok|fetched|missing|failed."""
    dest_ok = (path.is_file() and
               (size is None or path.stat().st_size == size) and
               (min_bytes == 0 or path.stat().st_size >= min_bytes))
    if dest_ok:
        if sha256 and verify_hashes and _sha256(path) != sha256:
            if no_download:
                return "failed", f"sha256 mismatch at {path}"
            path.unlink(missing_ok=True)
        else:
            return "ok", str(path)
    if no_download:
        return "missing", f"missing {path}"
    ok, msg = _download_file(urls, path, expected_sha=sha256,
                             expected_size=size, min_bytes=min_bytes)
    if ok:
        return "fetched", f"{msg} -> {path}"
    return "failed", msg


def _fetch_roformer(root: Path, dest: Path, no_download: bool) -> tuple[str, str]:
    missing = [name for name in ROFORMER_FILES if not (dest / name).is_file()]
    if not missing:
        return "ok", str(dest)
    if no_download:
        return "missing", f"missing {missing} in {dest}"
    script = root / "scripts" / "fetch_roformer_models.sh"
    env = dict(os.environ)
    env["VELOX_ROFORMER_MODEL_DIR"] = str(dest)
    print(f"[fetch] bash {script} (VELOX_ROFORMER_MODEL_DIR={dest})", flush=True)
    proc = subprocess.run(["bash", str(script)], env=env, check=False)
    if proc.returncode != 0:
        return "failed", f"fetch script exited {proc.returncode}"
    missing = [name for name in ROFORMER_FILES if not (dest / name).is_file()]
    if missing:
        return "failed", f"still missing {missing}"
    return "fetched", f"downloaded -> {dest}"


def _print_group(title: str, results: dict[str, tuple[str, str]]) -> None:
    print(f"\n{title}")
    for name, (status, message) in results.items():
        tag = {"ok": "ok", "fetched": "fetched", "missing": "missing",
               "warn": "warn", "failed": "FAIL"}.get(status, status)
        print(f"  [{tag:7s}] {name}: {message}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None,
                    help="music model root (default VELOX_MUSIC_MODEL_ROOT or "
                         "data/model/music)")
    ap.add_argument("--no-download", action="store_true",
                    help="only check files; never download")
    ap.add_argument("--all", action="store_true",
                    help="also check/fetch optional backends (ft, fusion, "
                         "Mel-Band RoFormer, ByteDance piano)")
    ap.add_argument("--strict", action="store_true",
                    help="treat warnings (missing self-trained drum TCN) as errors")
    ap.add_argument("--verify-hashes", action="store_true",
                    help="verify sha256 for all existing files (slower)")
    ap.add_argument("--demucs-model", default=os.environ.get("VELOX_DEMUCS_MODEL", "htdemucs_6s"),
                    help="Demucs model selected by the server (default htdemucs_6s)")
    ap.add_argument("--check-deps", action="store_true",
                    help="also check Python runtime imports in this interpreter "
                         "(the launchers pass this)")
    args = ap.parse_args()

    root = (args.root.expanduser() if args.root else
            _env_path("VELOX_MUSIC_MODEL_ROOT", ROOT / "data" / "model" / "music"))
    sheetsage_dir = _env_path("MUSIC_MODEL_DIR", root / "SheetSage2")
    mert_dir = _env_path("BASE_MODEL_DIR", root / "MERT-v2-FullSong")
    drum_path = _env_path("VELOX_DRUM_TCN_CHECKPOINT", root / "drum_onset_tcn.pt")
    torch_home = _env_path("TORCH_HOME", root / "torch")
    demucs_dir = torch_home / "hub" / "checkpoints"
    roformer_dir = _env_path("VELOX_ROFORMER_MODEL_DIR", root / "separators")
    piano_path = _env_path("VELOX_PIANO_CHECKPOINT",
                           root / "piano_transcription" / "note_pedal.pth")
    basic_pitch_path = _env_path(
        "VELOX_BASIC_PITCH_MODEL", root / "basic_pitch" / "nmp.onnx")

    print(f"VeloxVoice music model root: {root}")
    no_dl = args.no_download
    core: dict[str, tuple[str, str]] = {}
    optional: dict[str, tuple[str, str]] = {}

    for filename, sha, size in SHEETSAGE_FILES:
        core[f"SheetSage2/{filename}"] = ensure(
            sheetsage_dir / filename,
            _hf_urls(SHEETSAGE_REPO, filename),
            label=f"SheetSage2/{filename}", no_download=no_dl,
            verify_hashes=args.verify_hashes, sha256=sha, size=size)
    for filename, sha, size in MERT_FILES:
        core[f"MERT-v2-FullSong/{filename}"] = ensure(
            mert_dir / filename,
            _hf_urls(MERT_REPO, filename),
            label=f"MERT-v2-FullSong/{filename}", no_download=no_dl,
            verify_hashes=args.verify_hashes, sha256=sha, size=size)

    required_demucs: list[str] = ["htdemucs_6s"]
    need_roformer = False
    selected = (args.demucs_model or "htdemucs_6s").strip()
    if selected in DEMUCS_FILES:
        if selected not in required_demucs:
            required_demucs.append(selected)
    elif selected == "mel_band_roformer":
        need_roformer = True
    elif selected == "fusion_4stem":
        if "htdemucs" not in required_demucs:
            required_demucs.append("htdemucs")
        need_roformer = True
    elif selected not in ("htdemucs_6s", ""):
        print(f"warning: unknown VELOX_DEMUCS_MODEL={selected!r}", file=sys.stderr)

    for model_name in required_demucs:
        for filename, sha, size in DEMUCS_FILES[model_name]:
            core[f"demucs/{filename}"] = ensure(
                demucs_dir / filename,
                [DEMUCS_BASE + filename],
                label=f"Demucs {model_name}/{filename}", no_download=no_dl,
                verify_hashes=args.verify_hashes, sha256=sha, size=size)

    if need_roformer:
        core["Mel-Band RoFormer"] = _fetch_roformer(ROOT, roformer_dir, no_dl)

    # Self-trained model: local file, legacy path migration, then configured
    # Hugging Face / direct URL.  Missing is a warning (band-flux fallback).
    if not drum_path.is_file() or drum_path.stat().st_size < DRUM_MIN_BYTES:
        legacy = ROOT / "veloxvoice" / "audio" / "weights" / "drum_onset_tcn.pt"
        if legacy.is_file() and legacy.stat().st_size >= DRUM_MIN_BYTES:
            drum_path.parent.mkdir(parents=True, exist_ok=True)
            drum_path.write_bytes(legacy.read_bytes())
    drum_urls: list[str] = []
    direct = os.environ.get("VELOX_DRUM_TCN_URL", "").strip()
    hf_repo = os.environ.get("VELOX_MUSIC_MODELS_HF_REPO", "").strip()
    if direct:
        drum_urls.append(direct)
    if hf_repo:
        drum_urls.extend(_hf_urls(hf_repo, "drum_onset_tcn.pt"))
    drum_status, drum_msg = ensure(
        drum_path, drum_urls, label="drum_onset_tcn.pt", no_download=no_dl,
        verify_hashes=False, min_bytes=DRUM_MIN_BYTES)
    if drum_status in ("missing", "failed") and not drum_urls:
        drum_status = "warn"
        drum_msg = (
            f"missing {drum_path}; Studio drums fall back to band-flux. "
            "Train with tools/music/train_drum_tcn.py (see "
            "data/model/music/README.md) or set VELOX_MUSIC_MODELS_HF_REPO / "
            "VELOX_DRUM_TCN_URL once published on Hugging Face."
        )
    core["drum_onset_tcn.pt"] = (drum_status, drum_msg)

    # Basic Pitch ONNX model: accuracy backend for Studio guitar/bass/piano;
    # missing weights are a warning (the deterministic fallbacks still run).
    basic_status, basic_msg = ensure(
        basic_pitch_path, [BASIC_PITCH_URL], label="basic_pitch/nmp.onnx",
        no_download=no_dl, verify_hashes=False,
        sha256=BASIC_PITCH_SHA256, size=None,
        min_bytes=BASIC_PITCH_MIN_BYTES)
    if basic_status in ("missing", "failed"):
        basic_status = "warn"
        basic_msg = (
            f"missing {basic_pitch_path}; Studio guitar/bass/piano fall back "
            "to harmonic-comb/ByteDance. Copy Basic Pitch ICASSP 2022 nmp.onnx "
            f"(sha256 {BASIC_PITCH_SHA256[:16]}...) or see data/model/music/README.md."
        )
    core["basic_pitch/nmp.onnx"] = (basic_status, basic_msg)

    # Optional backends.
    for model_name in ("htdemucs_ft", "htdemucs"):
        for filename, sha, size in DEMUCS_FILES[model_name]:
            entry = f"demucs/{filename}"
            if args.all:
                optional[entry] = ensure(
                    demucs_dir / filename, [DEMUCS_BASE + filename],
                    label=f"Demucs {model_name}/{filename}", no_download=no_dl,
                    verify_hashes=args.verify_hashes, sha256=sha, size=size)
            else:
                present = (demucs_dir / filename).is_file()
                optional[entry] = (
                    ("ok", str(demucs_dir / filename))
                    if present else
                    ("missing", "optional (use --all or VELOX_DEMUCS_MODEL)"))
    optional["Mel-Band RoFormer"] = _fetch_roformer(ROOT, roformer_dir, no_dl or not args.all)
    if args.all:
        optional["piano/note_pedal.pth"] = ensure(
            piano_path, [PIANO_URL], label="ByteDance piano note_pedal.pth",
            no_download=no_dl, verify_hashes=False, min_bytes=PIANO_MIN_BYTES)
    else:
        present = piano_path.is_file() and piano_path.stat().st_size >= PIANO_MIN_BYTES
        optional["piano/note_pedal.pth"] = (
            ("ok", str(piano_path)) if present else
            ("missing", "optional (use --all)"))

    _print_group("Core weights", core)
    _print_group("Optional backends", optional)

    failed = [name for name, (status, _msg) in core.items()
              if status in ("failed", "missing")]
    warned = [name for name, (status, _msg) in core.items() if status == "warn"]

    missing_deps: list[str] = []
    if args.check_deps:
        deps: dict[str, tuple[str, str]] = {}
        for module, pip_name in REQUIRED_IMPORTS:
            present = importlib.util.find_spec(module) is not None
            deps[pip_name] = (
                ("ok", module) if present else
                ("failed", f"missing module {module!r}; install {pip_name}"))
            if not present:
                missing_deps.append(pip_name)
        for module, hint in OPTIONAL_IMPORTS:
            present = importlib.util.find_spec(module) is not None
            deps[module] = (
                ("ok", module) if present else
                ("missing", f"optional (install {hint})"))
        _print_group(f"Python runtime ({sys.executable})", deps)

    if failed or missing_deps or (args.strict and warned):
        if failed or (args.strict and warned):
            print("\n[ERROR] required music weights are missing or failed to download: "
                  + ", ".join(failed or warned), file=sys.stderr)
            print("See data/model/music/README.md for manual download/training steps.",
                  file=sys.stderr)
        if missing_deps:
            print("\n[ERROR] missing Python packages for this interpreter: "
                  + ", ".join(missing_deps), file=sys.stderr)
            print("Install: pip install -r requirements/requirements-<device>.txt "
                  "-r requirements/server.txt -r requirements/vocal-separation.txt "
                  "(or set VENV_PY to the prepared venv).", file=sys.stderr)
        return 1
    note = f", {len(warned)} warning(s)" if warned else ""
    print(f"\nMusic model check passed ({len(core)} core item(s){note}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
