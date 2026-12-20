# Model and tool placement

VeloxVoice is a JIT-kernel project for DGX Spark GB10. Keep the boundary
between **first-party optimized inference** and **external demo tools** sharp.

## Decision table

| Kind | Location | Commit weights? | Examples |
| --- | --- | --- | --- |
| External demo runner, not optimized | `tools/music/` | No | Demucs, UVR/`audio-separator`, ffmpeg helpers, reference `drum_model.py` |
| Optional demo dependency | `requirements/vocal-separation.txt` | n/a | `demucs==4.0.1` |
| First-party music DSP / orchestration (CPU reference) | `veloxvoice/audio/music/` | No | `studio_engine.py`, `harmonic_comb.py`, `piano_engine.py`, `music_*.py` |
| Generic speech / full-duplex audio | `veloxvoice/audio/` (top level) | No | `features.py`, `frontend_torch.py`, `frontend_mlx.py`, `text_tokenizer.py`, `vad_energy.py` |
| First-party optimized model code | `veloxvoice/models/<name>/` | No (weights external) | optimized separator adapter, WeNet/SheetSage2 model |
| GB10 JIT/CUDA kernels | `veloxvoice/kernels/csrc/dgx/` | n/a | fused ops, custom kernels |
| Weights / checkpoints | `data/model/music/` (`VELOX_MUSIC_MODEL_ROOT`) | Never | SheetSage2, MERT-v2, WeNet, Demucs, Mel-Band RoFormer, self-trained drum TCN |

Music weights default to `<repo>/data/model/music` (override with
`VELOX_MUSIC_MODEL_ROOT`); `MUSIC_MODEL_DIR`, `BASE_MODEL_DIR`,
`VELOX_DRUM_TCN_CHECKPOINT`, `TORCH_HOME`, `VELOX_ROFORMER_MODEL_DIR`,
`VELOX_PIANO_CHECKPOINT` are optional path overrides. `MODEL_DIR` selects the
optional ASR checkpoint. `scripts/check_music_models.py` (run by the launchers)
auto-downloads missing downloadable weights; manifest and self-trained model
instructions are in `data/model/music/README.md`.

## Why

- **Licensing:** code licenses (MIT) and weight licenses differ; vendoring
  third-party checkpoints into the repo is a compliance and size problem.
- **Build boundary:** `veloxvoice/models` and `kernels/csrc/dgx` are part of
  the optimized JIT path; mixing unoptimized Python model code there makes
  benchmarks and packaging lie about what is optimized.
- **Reproducibility:** demo tools change quickly (UVR model names, torchaudio
  I/O, torchcodec). Pinning them in an optional requirements file is safer.
- **GB10 kernels:** only code we own/benchmark should enter `csrc/dgx`.

## Promotion checklist (tool → first-party model)

Only promote after the optimized implementation exists:

1. Implement model graph/loader in `veloxvoice/models/<name>/`.
2. Add/port kernels under `veloxvoice/kernels/csrc/dgx/`, with a Python op and
   a non-JIT fallback.
3. Add a backend selector in the adapter (`tools/music/separate_vocals.py`),
   preferring the optimized path; keep the external tool as fallback.
4. Add gates:
   - quality: SDR/bleedless (or note F1) against a small reference set;
   - parity: optimized vs reference output (max abs error / correlation);
   - speed: RTF and peak VRAM on GB10 / Hopper;
   - multi-end: Hopper (sm90), DGX Spark (sm121), Mac Studio Metal/MLX, plus
     CPU fallback (no hardcoded `cuda`; use `veloxvoice.runtime.device`);
   - no-ASR/CPU fallback.
5. Add a model manifest with revision/hash and download instructions; weights
   stay outside git.
6. Update this reference and the music/ASR skills.

## VeloxStudio components (status 2026-12-19)

- `veloxvoice/audio/music/studio_engine.py` — first-party music orchestration /
  arrangement / staff builder. Pure Python + NumPy/SciPy + shared audio I/O; runs
  on CPU on all targets. External Demucs stems resolve device via
  `resolve_torch_device` (CUDA on Hopper/GB10, CPU fallback elsewhere); no JIT
  hot loop yet.
- `veloxvoice/audio/music/harmonic_comb.py` — deterministic CPU NumPy DSP (FFT
  harmonic comb, batched onset salience, TAB mapping). Reference algorithm,
  portable everywhere, not accelerator-optimized; promote hot FFT/comb kernels
  only after profiling shows it matters.
- `tools/music/drum_model.py` — self-trained 1.1 MB drum TCN (see
  `data/model/music/README.md`). **Not promoted:** eager PyTorch only,
  CPU/CUDA/MPS device resolution via `resolve_torch_device`; lacks
  Hopper/GB10 JIT kernel and MLX backend. Kept in `tools/music/` beside its
  trainer/benchmarks until `veloxvoice/models/studio/` has optimized backends
  plus parity/speed/multi-end gates; `studio_engine` falls back to band-flux
  when the model or torch is unavailable.
- Do not hardcode `device="cuda"` in new music code; default to `auto`/resolve
  for portable CPU/Mac execution.

## Current vocal-separation recommendation

- **Default (VeloxStudio 6-stem):** Demucs v4 `htdemucs_6s` in `tools/music`.
- **Legacy 2-stem fallback:** Demucs v4 `htdemucs_ft`.
- **Best public quality:** BS-RoFormer (2025.07 / 124-band), Mel-Band
  RoFormer, ensembles with SCNet XL IHF. Use UVR or `audio-separator`; keep
  them as external tools until we optimize a path.
- **For ASR:** a single high-bleedless vocals model is usually better than a
  large ensemble; then Whisper `large-v3` (faster-whisper) for timestamps.
- **Karaoke/lead+backing:** `mel_band_roformer_karaoke_becruily` or a second
  karaoke pass; do not pretend it is the same as plain vocal separation.

## Never commit

- Checkpoints (`*.th`, `*.ckpt`, `*.onnx`, `*.pth`) and model caches.
- Generated `vocals.wav` / `instrumental.wav` / `piano_*.wav`.
- User audio and session directories (`/tmp/veloxvoice_music_output`).
