# `veloxvoice.audio` layout

This package is split by domain so the full-duplex speech lane can grow without
dragging music/notation code along:

| Path | Scope | Examples |
| --- | --- | --- |
| `veloxvoice/audio/` (top level) | Generic speech / shared audio primitives | `features.py`, `frontend_torch.py`, `frontend_mlx.py`, `text_tokenizer.py`, `vad_energy.py` |
| `veloxvoice/audio/music/` | Music-lane DSP, transcription engines, notation & staff rendering | `studio_engine.py`, `harmonic_comb.py`, `piano_engine.py`, `music_abc.py`, `music_exports.py`, `music_midi.py`, `music_rendering.py`, `music_schema.py`, `music_tokenizer.py` |

Rules for new code:

- Music-only functionality goes under `veloxvoice/audio/music/` (or
  `tools/music/` for unoptimized external tools / reference model backends).
- Do not add music imports to `veloxvoice/audio/__init__.py`; keep the generic
  package light (speech frontends/VAD/tokenizers).
- No hardcoded `device="cuda"`: use
  `veloxvoice.runtime.device.resolve_torch_device` (CUDA -> MPS -> CPU).
- Learned model weights default to `data/model/music/`; placement/promotion
  policy is in `.opencode/skills/veloxvoice-music/references/model-placement.md`.
