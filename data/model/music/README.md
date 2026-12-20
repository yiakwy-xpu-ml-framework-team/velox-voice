# VeloxVoice music model weights

All music weights default to this directory (`<repo>/data/model/music`).
Weights are gitignored (only this README is tracked). `scripts/run_music_server.sh`
and `launch_music_server.py` run `scripts/check_music_models.py` before startup,
which checks the required files and auto-downloads missing downloadable weights.

## Layout and environment overrides

Root: `VELOX_MUSIC_MODEL_ROOT` (default `<repo>/data/model/music`).

```text
data/model/music/
  drum_onset_tcn.pt                              # self-trained drum TCN
  basic_pitch/nmp.onnx                           # Basic Pitch (guitar/bass/piano)
  SheetSage2/{config.json,model.safetensors}     # SheetSage2
  MERT-v2-FullSong/model.safetensors             # MERT-v2-FullSong encoder
  torch/hub/checkpoints/*.th                     # Demucs weights (TORCH_HOME)
  separators/vocals_mel_band_roformer.{ckpt,yaml}
  separators/download_checks.json
  piano_transcription/note_pedal.pth             # ByteDance piano baseline
```

| Env var | Default | Used by |
| --- | --- | --- |
| `VELOX_MUSIC_MODEL_ROOT` | `<repo>/data/model/music` | base for all defaults below |
| `MUSIC_MODEL_DIR` | `$VELOX_MUSIC_MODEL_ROOT/SheetSage2` | SheetSage2 loader |
| `BASE_MODEL_DIR` | `$VELOX_MUSIC_MODEL_ROOT/MERT-v2-FullSong` | MERT-v2 encoder |
| `VELOX_DRUM_TCN_CHECKPOINT` | `$VELOX_MUSIC_MODEL_ROOT/drum_onset_tcn.pt` | `tools/music/drum_model.py` |
| `TORCH_HOME` | `$VELOX_MUSIC_MODEL_ROOT/torch` | Demucs (`torch.hub` checkpoints) |
| `VELOX_ROFORMER_MODEL_DIR` | `$VELOX_MUSIC_MODEL_ROOT/separators` | Mel-Band RoFormer / `fusion_4stem` |
| `VELOX_PIANO_CHECKPOINT` | `$VELOX_MUSIC_MODEL_ROOT/piano_transcription/note_pedal.pth` | `piano_bytedance` baseline |
| `VELOX_BASIC_PITCH_MODEL` | `$VELOX_MUSIC_MODEL_ROOT/basic_pitch/nmp.onnx` | `tools/music/basic_pitch_model.py` |
| `VELOX_BASIC_PITCH_THREADS` | `min(8, max(1, cpu_count // 2))` | ONNX Runtime intra-op threads per stem session |
| `VELOX_BASIC_PITCH_BATCH` | `16` | Windows per batched ONNX run |
| `VELOX_BASIC_PITCH_DEVICE` | `auto` | `auto` uses CUDAExecutionProvider when the installed onnxruntime exposes it, else CPU |

The launcher and adapter defaults set these paths automatically; override only
if you keep weights elsewhere.

## Self-trained: `drum_onset_tcn.pt`

Used by VeloxStudio drum transcription (`studio_engine` -> `drum_model.py`).

- **Architecture:** 6-layer dilated TCN (128 channels, 64-band log-mel,
  22.05 kHz, 10 ms hop) predicting frame-level kick / snare / hi-hat onset
  probabilities; ~1.1 MB. The network classes (`STFTMel`, `DrumOnsetTCN`) are
  defined in `tools/music/drum_model.py` (reference backend; pending optimized
  JIT/MLX promotion).
- **Training data:** isolated `*_train.wav` one-shots from IDMT-SMT-Drums v2
  (CC-BY-NC-ND 4.0, research use; dataset is not committed), rendered into
  synthetic 4-12 s mixtures with random tempo/density patterns, gains and
  optional noise (SNR 25-40 dB), target onsets at 100 fps. Dataset is
  downloaded by `benchmark/accuracy/studio/prepare_data.sh` (IDMT-SMT-Drums v2 section)
  or the Kaggle archive below.
- **Reference training script:** `tools/music/train_drum_tcn.py`
  (defaults: `--epochs 80 --n-train 1500 --seed 20261218`).
- **Evaluation:** `tools/bench_studio.py idmt` (`tools/music/studio_bench/eval_idmt_drums.py`,
  94 IDMT MIX files, 50 ms onset tolerance). 2026-12-18 GB10 result: micro F1 **0.96817**,
  macro F1 **0.96723**, ~739x realtime; full report in
  `benchmark/accuracy/studio/accuracy.md`.

Train from scratch:

```bash
# IDMT-SMT-Drums v2 only (287 MB; data is gitignored)
mkdir -p benchmark/accuracy/studio/data/idmt_drums
curl -fL "https://www.kaggle.com/api/v1/datasets/download/notptsp/idmt-smt-drums-v2" \
  -o benchmark/accuracy/studio/data/idmt_drums/idmt-smt-drums-v2.zip
(cd benchmark/accuracy/studio/data/idmt_drums && unzip -q -o idmt-smt-drums-v2.zip)

# Train (default --out is data/model/music/drum_onset_tcn.pt)
"$VENV_PY" tools/music/train_drum_tcn.py \
  --data-dir benchmark/accuracy/studio/data/idmt_drums/IDMT-SMT-DRUMS-V2 \
  --out data/model/music/drum_onset_tcn.pt \
  --epochs 80 --n-train 1500 --seed 20261218

# Evaluate
"$VENV_PY" tools/bench_studio.py idmt
```

- **Current checkpoint SHA-256:** `f95c33ecd99cea10b8ef586506cd71399e08bcb172d6bc406fae7c5acddc85d4`
  (retrained weights will differ).
- **Planned Hugging Face upload:** once the checkpoint is published, set
  `VELOX_MUSIC_MODELS_HF_REPO=<org>/<repo>` (file name `drum_onset_tcn.pt` at
  repo root) or `VELOX_DRUM_TCN_URL=<direct-url>`; the pre-start check then
  downloads it automatically into `drum_onset_tcn.pt`. Until then, if the file
  is missing the server warns and Studio drums fall back to the band-flux
  detector (lower accuracy); copy the trained file or run training above.

## Basic Pitch (Studio guitar / bass / piano recognition)

- **File:** `basic_pitch/nmp.onnx` (230,444 B, Apache-2.0; license text in
  `tools/music/LICENSE-basic-pitch`).
- **Source:** Spotify Basic Pitch ICASSP 2022 original export, commit
  `fa5997af0a8210982619003269994a1be25eddf3`
  (`basic_pitch/saved_models/icassp_2022/nmp.onnx`), SHA-256
  `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`.
- **Auto:** `scripts/check_music_models.py` checks the file and attempts the
  pinned download; if missing/unreachable it warns and Studio falls back to the
  deterministic harmonic-comb / ByteDance paths.
- **Runtime dep:** `onnxruntime>=1.17` (`requirements/server.txt`). On CUDA
  hosts, replacing the CPU package with `onnxruntime-gpu` enables
  `CUDAExecutionProvider` automatically (falls back to CPU if unavailable).
- **Used by:** `studio_engine` -> `tools/music/basic_pitch_model.py` for guitar,
  bass and piano stems (parallel per active stem on a persistent worker pool,
  batched windows and thread-local sessions). `VELOX_BASIC_PITCH_MODEL`
  overrides the path; `VELOX_BASIC_PITCH_THREADS` / `VELOX_BASIC_PITCH_BATCH` /
  `VELOX_BASIC_PITCH_DEVICE` tune the runtime.

## Downloaded weights

### SheetSage2 + MERT-v2-FullSong (required for music transcription)

- **Source:** Hugging Face `m-a-p/SheetSage2` (`config.json`,
  `model.safetensors`) and `m-a-p/MERT-v2-FullSong` (`model.safetensors`),
  license CC-BY-NC-4.0 (upstream). Our loader lives in
  `veloxvoice/models/sheetsage/v2`; upstream remote code is not needed.
- **Auto:** `"$VENV_PY" scripts/check_music_models.py` (default core fetch).
- **Manual:**
  ```bash
  huggingface-cli download m-a-p/SheetSage2 \
    --local-dir data/model/music/SheetSage2
  huggingface-cli download m-a-p/MERT-v2-FullSong \
    --local-dir data/model/music/MERT-v2-FullSong
  ```
- **Pinned files:**
  - `SheetSage2/config.json` (2,060 B; metadata like `base_model_revision` may differ between upstream revisions)
  - `SheetSage2/model.safetensors` (228,738,564 B, sha256 `b235f68091a5f5b644000f2b5acb57d1e70432aca2b34ab1b9cf27236e1f4274`)
  - `MERT-v2-FullSong/model.safetensors` (2,529,812,848 B, sha256 `e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d`)

### Demucs (required default `htdemucs_6s`; optional `htdemucs_ft`, `htdemucs`)

- **Source:** `https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/<file>`,
  cached under `$TORCH_HOME/hub/checkpoints` (`data/model/music/torch/hub/checkpoints`
  by default).
- **Auto:** `htdemucs_6s` is fetched by the default pre-start check; optional
  models are fetched with `--all` or by selecting `VELOX_DEMUCS_MODEL`.
- **Files:**

  | Model | Weight file(s) | Size / SHA-256 (first 8) |
  | --- | --- | --- |
  | `htdemucs_6s` (default Studio 6-stem) | `5c90dfd2-34c22ccb.th` | 54,996,327 B / `34c22ccb...` |
  | `htdemucs` (fusion_4stem instrument stage) | `955717e8-8726e21a.th` | 84,141,911 B / `8726e21a...` |
  | `htdemucs_ft` (legacy 2-stem ensemble) | `f7e0c4bc-ba3fe64a.th`, `d12395a8-e57c48e6.th`, `92cfc3b6-ef3bcb9c.th`, `04573f0d-f3cf25b2.th` | 4 x 84,141,271 B / `ba3fe64a`, `e57c48e6`, `ef3bcb9c`, `f3cf25b2` |
  | `mdx_extra_q` (benchmark-only baseline, not fetched by preflight) | `83fc094f-4a16d450.th`, `464b36d7-e5a9386e.th`, `14fc6a69-a89dd0ee.th`, `7fd6ef75-a905dd85.th` | 4 compressed MDX models (~37-38 MB each) used only by `tools/music/studio_bench/eval_musdb.py` comparison runs |
  | `mdx_extra` (incomplete leftover) | `e51eebcc-c1b80bdd.th` | one 160 MB component of the 4-model `mdx_extra` bag (`a1d90b5c`, `5d2d6c55`, `cfa93e08` missing); unused, safe to delete |

### Mel-Band RoFormer (`mel_band_roformer`, `fusion_4stem`)

- **Source:** MIT checkpoint `vocals_mel_band_roformer.ckpt`
  (913,106,900 B) + `vocals_mel_band_roformer.yaml` + `download_checks.json`.
- **Provision:** `bash scripts/fetch_roformer_models.sh` downloads into
  `data/model/music/separators` (override `VELOX_ROFORMER_MODEL_DIR`) with
  SHA-256 verification. `check_music_models.py --all` runs this automatically.
- **Runtime deps:** `pip install --no-deps audio-separator==0.48.0` and
  `pip install -r requirements/audio-separator.txt`; keep
  `rotary-embedding-torch==0.6.1` (0.7+ returns silent vocals).

### ByteDance piano (`piano_bytedance` comparison baseline only)

- **File:** `piano_transcription/note_pedal.pth` (~165 MB) from upstream
  `piano_transcription_inference`:
  `https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1`
- **Auto:** `check_music_models.py --all` or manual `wget -O
  data/model/music/piano_transcription/note_pedal.pth "<url>"`.
- **Runtime dep (optional):** `pip install piano_transcription_inference`.
- Only used by `engine=piano_bytedance`; not required for the main
  SheetSage2 / VeloxStudio path.

## Pre-start check

```bash
"$VENV_PY" scripts/check_music_models.py              # check + auto-fetch core
"$VENV_PY" scripts/check_music_models.py --all        # also fetch optional weights
"$VENV_PY" scripts/check_music_models.py --no-download # check only (offline/dev)
"$VENV_PY" scripts/check_music_models.py --verify-hashes
```

`scripts/run_music_server.sh` calls it before launching (set
`VELOX_SKIP_MODEL_CHECK=1` to skip). Direct `uvicorn launch_music_server:app`
also runs it unless `VELOX_MODEL_CHECK_DONE=1` is set by the shell wrapper.
Downloads use `HF_ENDPOINT` when set, otherwise try `hf-mirror.com` then
`huggingface.co` for Hugging Face files. Weights stay out of git.
