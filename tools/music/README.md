# Music tools (external, demo-only)

This directory is for **third-party or not-yet-optimized** audio tools used by
the VeloxVoice demo. It is intentionally separate from the JIT model tree.

## What lives here

| Path | Role |
| --- | --- |
| `tools/music/separate_vocals.py` | Demucs 2-stem / 6-stem separation adapter |
| `tools/music/separate_roformer.py` | Mel-Band RoFormer 2-stem vocal adapter |
| `tools/music/drum_model.py` | Reference drum TCN inference wrapper (not yet optimized; see data/model/music/README.md) |
| `tools/music/train_drum_tcn.py` | Drum TCN training script |
| `tools/music/SEPARATION_BENCH.md` | measured comparison and model decision |
| `requirements/vocal-separation.txt` | optional Demucs dependency pin |
| `requirements/audio-separator.txt` | optional RoFormer runtime pins |
| `veloxvoice/models/` | first-party **model code** (not third-party weights) |
| `veloxvoice/kernels/csrc/dgx/` | first-party CUDA/C++ kernels for DGX Spark GB10 |
| `data/model/music/torch/hub/checkpoints` | Demucs weights (`TORCH_HOME` default), outside git |
| `data/model/music/separators` | Mel-Band RoFormer weights, outside git |

**Rule:** a third-party separator stays a tool in `tools/music` until we own an
optimized implementation. Do not copy Demucs, Mel-Band RoFormer or BS-RoFormer
weights/code into `veloxvoice/models` or `veloxvoice/kernels/csrc/dgx` just to
make the demo run.

## Vocal separation

Default: `htdemucs_6s` (`VELOX_DEMUCS_MODEL` default; VeloxStudio 6-stem). `htdemucs_ft` is optional legacy 2-stem fallback.

```bash
python tools/music/separate_vocals.py song.mp3 -o /tmp/stems -d cuda
# -> vocals.wav, instrumental.wav, vocals.model
```

The server uses the same adapter from the lyrics lane:

```bash
curl -X POST -F "session=<session>" http://<host>:8000/v1/audio/music/lyrics
curl http://<host>:8000/v1/audio/music/lyrics/<session>
```

When the ASR checkpoint is not loaded (`/healthz` -> `"asr": false`) the job
still completes with `stems_only: true` and returns `vocals_url` /
`instrumental_url`; the web UI shows players and download links. Attaching an
LRC preserves those URLs.

## Stem separation jobs (`/v1/audio/music/stems`)

The generic stem job is independent of lyrics/ASR and is what remote clients
(VeloxForge) should consume. It runs asynchronously, caches per session/model,
and never overwrites the original upload.

Three models are supported; the API shape is identical, only `model` changes:

| Model | Sources | Use |
| --- | --- | --- |
| `mel_band_roformer` | `vocals`, `instrumental` | **best singing-vocal quality (recommended)** |
| `htdemucs_ft` | `vocals`, `instrumental` | fast fallback |
| `htdemucs_6s` | `drums`, `bass`, `other`, `vocals`, `guitar`, `piano`, `instrumental` | piano/guitar/bass lanes |

For `htdemucs_6s`, `instrumental.wav` is the sum of the five non-vocal stems
(`drums + bass + other + guitar + piano`), peak-normalized to 0.98. For best
Vocal plus instruments, run both `mel_band_roformer` (Vocal) and
`htdemucs_6s` (Piano/Guitar/Bass) on the same session. See
[SEPARATION_BENCH.md](SEPARATION_BENCH.md) for the 2026-11-27 comparison:
Mel-Band RoFormer had the best 120 s lyric WER (0.050), low vocal bleed
(comparable to Demucs; lower on the 30 s test), and was faster than
BS-RoFormer/Voice Isolator.

```bash
# start (default model is htdemucs_6s; force=true re-runs)
curl -s -X POST -F "session=<session>" -F "model=htdemucs_6s" \
  http://<host>:8000/v1/audio/music/stems

# poll
curl -s "http://<host>:8000/v1/audio/music/stems/<session>?model=htdemucs_6s"
```

Status values: `idle` (never started), `started`/`running`/`separating`,
`done`, `stale` (files removed), `error`, `unavailable` (Demucs/RoFormer
dependency or weights not provisioned). When the cached job is complete,
`POST` returns the finished payload with `cache_hit: true` instead of
launching a new job.

Done payload:

```json
{
  "status": "done",
  "session": "<session>",
  "model": "htdemucs_6s",
  "duration": 343.629,
  "sample_rate": 44100,
  "separation_seconds": 15.28,
  "cache_hit": false,
  "sources": ["drums", "bass", "other", "vocals", "guitar", "piano", "instrumental"],
  "stems": {
    "vocals": "/v1/audio/music/score/<session>/stems/htdemucs_6s/vocals.wav",
    "drums": "/v1/audio/music/score/<session>/stems/htdemucs_6s/drums.wav",
    "bass": "/v1/audio/music/score/<session>/stems/htdemucs_6s/bass.wav",
    "other": "/v1/audio/music/score/<session>/stems/htdemucs_6s/other.wav",
    "guitar": "/v1/audio/music/score/<session>/stems/htdemucs_6s/guitar.wav",
    "piano": "/v1/audio/music/score/<session>/stems/htdemucs_6s/piano.wav",
    "instrumental": "/v1/audio/music/score/<session>/stems/htdemucs_6s/instrumental.wav"
  }
}
```

Files live under `output/music_sessions/<session>/stems/<model>/` and the
status file is `stems/<model>.json`; `GET /v1/audio/music/session/<session>`
also returns a `stems` map with the last payload per model. Stem bytes are
served by `GET /v1/audio/music/score/<session>/stems/<model>/<filename>`.

CLI equivalent (writes the same layout):

```bash
python tools/music/separate_vocals.py song.mp3 \
  -o output/music_sessions/<session> --stems -n htdemucs_6s -d cuda
```

The pre-start check (`scripts/check_music_models.py`) fetches
`data/model/music/torch/hub/checkpoints/5c90dfd2-34c22ccb.th` (~52 MB); see
`data/model/music/README.md`. On a GB10 the
validated wall/`separation_seconds` numbers are 2.36 s for 30 s audio,
5.9 s for 120 s, and 15.28 s for 343.6 s (6-stem). Budget disk: 24-bit
44.1 kHz stems are ~87 MB each for a 343 s song (7 stems ≈ 610 MB).

### Mel-Band RoFormer (recommended for vocals)

Provision the MIT checkpoint once (871 MB + 944 B config, outside git):

```bash
bash scripts/fetch_roformer_models.sh
# default: data/model/music/separators
# override: VELOX_ROFORMER_MODEL_DIR=/path/to/separators
```

The script prefers `hf-mirror.com` for the checkpoint and a GitHub release
proxy for the config, then verifies both SHA-256 hashes. It also provisions
`download_checks.json`; without it, `audio-separator` tries
`raw.githubusercontent.com` on first load (which took six minutes on our DGX
network).

Then use the same `/stems` API:

```bash
curl -s -X POST -F "session=<session>" \
  -F "model=mel_band_roformer" \
  http://<host>:8000/v1/audio/music/stems
curl -s "http://<host>:8000/v1/audio/music/stems/<session>?model=mel_band_roformer"
```

The Mel-Band model returns `vocals` + `instrumental` (its native second stem
is `other`; the adapter renames it). Validated on GB10: 3.85 s for 30 s,
7.72 s for 120 s, 20.34 s for 343.6 s, stereo 44.1 kHz PCM_16.

Requirements: `pip install --no-deps audio-separator==0.48.0` then
`pip install -r requirements/audio-separator.txt`. Keep
`rotary-embedding-torch==0.6.1`; 0.7+ changed the rotary API and made the
model return silent vocals in our test. Do not install the package's
`onnx-weekly`/`diffq` extras for this path.

The `becruily` Mel-Band fine-tune had slightly lower bleed in our test, but
its Hugging Face repo declares no license, so it is not shipped. BS-RoFormer
ep317 was slower and slightly worse on lyric WER. Inworld Voice Isolator v1
is a speech denoiser, not a music separator: it dropped most singing and had
the worst bleed.

### Current model choice

For **singing vocals**, use `mel_band_roformer` (Kimberley Jensen Mel-Band
RoFormer, MIT). It is the measured winner in
[SEPARATION_BENCH.md](SEPARATION_BENCH.md): best 120 s lyric WER, low vocal
bleed (on par with Demucs in the 60 s instrumental test), and much faster
than BS-RoFormer or Inworld Voice Isolator.

`htdemucs_6s` is the default for VeloxStudio 6-stem (Piano/Guitar/Bass lanes).
`htdemucs_ft` remains an optional zero-extra-download 2-stem fallback. For maximum vocal purity in a future upgrade, BS-RoFormer
(2025.07 / 124-band) and Mel-Band RoFormer ensembles are the candidates, but
checkpoint licenses vary; the Kim checkpoint is MIT.

## Promotion to a first-party model

Only after we implement and benchmark our own optimized path:

1. Put model code/loader in `veloxvoice/models/<name>/`.
2. Put GB10 kernels in `veloxvoice/kernels/csrc/dgx/` and expose a JIT op.
3. Keep `tools/music/separate_vocals.py` as the external fallback; add a
   backend selector that prefers the optimized path.
4. Add a parity/quality/speed gate (SDR/bleedless, numerical parity, RTF).
5. Keep weights outside the repo; record revisions/hashes in a manifest.
6. Update `.opencode/skills/veloxvoice-music/` and `references/`.

## Notes

- `demucs==4.0.1` is pinned: 4.1.x pulls `sphn`, whose aarch64 source build
  can hang. The adapter saves stems with `soundfile` because recent
  torchaudio `save()` routes through torchcodec.
- `audio-separator==0.48.0` is pinned for the RoFormer path. Install it with
  `--no-deps`; its `samplerate==0.1.0`/`resampy` pins are not used by the
  Mel-Band path, and `onnx-weekly`/`diffq` are not needed. `onnxruntime` is a
  hard import, so `requirements/audio-separator.txt` includes the CPU build.
- Never commit generated stems, model checkpoints, or session audio.
- Instrumental tracks legitimately produce a near-silent `vocals.wav`; verify
  with SheetSage2's `Vocal` track before treating it as a bug.
