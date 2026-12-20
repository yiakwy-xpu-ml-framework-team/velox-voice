# VeloxVoice — VeloxStudio benchmark suite

**Algorithm under test:** VeloxStudio Transcription (`engine=studio`, VeloxVoice).
This directory holds the evaluation of the current production pipeline on four
public MIR datasets, its frozen references, and the generated result artifacts.

- **Current results + chart:** [`accuracy.md`](accuracy.md) (numbers, per-lane
  detail, chart, what moves the metric, known-gap summary)
- **Frozen external SOTA references, protocols, comparability:** [`reference.md`](reference.md)
- **Per-item test data + CSV column dictionary:** [`results/TEST_DATA_EN.md`](results/TEST_DATA_EN.md)
- **Agent tuning, ablations, priorities and workflow:** [`accuracy-tuning.md`](../../../.opencode/skills/veloxvoice-music/references/accuracy-tuning.md)

## Dataset scope

| Dataset | Task | Evaluation scope | Raw results |
| --- | --- | --- | --- |
| MUSDB18-HQ | 4-stem source separation | official 50/50 test tracks | `results/musdb18hq.json` |
| Slakh2100 | full-pipeline multi-instrument transcription | deterministic 12/151-track redux test subset | `results/slakh2100.json` |
| GuitarSet v1.1.0 | guitar transcription | deterministic 24/360-clip mono-mic subset (zero-shot) | `results/guitarset.json` |
| IDMT-SMT-Drums v2 | drum transcription | 94/95 annotated MIX files (1 audio missing) | `results/idmt_drums.json` |

MUSDB18-HQ and IDMT-SMT-Drums evaluate all available items. Slakh2100 and
GuitarSet use deterministic subsets for fast iteration; full official test
splits (all 151 Slakh-redux test tracks, all 360 GuitarSet clips) are required
before any paper or leaderboard claim.

## Algorithm advantages

- **Hybrid production pipeline, evaluated end-to-end.** The Studio HTTP API
  (`/v1/audio/music/transcriptions?engine=studio`) runs `htdemucs_6s` stems,
  SheetSage2/MERT upstream (vocal/lead-sheet Ins, chords, melody-to-guitar
  classification, staff/playback), Basic Pitch ONNX on active guitar/bass/piano
  stems, and a lightweight drum TCN. Guitar/bass/piano are transcribed in
  parallel with thread-local ONNX Runtime sessions; harmonic-comb, ByteDance
  and SheetSage paths remain deterministic fallbacks.
- **Strong quality at realtime speed.** MUSDB separation reaches near-SOTA SDR
  at ~10.6× realtime; drums reach >96% onset F1 at ~739×; zero-shot guitar
  transcription reaches 82% F1 at ~7.5×; the full multi-instrument Slakh
  pipeline runs at ~11.35×.
- **Tiny, deployable recognizers.** Basic Pitch ONNX is 230 KB; the 6-layer
  dilated drum TCN is 0.27M parameters (~1.1 MB). 50 ms release-tail trimming
  for pitched notes and 50 ms drum event durations improve timing without
  extra models.
- **Raw recognition separated from UI thinning.** `lanes.guitar_raw` preserves
  recognized notes before `clean_guitar_lane()` produces the readable sparse
  TAB lane (`lanes.guitar`, max 7 notes/bar, ≤2 notes/onset). Benchmarks score
  the production outputs, not an offline-only pipeline.
- **Dedicated 4-stem route.** `fusion_4stem` combines Mel-Band RoFormer vocals
  with `htdemucs` 4-stem separation on the instrumental, improving MUSDB vocals
  while keeping throughput above the 10× guardrail.

## Strong datasets

![VeloxStudio accuracy vs SOTA](accuracy_benchmark.png)

- **MUSDB18-HQ (near-SOTA separation):** `fusion_4stem` reaches **9.823 dB**
  mean of 4 stem median SDR, only **−0.087 dB** behind the published top entry
  `mdx_extra_q` 9.91 dB (extra-training-data caveat) and **+0.81 dB** above the
  clean held-out `htdemucs_ft` reference 9.01 dB; vocals reach 11.47 dB.
- **IDMT-SMT-Drums v2 (strong in-domain result):** **96.82% micro / 96.72%
  macro** 3-class onset F1 with the compact TCN at ~739× realtime. Training is
  in-domain on IDMT isolated one-shots; see protocol caveats before comparing
  with external-data models.
- **GuitarSet v1.1.0 (strong zero-shot guitar):** **82.15% raw F1** at 7.54×
  realtime with the 230 KB ONNX model, versus 88.1% for the best zero-shot
  reference and 91.2% for supervised SOTA; the sparse UI lane is 75.52% F1.

Exact current numbers, per-lane breakdown and measured levers are in
[`accuracy.md`](accuracy.md). External reference values, model names/papers,
protocols and comparability caveats are kept in
[`reference.md`](reference.md) and not duplicated here.

## Weak areas and future directions

| Area | Current gap (detail in `accuracy.md`) | Next direction |
| --- | --- | --- |
| Slakh timing (P0) | onset+offset macro F1 0.270, frame macro F1 0.391; offsets weakest on piano/guitar/bass | energy-decay/release tracking, lane duration calibration, open-hat/crash separation |
| Slakh multi-instrument (P1) | macro note F1 0.450; dense-mix stem bleed/misses and zero-shot Basic Pitch domain gap | supervised Slakh fine-tuning, better separation or mix+stem voting, full 151-track run |
| GuitarSet (P1) | raw 82.15% is −9.9% relative to supervised SOTA and −6.8% to zero-shot reference; UI thinning costs 0.066 F1 / 0.157 recall | supervised guitar model/fine-tuning, full 360-clip run, UI density trade-off |
| Speed (P2) | MUSDB 10.61× vs ≥10× guardrail is tight (+6.1% overall headroom); Slakh longest track 34.80 s vs 40 s cap | preserve warm-cache headroom; measure before adding any heavy sequential model |
| Protocol (P3) | IDMT in-domain training, MUSDB `mdx_extra_q` training-data caveat, Slakh/GuitarSet subsets | align splits/protocols and submit official leaderboard evaluations |

Detailed P0–P3 actions, measured levers, negative experiments and tuning
commands live in
[`accuracy-tuning.md`](../../../.opencode/skills/veloxvoice-music/references/accuracy-tuning.md).

## Protocols in brief

- **MUSDB18-HQ:** `fusion_4stem` separation; BSSEval v4 via `museval` (1 s
  windows/hop, no permutation, `framewise_filters=False`, 22.05 kHz stereo);
  mean of the four per-stem median SDRs; SI-SDR at native 44.1 kHz.
- **Slakh2100:** full Studio API pipeline; `mir_eval` onset+pitch F1 (50 ms /
  50 cents), onset+offset F1 (offset ratio 0.2), and 10 ms frame F1 over four
  lanes (Piano/Guitar/Bass/Drums); raw `guitar_raw` scored; generated
  accompaniment, unsupported classes and unmapped percussion excluded.
- **GuitarSet v1.1.0:** Studio API per clip; raw (`lanes.guitar_raw`) and sparse
  UI (`lanes.guitar`) outputs; `mir_eval` onset+pitch F1 (50 ms / 50 cents)
  against merged JAMS `note_midi`; zero-shot.
- **IDMT-SMT-Drums v2:** `transcribe_drum_stem()` TCN; greedy one-to-one onset
  F1 at 50 ms for kick/snare/hi-hat (closed/open/crash merged to hi-hat);
  94/95 available MIX files.

Full protocol definitions and comparability notes are in
[`reference.md`](reference.md); per-item numbers are in
[`results/TEST_DATA_EN.md`](results/TEST_DATA_EN.md).

## Reproducing

All benchmark orchestration goes through the unified CLI
`tools/bench_studio.py` (implementation in `tools/music/studio_bench/`).
`benchmark/accuracy/studio/run_benchmarks.sh` wraps the full sequence.

```bash
cd /path/to/velox-voice
export VENV_PY=/path/to/venv/bin/python   # built from requirements/ (see SKILL.md)

# 1. Datasets (not committed): download into benchmark/accuracy/studio/data/
bash benchmark/accuracy/studio/prepare_data.sh
# Optional MIT Mel-Band RoFormer checkpoint for fusion_4stem:
bash scripts/fetch_roformer_models.sh

# 2. Music weights default to data/model/music (see data/model/music/README.md);
#    auto-download/check missing core weights:
"$VENV_PY" scripts/check_music_models.py

# 3. With the music server running on 127.0.0.1:8000:
PYTHON="$VENV_PY" bash benchmark/accuracy/studio/run_benchmarks.sh

# Or run individual stages / artifacts:
"$VENV_PY" tools/bench_studio.py idmt
"$VENV_PY" tools/bench_studio.py slakh --sessions-dir "$FRESH_DIR"
"$VENV_PY" tools/bench_studio.py guitarset --sessions-dir "$FRESH_DIR"
"$VENV_PY" tools/bench_studio.py musdb --separator fusion_4stem --eval-sr 22050 --separation-only
"$VENV_PY" tools/bench_studio.py report   # chart + TEST_DATA_EN.md + tables/*.csv
"$VENV_PY" tools/bench_studio.py gate     # accuracy non-regression + speed guardrails
"$VENV_PY" tools/bench_studio.py --help
```

Notes:

- **Fresh timing:** the upload API deduplicates audio by SHA-256. For
  fresh-timing runs use a fresh `VELOX_MUSIC_OUTPUT_DIR` and pass the matching
  `--sessions-dir`; cached sessions report 0 s separation.
- **SheetSage2 recovery:** a long series of fresh requests can trigger
  `CUDA error: device-side assert triggered`. Restart the server and run
  `tools/bench_studio.py guitarset --resume` (the current 24-clip run completed
  in one fresh batch). Do not run heavy GPU jobs concurrently with timing runs.
- **MUSDB two-phase run:** `run_benchmarks.sh` separates on GPU first, then
  evaluates BSSEval on CPU with 6 single-threaded workers and a large malloc
  threshold (avoids BLAS oversubscription and aarch64 TLB-shootdown storms in
  `museval`). Reuse the saved separation manifest with `--reuse-refs --eval-only`.
- **Weights:** `data/model/music/basic_pitch/nmp.onnx` (Basic Pitch, 230 KB,
  Apache-2.0, env `VELOX_BASIC_PITCH_MODEL`), `data/model/music/drum_onset_tcn.pt`
  (drum TCN), `data/model/music/separators/vocals_mel_band_roformer.ckpt`
  (RoFormer), and the standard Demucs `htdemucs` checkpoint. Provisioning and
  training details are in `data/model/music/README.md`;
  `requirements/server.txt` includes `onnxruntime>=1.17`. Missing Basic Pitch
  falls back to harmonic-comb/ByteDance/SheetSage.
- **Drum TCN retraining:** `"$VENV_PY" tools/music/train_drum_tcn.py --epochs 80
  --n-train 1500 --out data/model/music/drum_onset_tcn.pt`.
- **Results layout:** `results/` contains only current JSONs,
  `TEST_DATA_EN.md` (headline summary + per-item tables + CSV column
  dictionary) and `tables/*.csv`; no historical snapshots.
  `baseline_reference.json` outside `results/` is the frozen gate baseline.
  `data/` and `cache/` are gitignored.

## Repository layout

| Path | Purpose |
| --- | --- |
| `tools/bench_studio.py` | unified benchmark CLI: `idmt`, `slakh`, `guitarset`, `musdb`, `report`, `gate`, `prepare-slakh` |
| `tools/music/studio_bench/` | shared metrics, eval modules, chart + test-data report, regression gate, Slakh subset downloader |
| `tools/music/` | production recognizers and trainers: `basic_pitch_model.py`, `drum_model.py`, `separate_vocals.py`, `separate_fusion.py`, `train_drum_tcn.py` |
| `benchmark/accuracy/studio/run_benchmarks.sh` | end-to-end wrapper for the full benchmark sequence |
| `benchmark/accuracy/studio/prepare_data.sh` | downloads the four datasets into `benchmark/accuracy/studio/data/` |
| `benchmark/accuracy/studio/accuracy.md` + `accuracy_benchmark.png` | human-readable current accuracy report + chart |
| `benchmark/accuracy/studio/reference.md` | frozen external references, protocols, sources |
| `benchmark/accuracy/studio/results/` | current result JSONs, `TEST_DATA_EN.md`, `tables/*.csv` |
| `benchmark/accuracy/studio/baseline_reference.json` | frozen gate baseline |
| `benchmark/accuracy/studio/subsets/` | deterministic Slakh2100 and GuitarSet subset manifests |

## Dataset licenses and sources

- **MUSDB18-HQ** — research-only corpus (SigSep/Zenodo record 3338373; mirror
  `danjacobellis/musdb18HQ` on Hugging Face). Do not redistribute audio.
- **Slakh2100** — CC-BY-NC-SA 4.0 (Zenodo record 4599662; mirror
  `DreamyWanderer/Slakh2100-FLAC-Redux-Reduced` and metadata mirror
  `aashishbishow/slakh2100_midi_only_redux`).
- **GuitarSet v1.1.0** — CC-BY 4.0 (Zenodo record 3371780; mirror
  `Emulated-Inc/guitar-tablature-transcription`).
- **IDMT-SMT-Drums v2** — Fraunhofer IDMT, CC-BY-NC-ND 4.0 (Zenodo record
  7544164; Kaggle mirror `notptsp/idmt-smt-drums-v2`). Our drum TCN weights are
  derived from its `*_train.wav` one-shots: treat as research-only until legal
  review confirms derivative redistribution / commercial-use terms.
- **Mel-Band RoFormer vocal checkpoint** — MIT license via
  `scripts/fetch_roformer_models.sh`; **Demucs htdemucs** follows the upstream
  Demucs model license.
- **Basic Pitch ONNX model** — Spotify Basic Pitch (ICASSP 2022), Apache-2.0
  (`tools/music/LICENSE-basic-pitch`); weights are not committed and are
  provisioned by `scripts/check_music_models.py`.
