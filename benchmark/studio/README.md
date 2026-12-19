# VeloxVoice — VeloxStudio benchmark suite

**Repository:** VeloxVoice. **Algorithm under test:** VeloxStudio Transcription
algorithm (`engine=studio`). This directory contains
the accuracy and processing-time evaluation of VeloxStudio on four public MIR
datasets (Phase 0/1 update 2026-12-18):

| Dataset | Task | Data used | Result file |
| --- | --- | --- | --- |
| MUSDB18-HQ | 4-stem source separation | official 50-track test split | `results/musdb18hq.json` |
| Slakh2100 | full-pipeline multi-instrument transcription | deterministic 12-track test subset | `results/slakh2100.json` |
| GuitarSet v1.1.0 | guitar transcription | deterministic 24-clip subset (mono mic) | `results/guitarset.json` |
| IDMT-SMT-Drums v2 | drum transcription | 94 annotated MIX tracks | `results/idmt_drums.json` |

All metrics and timings below are from `results/*.json`. A compact auto-generated
summary is written by `summarize.py` to `results/RESULTS.md`; the detailed English report
(test data, advantages, modifications, caveats) is in `BENCHMARK_REPORT_EN.md`;
complete per-item English test data tables are in `results/TEST_DATA_EN.md` and
`results/tables/*.csv`; frozen external references are in
`SOTA_REFERENCES.md`; the regression gate is `regression_gate.py` with
`baseline_reference.json`.

Hardware: NVIDIA GB10 (CUDA), 20 CPU cores, 121 GiB RAM (shared host; timings
are wall-clock measurements, not isolated-machine benchmarks). Software: Python
virtual environment built from `requirements/requirements-cuda.txt` (PyTorch
2.14.1+cu130, CUDA 13.0; see `requirements/`), production VeloxVoice API server
(VeloxStudio runs as `engine=studio`) on
`127.0.0.1:8000` (SheetSage2 + MERT-v2-FullSong, `VELOX_DEMUCS_MODEL=htdemucs_6s`
default for the Studio 6-stem lanes; `htdemucs_ft` is optional legacy 2-stem
fallback; `fusion_4stem` is the 4-stem MUSDB route).

## Headline results (2026-12-18 update)

| Benchmark | Metric | Pre-improvement | **Current** | Approx. reference / SOTA |
| --- | --- | ---: | ---: | ---: |
| MUSDB18-HQ | BSSEval SDR mean of 4 stem medians (dB) | 8.24 | **9.82** | mdx_extra_q 9.91; htdemucs_ft 9.01; htdemucs_6s 8.26 |
| MUSDB18-HQ | separation RTF (audio / wall) | 22.07x | **10.61x** | guardrail >= 10x |
| Slakh2100 (12-track) | macro note F1 (Piano/Guitar/Bass/Drums) | 0.1750 | **0.3610** | MT3 0.79 *frame* F1 (supervised/all-instrument, not directly comparable) |
| Slakh2100 (12-track) | 10 ms frame macro F1 / onset+offset macro F1 | — | **0.2550 / 0.0671** | Phase 0 added metrics |
| Slakh2100 (12-track) | full-pipeline RTF | 11.0x | **9.5x** | guardrail >= 5x |
| GuitarSet (24-clip) | raw note F1 (onset+pitch) | 0.4589 | **0.6026** | ~0.86–0.91 supervised SOTA |
| GuitarSet (24-clip) | final UI guitar lane note F1 (recall) | 0.2731 (0.1902) | **0.5046 (0.4231)** | Phase 1 target >=0.40 F1 / >=0.40 recall |
| GuitarSet (24-clip) | median clip / overall fresh RTF | 7.93x | **7.99x / 7.63x** | guardrail >= 5x |
| IDMT-SMT-Drums v2 | micro onset F1 (50 ms) [macro] | 0.7059 [0.6667] | **0.9682 [0.9672]** | N2N 94.9, ADTOF 94.67 (supervised refs) |
| IDMT-SMT-Drums v2 | processing speed | ~800x | **~739x** (processing sum) | guardrail >= 200x |

### Approximate ranking interpretation (as of 2026-12-18)

* **MUSDB18-HQ** — our new `fusion_4stem` backend reaches **9.823 dB** under
  the same BSSEval v4 protocol, **+1.56 dB over htdemucs_6s** and **+0.81 dB
  over htdemucs_ft** on the StemSplit 2026 leaderboard values
  (`mdx_extra_q` 9.91, `htdemucs_ft` 9.01, `htdemucs` 8.69, `htdemucs_6s`
  8.26). It is **0.09 dB behind the top published entry `mdx_extra_q`** and
  first among configurations still running at >=10x realtime (our measured
  `mdx_extra_q` run on one track was ~3.8x realtime, ~53 s for a 200 s
  track). No official leaderboard submission has been made yet; the value is
  our reproduction under the documented protocol, 22.05 kHz BSSEval
  (pilot delta vs 44.1 kHz < 0.02 dB) and direct 4-stem `other`.
* **Slakh2100** — macro note F1 rose **0.175 -> 0.361** (+0.186 absolute):
  piano 0.042 -> 0.431, guitar 0.035 -> 0.125, bass 0.127 -> 0.239, drums
  0.496 -> 0.649. Still far below supervised MT3-level multi-instrument
  transcription (78–79% frame F1 on all instruments); our comparable 10 ms
  frame macro F1 is 0.255 (piano 0.277, guitar 0.180, bass 0.303, drums
  0.261). This is the largest remaining gap.
* **GuitarSet** — zero-shot raw note F1 rose **0.459 -> 0.603** and the
  sparse UI lane **0.273 -> 0.505**, passing the Phase 1 targets
  (raw >=0.60; UI recall 0.423 >=0.40 and F1 0.505 >=0.40) while staying
  sparse (max 7 notes/bar, <=2 notes/onset). Still below supervised guitar
  transcription SOTA (~0.86–0.91) because recognition remains zero-shot
  (no GuitarSet training / weights).
* **IDMT-SMT-Drums** — the new lightweight supervised TCN reaches **0.9682
  micro / 0.9672 macro** onset F1, ~1.9 points above the quoted N2N 94.9 /
  ADTOF 94.67 references, while processing 94 tracks (1431 s audio) in
  1.94 s (~739x realtime). Caveat: this is in-domain supervised training on
  IDMT's isolated `*_train.wav` one-shots (synthetic mixtures), not
  zero-shot; reference models differ in splits/input (drum stems vs MIX) and
  matching protocol, so treat it as an in-domain benchmark result rather
  than a directly submitted leaderboard rank.

## Phase 0/1 changes implemented (2026-12-18)

1. **Drums: lightweight TCN onset model + postprocess**
   - `tools/music/train_drum_tcn.py` trains a 6-layer dilated TCN (128 ch,
     64-band log-mel, 10 ms hop, ~1.1 MB checkpoint) on 1500 synthetic
     mixtures rendered from IDMT isolated `*_train.wav` one-shots; weights at
     `data/model/music/drum_onset_tcn.pt`.
   - `tools/music/drum_model.py` loads/caches the model, peak-normalises
     audio for gain invariance, and decodes kick/snare/hi-hat onset
     probabilities (thresholds 0.92/0.95/0.85; 60 ms min distance).
   - `studio_engine.transcribe_drum_stem()` uses the TCN path by default with
     the original band-flux detector as fallback; high-band decay splits
     hi-hat into closed/open/crash; TCN hits get only a tight 15 ms grid snap
     so uncertain external BPM grids cannot move frame-accurate onsets.
   - Adds `detector` field, keeps `bpm`/`duration`-free API; speed unchanged
     on GPU (94 IDMT files in 2.08 s wall including model load).
2. **Pitch lanes: harmonic-comb + evidence filtering + ByteDance piano**
   - Guitar stem: octave-ghost suppression (accept extra chord tone only at
     confidence >=0.80, skip octave-related duplicates, max 2 notes/onset),
     onset flux floor 0.20, top-4 candidate pool, raised track limits
     (max_onsets 1200, max_notes 1200/1500).
   - Bass stem: monophonic top-1 candidate with onset flux floor 0.15, raised
     limits (max_onsets 900, max_notes 1500).
   - `studio_engine.assemble_guitar_raw_notes()` filters SheetSage Ins notes
     by local RMS evidence in the separated guitar stem (>=1.0x stem RMS),
     then merges with stem comb notes; shared by `build_studio_bundle()` and
     `eval_guitarset.py`.
   - Studio piano: when the piano stem is active, ByteDance high-resolution
     piano CRNN (`piano_engine.transcribe_a`, now cached model + batched 16
     segments at native fp16-capable frontend, ~5.6 s for a 4-minute stem)
     replaces SheetSage lead-sheet piano notes for recognized `piano_r`
     (raw velocity >=50 filter); SheetSage Ins remains fallback. Generated
     accompaniment is kept as source `generated-chords` (excluded from
     Slakh accuracy; UI-only).
   - Display thinning `clean_guitar_lane()` decoupled from recognition:
     production parameters `repeat_tol=0.06, octave_tol=0.04, cluster_tol=0,
     max_notes_per_bar=7, min_onset_gap=0.10, max_notes_per_onset=2` keep up
     to two notes per onset (chord dyad) and are cluster-aware; legacy
     explicit params still work for tests.
3. **MUSDB 4-stem backend: `fusion_4stem`**
   - `tools/music/separate_fusion.py`: MIT Mel-Band RoFormer (cached
     audio-separator instance, native fp16, 44.1 kHz) produces vocals +
     instrumental; Demucs v4 `htdemucs` (cached single 4-source model,
     overlap 0.15) separates the instrumental into drums/bass/other; vocals
     come from RoFormer. Output layout `stems/fusion_4stem/{drums,bass,other,
     vocals}.wav`, stage timing breakdown.
   - Routed through `tools/music/separate_vocals.py::separate_stems`,
     `/v1/audio/music/stems` (`model=fusion_4stem`), API `_stem_names`, and
     `benchmark/studio/eval_musdb.py --separator fusion_4stem`; legacy
     `htdemucs_6s` fallback remains the default in `build_studio_bundle`
     until the Studio 6-stem selector is benchmarked separately.
4. **Phase 0 evaluation governance**
   - Slakh: added 10 ms frame F1 + onset+offset F1 (offset ratio 0.2) per lane
     and macro; timing stage breakdown in `studio_tracks.json`.
   - IDMT: bootstrap 95% CIs (1000 resamples over files, seed 20261218) for
     micro/macro and per family; updated protocol notes.
   - GuitarSet: raw recognition definition now matches production; protocol
     records display-thinning parameters and RMS evidence filter.
   - Frozen external references (`SOTA_REFERENCES.md`), pre-improvement
     baseline (`baseline_reference.json`), old result snapshots
     (`results/*.pre_*.json`), and an automated gate (`regression_gate.py`)
     checking accuracy non-regression and speed guardrails.
   - Pre-improvement baseline: MUSDB 8.238 dB; Slakh macro 0.17499;
     GuitarSet raw 0.45891 / final 0.27309; IDMT micro 0.70592 / macro 0.66667.

## Datasets and protocol

### 1. MUSDB18-HQ — separation (`eval_musdb.py`, `--separator fusion_4stem`)

* **Data**: official 50-track test split from `danjacobellis/musdb18HQ`
  validation parquet shards (50 tracks x 5 WAVs: mixture, drums, bass, other,
  vocals), extracted to `cache/musdb18hq/refs/`.
* **Pipeline**: production `tools/music/separate_vocals.py::separate_stems`
  with `model="fusion_4stem"`: Mel-Band RoFormer vocals/instrumental split
  (MIT checkpoint `vocals_mel_band_roformer.ckpt`), then `htdemucs` 4-stem on
  the instrumental; `other` is the direct `htdemucs` other stem (4-stem
  output, no guitar/piano fold). Models are process-cached; the first track
  includes checkpoint load, subsequent tracks reuse warm models. Separation
  timing is phase 1 (GPU only, sequential, no BSSEval contention).
* **Metrics**: BSSEval v4 via `museval.metrics.bss_eval`
  (`window=1.0 s`, `hop=1.0 s`, `compute_permutation=False`,
  `framewise_filters=False`) on stereo signals resampled 44.1 kHz -> 22.05 kHz
  for CPU tractability (pilot-track SDR delta < 0.02 dB). Per-track value is
  the median over time frames; per-stem value is the median across tracks;
  overall SDR is mean of the four per-stem medians (leaderboard convention).
  Full-track SI-SDR at native 44.1 kHz stereo is also reported.
* **Timing**: separation wall per track (stage sums vocal+instrument),
  total/mean/median, RTF median, overall audio/separation ratio, separate CPU
  evaluation wall. BSSEval pass uses 6 CPU workers with single-thread BLAS.
* **Reference**: StemSplitio `stem-separation-benchmark-2026` leaderboard
  (fetched 2026-12-18; see `SOTA_REFERENCES.md`).

### 2. Slakh2100 — full Studio pipeline (`eval_slakh.py`)

* **Data**: 12-track deterministic subset of the official Slakh2100 test split
  (`subsets/slakh2100_test_subset.json`, seed 20261218; `mix.flac`,
  `all_src.mid`, `metadata.yaml` from the FLAC-redux-reduced mirror). Tracks:
  Track01876, Track01880, Track01886, Track01929, Track01967, Track01973,
  Track01976, Track01978, Track02016, Track02040, Track02047, Track02094.
  Total audio: 3250.28 s.
* **Pipeline**: production HTTP API (`/v1/audio/music/upload` then
  `/v1/audio/music/transcriptions?engine=studio`): SheetSage2 + htdemucs_6s
  separation + ByteDance piano CRNN on piano stem (velocity >=50) +
  harmonic-comb guitar/bass + TCN drums + chord/harmony bundle. All 12 tokens
  were fresh sessions in the final run (no separation cache reuse).
* **Ground truth**: notes from `all_src.mid` mapped via `metadata.yaml`
  `inst_class` to the four supported lanes (Piano/Guitar/Bass/Drums).
  Studio-generated accompaniment (`source=generated-chords`), unsupported
  Slakh instrument classes, and unmapped GM percussion pitches are ignored.
* **Metrics**: `mir_eval` onset+pitch note F1 (50 ms / 50 cents, offsets
  ignored), plus onset+pitch+offset F1 (offset ratio 0.2), plus 10 ms
  frame-level multi-pitch F1 (MIDI 21..108 for pitched lanes, lane id 0..4
  for drums; frame is positive while `onset <= t < offset`).
  Drums are also reported as 5 lane classes (kick/snare/closed_hat/open_hat/
  crash) and per-drum-lane scores are stored per track.
* **Timing**: per-track `transcribe_wall_seconds` (upload -> SheetSage2 ->
  Demucs -> piano/guitar/bass/drums lanes -> response), server
  `studio_elapsed_seconds`, `separation_seconds`, stage breakdown inside
  `studio_tracks.json`, audio duration, RTF; total wall.

### 3. GuitarSet v1.1.0 — guitar lane (`eval_guitarset.py`)

* **Data**: 24-clip deterministic subset (`subsets/guitarset_subset.json`):
  4 clips per guitarist (2 comp + 2 solo) from the 360-clip corpus, using
  `audio_mono-mic` 44.1 kHz mono WAV and JAMS `note_midi` across all strings.
  Total audio: 514.27 s.
* **Pipeline**: production Studio API (`engine=studio`) per clip. All 24
  sessions in the final run were fresh (created in two batches because
  SheetSage2 on this GB10 host hit its known CUDA device-side assert after 18
  sequential fresh requests; server restarted and `--resume` completed the
  remaining 6 clips; no cached separation sessions were reused).
* **Two outputs scored**:
  * `raw`: recognized guitar notes before display thinning — guitar-stem
    harmonic-comb notes (octave-ghost suppression, top-4 pool, onset flux
    floor 0.20, max 2 notes/onset) + RMS-validated SheetSage Ins notes,
    deduped.
  * `final`: `studio_tracks.json` `lanes.guitar` after `clean_guitar_lane()`
    with the dynamic sparse-display settings (max 7 notes/bar, <=2 notes/
    onset, repeat/octave tolerances 0.06/0.04, onset gap 0.10) — what the
    piano-staff TAB UI renders.
* **Metric**: `mir_eval` onset+pitch F1 (50 ms / 50 cents, offsets ignored),
  MIDI rounded to integers.
* **Timing**: upload, transcription wall, server studio elapsed, separation
  seconds, RTF; all 24 clips fresh: mean 2.807 s, median 2.736 s, max 3.923 s;
  fresh separation mean 1.627 s; median clip RTF 7.99x, overall RTF 0.131 (7.63x realtime).
* **Reference**: supervised GuitarSet note F1 ~0.86–0.91 (GAPS 86.1%,
  SpecTNT ~90.7%, High-Resolution GS+FL 89.7%; protocols differ). Our
  recognition remains zero-shot.

### 4. IDMT-SMT-Drums v2 — drum transcription (`eval_idmt_drums.py`)

* **Data**: all 94 annotated MIX tracks with available audio under
  `IDMT-SMT-DRUMS-V2/audio` (95 XMLs; one missing MIX audio skipped).
  Families: WaveDrum 70, RealDrum 13, TechnoDrum 11. Total audio: 1431.05 s.
* **Pipeline**: production `studio_engine.transcribe_drum_stem(audio,
  out_dir=None, bpm=None, duration=dur)` — TCN onset model (trained on the
  dataset's isolated `*_train.wav` one-shots via `tools/music/train_drum_tcn.py`)
  + postprocess bleed/dedupe/weak-hit filter with tight 15 ms grid snap
  (bpm=None here so no snapping).
* **Ground truth**: XML annotation events (`KD`→kick, `SD`→snare,
  `HH`→hi-hat); Studio closed/open/crash lanes are merged into `hh`.
* **Metric**: greedy one-to-one onset matching, 50 ms tolerance; per-class
  P/R/F1, micro F1 from pooled TP/FP/FN, macro F1; broken down by drum family;
  bootstrap 95% confidence intervals over files (1000 resamples, seed
  20261218).
* **Timing**: per-file processing seconds, total wall, mean/median, RTF
  (processing seconds / audio seconds).
* **Reference**: sota2 IDMT-SMT-Drums onset F1 listing — N2N 94.9%, ADTOF
  94.67%, N2N 93.74%, DT-Ensemble 91.49%, OaF Drums 85.72%,
  hFT-Transformer 70.61% (supervised; splits/inputs differ — see
  `SOTA_REFERENCES.md` caveats).

## Detailed results (2026-12-18)

### MUSDB18-HQ (50 tracks, official test split)

| Stem | BSSEval SDR median (dB) | SIR median | SAR median | ISR median | SI-SDR mean (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drums | 10.35 | 16.44 | 9.02 | 17.01 | 9.80 |
| Bass | 10.00 | 16.35 | 6.07 | 8.25 | 7.77 |
| Other (4-stem direct) | 7.47 | 9.67 | 6.26 | 14.91 | 5.96 |
| Vocals (RoFormer) | 11.47 | 18.25 | 9.55 | 20.40 | 11.61 |
| **Mean of stem medians** | **9.82** | — | — | — | 8.78 (overall mean) |

* Mean of per-stem SDR medians: **9.8233 dB**. Track-macro mean 9.5571 dB
  (median 9.5627 dB); overall SDR median across all track x stem values 9.40
  dB. SI-SDR overall mean 8.7844 dB (median 8.8208 dB).
* vs StemSplit 2026 references: mean +1.563 dB over `htdemucs_6s` (8.26),
  +0.813 dB over `htdemucs_ft` (9.01), +1.133 dB over `htdemucs` (8.69),
  -0.087 dB vs `mdx_extra_q` (9.91). Per stem vs `mdx_extra_q` (drums 11.42,
  bass 11.49, other 7.67, vocals 9.04): drums -1.07, bass -1.49, other -0.20,
  vocals **+2.43 dB** — the fusion wins decisively on vocals and nearly
  matches `other`, while drums/bass remain the gap to the top entry.

| Quantity | Value |
| --- | ---: |
| Tracks evaluated | 50/50, 0 errors, all fresh separation |
| Total audio | 12,470.98 s |
| Separation wall | 1175.232 s |
| Mean / median per track | 23.504 s / 23.899 s |
| Per-track RTF median | 10.482x realtime |
| Overall RTF (audio / separation) | **10.612x realtime** |
| Stage sums (vocal / instrument) | 779.514 s / 394.614 s |
| BSSEval eval wall (6 workers, 22.05 kHz) | 242.436 s |
| Combined separation + evaluation wall | 1417.668 s (~23.6 min) |

### Slakh2100 (12-track test subset)

| Lane | Precision | Recall | F1 | TP / FP / FN | Frame F1 (mean) | Onset+offset F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Piano | 0.4024 | 0.4637 | **0.4309** | 5434 / 8069 / 6286 | 0.2765 | 0.1338 |
| Guitar (final UI lane) | 0.3375 | 0.0766 | **0.1248** | 1685 / 3308 / 20321 | 0.1801 | 0.0412 |
| Bass | 0.2686 | 0.2155 | **0.2391** | 1172 / 3192 / 4266 | 0.3026 | 0.0800 |
| Drums (5-lane joint) | 0.6769 | 0.6237 | **0.6492** | 9350 / 4463 / 5642 | 0.2606 | 0.0136 |

Macro note F1 **0.36101**, micro F1 0.38844; frame macro F1 0.25495;
onset+offset macro F1 0.06714. Drum per-lane pooled F1: kick 0.7934, snare
0.6919, closed_hat 0.5835, open_hat 0.2134, crash 0.0261.

Per-track timing and scores (`wall` = transcribe_wall_seconds; `studio` =
server studio_elapsed_seconds; `sep` = separation_seconds; all fresh):

| Track | Audio (s) | Wall (s) | Studio (s) | Sep (s) | Piano F1 | Guitar F1 | Bass F1 | Drums F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track01876 | 258.98 | 28.55 | 23.40 | 10.57 | 0.297 | 0.260 | 0.334 | 0.769 |
| Track01880 | 246.50 | 31.13 | 22.45 | 10.97 | 0.421 | 0.034 | 0.048 | 0.678 |
| Track01886 | 268.89 | 26.86 | 22.51 | 11.45 | 0.247 | 0.184 | 0.010 | 0.197 |
| Track01929 | 244.92 | 25.74 | 20.73 | 10.03 | 0.445 | 0.278 | 0.316 | 0.448 |
| Track01967 | 252.19 | 24.49 | 19.68 | 9.12 | 0.000 | 0.049 | 0.231 | 0.629 |
| Track01973 | 267.40 | 25.32 | 21.19 | 10.52 | 0.693 | 0.049 | 0.108 | 0.711 |
| Track01976 | 262.81 | 28.54 | 22.15 | 10.28 | 0.134 | 0.232 | 0.614 | 0.626 |
| Track01978 | 303.18 | 29.86 | 24.63 | 11.99 | 0.315 | 0.179 | 0.253 | 0.376 |
| Track02016 | 253.26 | 29.07 | 22.52 | 10.66 | 0.244 | 0.128 | 0.000 | 0.589 |
| Track02040 | 236.78 | 24.57 | 19.26 | 9.59 | 0.513 | 0.239 | 0.313 | 0.723 |
| Track02047 | 367.33 | 38.89 | 30.45 | 14.14 | 0.468 | 0.063 | 0.173 | 0.781 |
| Track02094 | 288.02 | 29.31 | 22.43 | 11.97 | 0.114 | 0.110 | 0.184 | 0.691 |

Processing time summary:

| Quantity | Value |
| --- | ---: |
| Total benchmark wall (12 tracks, includes eval) | 345.628 s |
| Sum of transcribe wall | 342.32 s |
| Mean transcribe wall / track | 28.53 s (min 24.49, max 38.89) |
| Server studio elapsed sum / mean | 271.40 s / 22.62 s |
| Separation sum / mean | 131.29 s / 10.94 s |
| Total audio | 3250.28 s |
| Overall RTF (audio / transcribe wall) | 0.1053 (**9.50x realtime**) |

### GuitarSet v1.1.0 (24-clip subset)

| Output | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| Raw recognized guitar notes | 0.5986 | 0.6066 | **0.6026** | 1636 / 1097 / 1061 |
| Final Studio guitar lane (UI) | 0.6252 | 0.4231 | **0.5046** | 1141 / 684 / 1556 |

Processing time summary (all 24 clips fresh sessions):

| Quantity | Value |
| --- | ---: |
| Clips evaluated | 24/24, 0 errors |
| Total audio | 514.27 s |
| Transcribe wall sum / mean / median / max | 67.36 s / 2.807 s / 2.736 s / 3.923 s |
| Server studio elapsed sum | 42.34 s |
| Separation sum / mean | 39.05 s / 1.627 s |
| Overall RTF (audio / transcribe wall) | 0.131 (**7.63x realtime**) |

Per-clip F1 ranges: raw 0.421–0.809, final 0.295–0.840. Mean F1 for comp clips
(12): raw 0.556, final 0.442; solo clips (12): raw 0.706, final 0.628.

### IDMT-SMT-Drums v2 (94 MIX tracks)

| Class | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| Kick | 0.9769 | 0.9922 | **0.9845** | 2154 / 51 / 17 |
| Snare | 0.9167 | 0.9886 | **0.9513** | 1475 / 134 / 17 |
| Hi-hat (closed+open+crash) | 0.9671 | 0.9648 | **0.9659** | 4081 / 139 / 149 |

Micro F1 **0.96817** (bootstrap 95% CI 0.9587–0.9767), macro F1 **0.96723**
(95% CI 0.9561–0.9765).

By drum family:

| Family | Kick F1 | Snare F1 | HH F1 | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WaveDrum (70) | 0.9894 | 0.9491 | 0.9709 | 0.9720 | 0.9698 |
| RealDrum (13) | 0.9734 | 0.9772 | 0.9696 | 0.9721 | 0.9734 |
| TechnoDrum (11) | 0.9681 | 0.9309 | 0.9345 | 0.9428 | 0.9445 |

Processing time summary:

| Quantity | Value |
| --- | ---: |
| Files evaluated | 94/94, 0 errors |
| Total wall | 2.079 s |
| Sum per-file processing | 1.937 s |
| Mean / median per file | 0.0206 s / 0.0127 s |
| Total audio | 1431.05 s |
| RTF (processing / audio) | 0.00135 (**~739x realtime**) |

## Reproducing

```bash
cd /path/to/velox-voice
export VENV_PY=/path/to/venv/bin/python   # built from requirements/ (see SKILL.md template)
# Music weights default to data/model/music (see data/model/music/README.md);
# "python scripts/check_music_models.py" auto-downloads missing core weights.
# 1. Download datasets into benchmark/studio/data (not committed)
bash benchmark/studio/prepare_data.sh
# Optional: fetch the MIT Mel-Band RoFormer checkpoint used by fusion_4stem
bash scripts/fetch_roformer_models.sh
# 2. With the music server running on 127.0.0.1:8000:
#    IDMT, Slakh, GuitarSet, MUSDB fusion separation + BSSEval, summary, gate
PYTHON="$VENV_PY" bash benchmark/studio/run_benchmarks.sh
# 3. Or regenerate compact summary / run gate separately
"$VENV_PY" benchmark/studio/summarize.py
"$VENV_PY" benchmark/studio/regression_gate.py
# 4. Retrain the drum TCN from IDMT isolated *_train.wav one-shots
"$VENV_PY" tools/music/train_drum_tcn.py \
  --epochs 80 --n-train 1500 --out data/model/music/drum_onset_tcn.pt
```

Notes:

* SheetSage2 on this host can hit `CUDA error: device-side assert triggered`
  after many sequential fresh requests under GPU contention. Restart the
  server with `scripts/run_music_server.sh` and resume GuitarSet with
  `eval_guitarset.py --resume` (in our final run it triggered after 18 fresh
  clips; the remaining 6 completed after restart). Do not run heavy GPU
  separation concurrently with SheetSage2 requests when measuring timings.
* The upload API deduplicates identical audio by SHA-256 and reuses the
  existing session. For fresh-timing runs, use a fresh output directory
  (`VELOX_MUSIC_OUTPUT_DIR=/tmp/opencode/fresh_music_sessions`) and pass the
  matching `--sessions-dir` to `eval_slakh.py` / `eval_guitarset.py`; otherwise
  separation is a cache hit (0 s) and timings are not comparable.
* MUSDB has two phases (`--separation-only` writes
  `cache/musdb18hq/separation_manifest_fusion_4stem.json`, then
  `--reuse-refs --eval-only --separator fusion_4stem`) so separation timing is
  measured without CPU BSSEval contention and metric evaluation can be rerun
  cheaply. The BSSEval pass uses 6 workers with
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  NUMEXPR_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=1073741824
  MALLOC_TRIM_THRESHOLD_=-1` (without single-threaded BLAS each worker spawns
  dozens of threads; without the malloc threshold, museval's per-window
  `fftconvolve` allocations repeatedly mmap/munmap large buffers causing
  aarch64 TLB-shootdown storms ~8x slower).
* `fusion_4stem` needs `vocals_mel_band_roformer.ckpt`/`.yaml` in
  `data/model/music/separators` (or `VELOX_ROFORMER_MODEL_DIR`) and the
  standard Demucs `htdemucs` checkpoint (default `TORCH_HOME`:
  `data/model/music/torch`). The drum TCN weights live at
  `data/model/music/drum_onset_tcn.pt`; training/download details are in
  `data/model/music/README.md`.
* The benchmark excludes `data/` and `cache/` from version control; result
  JSONs in `results/` are small and reproducible from the scripts. Pre-update
  snapshots are retained as `results/*.pre_*.json`.

## File map

| Path | Purpose |
| --- | --- |
| `common.py` | shared metrics (mir_eval note/onset P/R/F1, frame F1, bootstrap CI, SI-SDR, museval BSSEval), timing, JSON helpers |
| `eval_musdb.py` | MUSDB18-HQ separation (`--separator htdemucs_6s|fusion_4stem`) + BSSEval/SI-SDR + stage timing |
| `eval_slakh.py` | Slakh2100 full Studio API pipeline evaluation incl. frame/onset+offset F1 |
| `eval_guitarset.py` | GuitarSet raw/final guitar lane evaluation (`--resume` supported) |
| `eval_idmt_drums.py` | IDMT-SMT-Drums onset evaluation incl. bootstrap CI + family breakdown |
| `summarize.py` | renders `results/RESULTS.md` from result JSONs |
| `export_test_data.py` | exports `results/TEST_DATA_EN.md` + `results/tables/*.csv` + data dictionary |
| `BENCHMARK_REPORT_EN.md` | full English benchmark report (test data, advantages, modifications, caveats, submission readiness) |
| `results/TEST_DATA_EN.md` | complete English Markdown test-data tables (all tracks/clips/files) |
| `results/tables/*.csv` + `results/tables/README.md` | machine-readable test data exports + column dictionaries |
| `regression_gate.py` | accuracy non-regression + speed guardrail gate |
| `baseline_reference.json` | frozen pre-improvement accuracy baseline + defaults |
| `SOTA_REFERENCES.md` | locked external SOTA values, protocols, sources (2026-12-18) |
| `prepare_data.sh` / `prepare_slakh.py` | dataset download scripts (data is gitignored) |
| `run_benchmarks.sh` | end-to-end runner (fusion 4-stem + summary + gate) |
| `subsets/slakh2100_test_subset.json` | deterministic 12-track Slakh2100 test subset |
| `subsets/guitarset_subset.json` | deterministic 24-clip GuitarSet subset |
| `results/*.json` | full per-track/per-clip/per-file scores and timings |
| `results/*.pre_*.json` | pre-improvement snapshots for before/after comparison |
| `tools/music/separate_fusion.py` | Mel-Band RoFormer + htdemucs 4-stem fusion backend |
| `tools/music/train_drum_tcn.py` | reproducible drum TCN training script |
| `tools/music/drum_model.py` + `data/model/music/drum_onset_tcn.pt` | TCN inference wrapper + weights |

## Dataset licenses and sources

* **MUSDB18-HQ** — research-only corpus (SigSep/Zenodo record 3338373; mirror
  `danjacobellis/musdb18HQ` on Hugging Face). Do not redistribute audio.
* **Slakh2100** — CC-BY-NC-SA 4.0 (Zenodo record 4599662; mirror
  `DreamyWanderer/Slakh2100-FLAC-Redux-Reduced` and metadata mirror
  `aashishbishow/slakh2100_midi_only_redux`).
* **GuitarSet v1.1.0** — CC-BY 4.0 (Zenodo record 3371780; mirror
  `Emulated-Inc/guitar-tablature-transcription`).
* **IDMT-SMT-Drums v2** — Fraunhofer IDMT, CC-BY-NC-ND 4.0 (Zenodo record
  7544164; Kaggle mirror `notptsp/idmt-smt-drums-v2`). Our drum TCN weights
  are derived from its `*_train.wav` one-shots: treat as research-only until
  legal review confirms derivative redistribution / commercial-use terms.
* **Mel-Band RoFormer vocal checkpoint** — MIT license (Kimberley Jensen)
  via `scripts/fetch_roformer_models.sh`; **Demucs htdemucs** checkpoint
  follows the upstream Demucs model license.

Data and separated caches under `benchmark/studio/data` and
`benchmark/studio/cache` are not committed.
