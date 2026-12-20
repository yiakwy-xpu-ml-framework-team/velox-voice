# VeloxStudio accuracy tuning, gaps, and benchmark workflow

Agent-facing companion to `benchmark/accuracy/studio/accuracy.md` (human-readable
results), `benchmark/accuracy/studio/README.md` (protocols + reproduction) and
`benchmark/accuracy/studio/reference.md` (frozen external references).
Use this file before changing recognition logic or claiming accuracy gains.

## Current scheme (source of truth)

- **Entrypoint:** `veloxvoice/audio/music/studio_engine.py::build_studio_bundle`.
- **Upstream SheetSage2/MERT:** `_load_session()` reads `playback.json` /
  `chord.lab` / `score.abc`; SheetSage2/MERT remains the main upstream engine
  for vocal/lead-sheet Ins melody, chord labels, melody-to-guitar classification
  (`classify_melody_notes`) and staff/playback seed. It is not the
  polyphonic piano-stem note recognizer.
- **Stems:** `ensure_stems()` -> `htdemucs_6s` (default `VELOX_DEMUCS_MODEL`);
  cached under `<session>/stems/htdemucs_6s/{drums,bass,other,vocals,guitar,piano}.wav`.
- **Guitar/bass/piano recognition:** `_run_basic_pitch_lanes()` runs
  `tools/music/basic_pitch_model.py` on active stems in parallel with
  thread-local ONNX Runtime sessions. Guitar uses the guitar-specific decoder;
  bass uses confidence >= 0.50; piano uses full MIDI 21..108. Results are
  release-tail-trimmed by 50 ms.
  - `recognize_guitar_raw_notes()` is the shared production guitar path
    (Studio, Guitar engine, GuitarSet eval). Fallback is
    `assemble_guitar_raw_notes()` (harmonic-comb + RMS-validated SheetSage Ins).
  - Piano fallback chain: Basic Pitch -> cached ByteDance CRNN
    (`piano_engine.transcribe_a`, velocity >= 50, `source="piano-bytedance"`) ->
    SheetSage `piano_ins`. `engine=piano_bytedance` is unchanged.
  - Bass fallback: `harmonic_comb.transcribe_stem(..., instrument="bass")`.
- **Raw vs UI guitar:** `lanes.guitar_raw` holds recognized notes before
  `clean_guitar_lane()`; `lanes.guitar` is the sparse TAB lane (max 7 notes/bar,
  max 2 notes/onset, repeat/octave tolerances 0.06/0.04, onset gap 0.10).
  `lanes.guitar_raw` is persisted in `studio_tracks.json` and preferred by
  `tools/bench_studio.py guitarset`; `tools/bench_studio.py slakh` scores
  `lanes.guitar_raw` (raw protocol, matching GuitarSet raw). Slakh current
  UI-only guitar lane is reported separately (`guitar_raw` vs UI lane).
- **Drums:** `transcribe_drum_stem()` -> `tools/music/drum_model.py` TCN
  (IDMT one-shot synthetic mixtures), five lanes via high-band decay split,
  postprocess bleed/dedupe/weak-hit + tight 15 ms grid snap, 50 ms event
  duration (`DRUM_EVENT_DURATION=0.05`).
- **MUSDB 4-stem:** `tools/music/separate_fusion.py` (`fusion_4stem` =
  Mel-Band RoFormer vocals + `htdemucs` 4-stem on instrumental; 50/50 tracks).
- **Provenance:** `results/*.json` are the current raw outputs; `results/TEST_DATA_EN.md`
  is the single generated per-item digest (includes CSV column dictionary) and
  `results/tables/*.csv` are the machine-readable exports. `results/` keeps no
  old snapshots; `benchmark/accuracy/studio/baseline_reference.json` (outside
  `results/`) is the frozen gate baseline.

## Current numbers (as of 2026-12-19 fresh runs)

| Dataset | Metric | Current | Reference / gap |
| --- | --- | ---: | --- |
| MUSDB18-HQ (50/50) | mean of 4 stem median SDR | **9.823 dB** | mdx_extra_q 9.91 (−0.087 dB); clean held-out htdemucs_ft 9.01 |
| Slakh2100 (12/151 redux) | macro note F1 / frame F1 / onset+offset F1 | **0.4500 / 0.3907 / 0.2701** | MT3 frame F1 0.79 (original 225-track, supervised all instruments; different protocol) |
| GuitarSet (24/360, zero-shot) | raw F1 (P/R) / UI lane F1 | **0.8215** (0.8626/0.7842) / **0.7552** | supervised SOTA 0.912 (−0.0905, ~9.9% rel); zero-shot ref 0.881 (−0.0595, ~6.8% rel) |
| IDMT-SMT-Drums v2 (94/95) | micro / macro 3-class onset F1 | **96.82% / 96.72%** | N2N 94.90% / ADTOF 94.67% (in-domain training caveat) |

Speed guardrails (all pass): MUSDB 10.61× (>=10×; +6.1% overall / +4.8%
per-track median headroom); Slakh 11.35× (>=5×; max track 34.80 s vs 40 s cap);
GuitarSet 7.54× overall / 7.68× median clip (>=5×); IDMT ~739× (>=200×).
Slakh lane note F1: piano 0.4460, guitar 0.4001, bass 0.3053, drums 0.6485.
GuitarSet raw P/R: 0.8626 / 0.7842; UI lane P/R: 0.9484 / 0.6274.

## What moves the metric (measured levers)

| Lever | Measured effect | Verdict |
| --- | --- | --- |
| Basic Pitch ONNX primary for guitar/bass/piano stems | GuitarSet raw .608 -> .822, UI .509 -> .755; Slakh note .361 -> .450, frame .255 -> .391, onset+offset .067 -> .270 | Primary current recognizer |
| 50 ms release-tail trim on Basic Pitch note ends | Improves Slakh onset+offset on all pitched lanes (offline: guitar .151->.175, bass .123->.211, piano .116->.127; small frame dip) | Keep (default 0.05 s) |
| 50 ms drum event duration (was 0.25 s) | Slakh drum onset+offset .014 -> .550, frame .261 -> .382 | Keep |
| Parallel Basic Pitch + dropping ByteDance from Studio common path | Slakh mean wall 28.53 -> 23.88 s/track, RTF 9.50× -> 11.35×; no accuracy loss (piano note F1 .446 vs ByteDance .431) | Keep |
| Raw guitar lane + unchanged sparse UI thinning | Slakh raw guitar .400 vs UI .270; GuitarSet raw .822 vs UI .755 (loss .066 F1 / .157 recall) | Keep; UI params intentionally unchanged |
| Bass `min_confidence=0.50` | Slakh bass offline note F1: threshold .0/.4/.45/.5/.55/.6 -> .284/.287/.296/.299/.300/.285; production .305 | Keep 0.50; don't go to 0.6 |
| `guitar_raw` cap 4000 (was 1500) | Slakh Track01967 guitar 1500 -> 2444 notes, F1 .328 -> .455; Track01973/01976 also uncapped | Keep 4000 |
| Basic Pitch on guitar stem (production) | GuitarSet offline original mono .8213 vs stem .8179; fresh production stem run .8215 | Keep stem path (consistent for mixes) |
| `htdemucs_6s` 6-stem separation | Slakh remains bottleneck on dense synthetic mixes; MUSDB fusion 4-stem is 9.823 dB | Slakh separation/training is main next lever |
| SheetSage2 Ins as piano recognizer | Slakh pre-improvement SheetSage-only piano F1 ~0.042 (lead-sheet melody, not polyphonic piano) | Keep as upstream/fallback only |
| IDMT TCN | IDMT micro .968 / macro .967, Slakh drums .649 | Keep; improve open-hat/crash next |

## Don't repeat (negative / neutral experiments)

- Naive union of Basic Pitch + ByteDance piano notes: Slakh piano note F1
  .452 -> .436/.438 (duplicate/near-duplicate FPs overwhelm recall gain).
- Naive union of Basic Pitch + harmonic-comb guitar notes: GuitarSet raw F1
  .821 -> .73-.75 (many extra FPs).
- Expanding bass Basic Pitch pitch range 28..60 -> 23..70 / 25..66 / 21..72:
  Slakh bass note F1 .284 -> .265/.272/.260 (precision drops).
- Guitar Basic Pitch confidence threshold 0.4/0.5: Slakh guitar .399 -> .398/.388
  (keep 0.0 for guitar); piano thresholds 0.5+ hurt recall.
- Raising `clean_guitar_lane` max notes/bar 7 -> 10/12/16 improves offline UI F1
  .754 -> .802/.810/.826 but increases TAB density; leave 7 unless UI
  readability is explicitly relaxed and tests/docs updated.
- IDMT eval only matches onsets; changing drum event duration does not change
  IDMT results (do not re-run gate claims from memory; verify results JSON).

## Known gaps / tuning priorities

### P0 — Slakh onset/offset and note timing (0.2701 onset+offset, 0.3907 frame)
- Per-lane onset+offset: drums .5504, bass .2298, guitar .1761, piano .1241;
  per-lane frame: piano .3624, guitar .4568, bass .3611, drums .3825.
- Ideas: energy-decay release tracking on stems for pitched lanes (per-note
  harmonic envelope), offset-aware decoding; separate 5-class drum TCN or
  learned open-hat/crash classifier (current crash/open-hat F1 .033/.227);
  event-duration calibration by lane. Do not overfit the 12-track subset.
- Check worst tracks: Track01880 guitar .048/bass .064, Track02016 bass .000,
  Track01967 piano .023, Track02094 piano .318.

### P1 — Slakh multi-instrument accuracy (macro note .4500, frame .391)
- MT3/0.79 frame F1 is supervised, original 225-track test split, all
  instruments; not directly subtractable. Still the largest quality gap.
- Dominant causes: htdemucs_6s stem bleed/misses on dense synthetic mixes;
  Basic Pitch is zero-shot on Slakh timbres; piano/guitar/bass recall limited
  (guitar R .326, bass R .260, piano R .420).
- Candidate work:
  1. Run Basic Pitch on full mix / instrumental or neighboring stems and add
     notes missing from the own stem only when stem harmonic evidence assigns a
     lane (mix+stem ensemble voting). Measure against cached sessions first.
  2. Supervised fine-tuning on Slakh2100-redux train (1289 tracks) per lane
     (Basic Pitch/GAPS-style CRNN or lightweight 4-lane multi-task model);
     keep weights out of git, provision via `VELOX_MUSIC_MODELS_HF_REPO`;
     check Slakh CC-BY-NC-SA license.
  3. Better separation (diagnose per-stem SDR vs Slakh GT stems) or direct
     mix->lane transcription to avoid separation error cascade.
  4. Expand deterministic dev subset from 12 to ~32-48 tracks for stable
     tuning decisions; full 151 redux test before any SOTA claim.

### P1 — GuitarSet zero-shot and UI lane
- Raw F1 .8215 vs supervised GAPS+GS 0.912 (gap .0905 / ~9.9% rel) and best
  zero-shot ref .881 (gap .0595 / ~6.8% rel); full 360 clips still required
  for official/paper claims (current 24/360 subset, zero-shot).
- UI lane .7552 (P .9484 / R .6274) loses .0663 F1 / .1568 recall vs raw due
  display thinning; audio time `clean_guitar_lane` reduction only if density
  budget is relaxed. Supervised guitar model/fine-tuning on GuitarSet/GAPS
  would be the route to 0.88+ SOTA; Basic Pitch alone has plateaued ~0.82.

### P2 — Speed guardrails
- MUSDB RTF 10.61× vs >=10× is the tightest margin (+6.1% overall, +4.8%
  per-track median; warm process-cached timing; cold start/contention risk).
- Slakh 11.35× (max track 34.80 s vs 40 s cap, 13% headroom); GuitarSet
  7.54× overall / 7.68× median (>=5×); IDMT ~739× (>=200×).
- `tools/bench_studio.py gate` enforces overall RTF only (not Slakh 40 s
  per-track cap); add no heavy sequential model without measuring and updating
  gate/docs.
- Basic Pitch is parallel per active stem on a persistent pool (thread-local
  sessions, `VELOX_BASIC_PITCH_THREADS` default `min(8, cpu_count // 2)`,
  `VELOX_BASIC_PITCH_BATCH` default 16, auto CUDA EP if `onnxruntime-gpu` is
  installed); avoid extra CPU copies. `drum_model` uses inference_mode and a
  whole-track GPU pass for tracks up to `VELOX_DRUM_WHOLE_FRAMES=80000`.
  `classify_melody_notes` passes a precomputed `global_rms` to
  `note_evidence` (avoiding an O(audio_len) scan per SheetSage note).

### P3 — Protocol / reference caveats
- IDMT TCN is trained in-domain on IDMT isolated `*_train.wav` synthetic
  mixtures; N2N trained on E-GMD, ADTOF on ADTOF; one MIX audio file missing
  (94/95). Report as in-domain, not leaderboard rank without split/protocol alignment.
- MUSDB `mdx_extra_q` is HDemucs v3 × 4 (quantized 4-model bag, 334.5M params);
  per Demucs README `mdx_extra` used extra training data including MUSDB test
  set. Clean held-out refs: htdemucs_ft 9.01, htdemucs 8.69; report the caveat.
- GuitarSet SOTA values use onset-only F1 (50 ms/50 cents); some cited works
  report only F1; ours is 24/360 zero-shot subset.
- Slakh comparison uses original MT3 225-track vs our redux 12/151 subset;
  guitar scoring uses raw `guitar_raw` (previous snapshots used UI lane).

## Files / weights / provisioning

- Model: `tools/music/basic_pitch_model.py`; weight
  `data/model/music/basic_pitch/nmp.onnx` (230,444 B, SHA-256
  `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`,
  Apache-2.0 `tools/music/LICENSE-basic-pitch`); env `VELOX_BASIC_PITCH_MODEL`.
- Preflight: `scripts/check_music_models.py` checks/downloads Basic Pitch
  (warning-only fallback) and drum TCN; `requirements/server.txt` has
  `onnxruntime>=1.17`; manifest `data/model/music/README.md`.
- Related code: `veloxvoice/audio/music/studio_engine.py`,
  `tools/music/basic_pitch_model.py`, `veloxvoice/audio/music/harmonic_comb.py`,
  `tools/music/drum_model.py`, `veloxvoice/audio/music/piano_engine.py`,
  `veloxvoice/audio/music/studio_midi.py`.
- Eval/report/gate: `tools/bench_studio.py` CLI dispatching
  `tools/music/studio_bench/` modules (`eval_slakh.py`, `eval_guitarset.py`,
  `eval_musdb.py`, `eval_idmt_drums.py`, `report.py` = chart + test-data
  export, `gate.py`, `prepare_slakh.py`, shared `common.py`).

## Workflow commands

```bash
# Tests (32 targeted tests)
pytest tests/test_studio_engine.py tests/test_harmonic_comb.py \
  tests/test_music_staff_api.py tests/test_frontend.py tests/test_basic_pitch.py -q

# Regression gate (accuracy non-regression + speed guardrails)
python tools/bench_studio.py gate

# Regenerate chart + results/TEST_DATA_EN.md + results/tables/*.csv after JSONs change
python tools/bench_studio.py report

# Fresh timing runs (do not reuse cached sessions)
# start server with a fresh VELOX_MUSIC_OUTPUT_DIR, then:
python tools/bench_studio.py slakh --sessions-dir "$FRESH_DIR"
python tools/bench_studio.py guitarset --sessions-dir "$FRESH_DIR"
python tools/bench_studio.py idmt
```

- Do not mix cached-reuse timing into results; restart the server and use
  `tools/bench_studio.py guitarset --resume` if SheetSage2 hits its known CUDA
  assert.
- Update `accuracy.md` (human report), `reference.md` (if refs change),
  `README.md` (protocols), `results/*.json` + generated tables/chart, and this
  skill reference when an accuracy change lands. Keep `accuracy.md` concise;
  put tuning details and experiments here.
