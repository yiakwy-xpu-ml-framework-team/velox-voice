# VeloxVoice — VeloxStudio Benchmark Report (English) — Phase 0/1 Update

**Date:** 2026-12-19
**Repository:** VeloxVoice
**Algorithm:** VeloxStudio Transcription algorithm (`engine=studio`)
**Scope:** VeloxStudio Transcription algorithm / source separation benchmark
**Hardware:** NVIDIA GB10 (CUDA), 20 CPU cores, 121 GiB RAM (shared host; timings are wall-clock, not isolated-machine numbers)
**Software:** Python virtualenv built from `requirements/requirements-cuda.txt` (PyTorch 2.14.1+cu130, CUDA 13.0; see `requirements/`), production VeloxVoice music server on `127.0.0.1:8000`

Companion files in this directory:

| File | Contents |
| --- | --- |
| `README.md` | benchmark methodology + current results + reproduction commands |
| `BENCHMARK_REPORT_EN.md` | this report: test data, advantages, modifications, caveats |
| `results/TEST_DATA_EN.md` | complete English Markdown tables for every track/clip/file |
| `results/tables/*.csv` | machine-readable per-track/clip/file test data |
| `results/tables/README.md` | data dictionary for every CSV column |
| `SOTA_REFERENCES.md` | frozen external SOTA values, protocols, sources (2026-12-18) |
| `baseline_reference.json` / `regression_gate.py` | pre-improvement baseline + automated gate |
| `export_test_data.py` | regenerates the CSV/Markdown test-data exports |
| `results/*.json` | raw benchmark outputs (musdb18hq, slakh2100, guitarset, idmt_drums) |
| `results/*.pre_*.json` | pre-improvement snapshots for before/after comparison |

---

## 1. Executive summary

| Benchmark | Metric | Pre-improvement | Current | Change | Speed guardrail | External reference |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| MUSDB18-HQ (50 official test tracks) | BSSEval v4 SDR mean of 4 stem medians | 8.238 dB | **9.823 dB** | **+1.585 dB** | 10.61× overall / 10.48× per-track median (≥10×) | mdx_extra_q 9.91; htdemucs_ft 9.01; htdemucs 8.69; htdemucs_6s 8.26 |
| Slakh2100 (12-track test subset) | Macro note F1 (Piano/Guitar/Bass/Drums) | 0.17499 | **0.36101** | **+0.18602** (×2.06) | 9.50× overall / ≤38.9 s per track (≥5×, ≤40 s) | MT3 frame F1 ≈0.79 (supervised, all instruments; not directly comparable) |
| Slakh2100 (12-track test subset) | 10 ms frame macro F1 / onset+offset macro F1 | not measured | **0.25495 / 0.06714** | new metrics | — | protocol-dependent |
| GuitarSet (24-clip subset) | Raw guitar note F1 | 0.45891 | **0.60258** | **+0.14367** | 7.63× overall / 7.99× median clip (≥5×) | supervised SOTA ≈0.86–0.91 |
| GuitarSet (24-clip subset) | Final UI guitar lane F1 (recall) | 0.27309 (0.19021) | **0.50464 (0.42306)** | **+0.23155 (+0.23285)** | — | Phase 1 target ≥0.40 F1 / ≥0.40 recall |
| IDMT-SMT-Drums v2 (94 annotated MIX tracks) | Micro onset F1 [macro] | 0.70592 [0.66667] | **0.96817 [0.96723]** | **+0.26225 [+0.30056]** | ~739× (≥200×) | N2N 94.9%; ADTOF 94.67%; hFT-Transformer 70.61% |

All benchmark runs completed with **zero errors** (50/50 MUSDB tracks, 12/12 Slakh tracks, 24/24 GuitarSet clips, 94/94 IDMT files). The automated regression gate (`regression_gate.py`) passes **10/10 checks** (accuracy non-regression + speed guardrails). Targeted test suite: **23 passed**.

Headline positioning:
- **MUSDB18-HQ:** new `fusion_4stem` backend is **0.087 dB behind the top published `mdx_extra_q` entry (9.91 dB)** on the StemSplit 2026 reference table and **#1 among configurations measured at ≥10× realtime**. Our own timed `mdx_extra_q` run was ~3.8× realtime (53 s for a 200 s track), versus 10.61× for `fusion_4stem`.
- **Slakh2100:** largest absolute and relative progress, especially piano (×10.2) and drums (×1.31), but still the biggest remaining gap to supervised multi-instrument SOTA.
- **GuitarSet:** zero-shot raw F1 crosses the Phase 1 0.60 target and the sparse UI lane recovers recall from 0.190 to 0.423 while staying readable (max 7 notes/bar, ≤2 notes/onset).
- **IDMT-SMT-Drums:** lightweight 1.1 MB TCN reaches 0.968 micro F1, above the quoted supervised references, while running at ~739× realtime. This is in-domain supervised training on IDMT isolated `*_train.wav` one-shots; comparability caveats are documented below.

---

## 2. Test data and evaluation protocol (English)

### 2.1 Inventory

| Dataset | Source / license | Split / subset | Items & duration | Ground truth | Metrics | Timing method |
| --- | --- | --- | --- | --- | --- | --- |
| **MUSDB18-HQ** | MUSDB18-HQ official test split (research-only corpus; HF mirror `danjacobellis/musdb18HQ`) | All 50 official test tracks | 50 tracks / 12,470.98 s | Official 4 stems: drums, bass, other, vocals (44.1 kHz stereo WAV) | BSSEval v4 median SDR/ISR/SIR/SAR (1 s window/hop, no permutation, `framewise_filters=False`, 22.05 kHz stereo resample, pilot delta <0.02 dB); SI-SDR at native 44.1 kHz | Phase 1 GPU separation only (no BSSEval contention); phase 2 BSSEval 6 CPU workers; per-track + stage timing |
| **Slakh2100** | Slakh2100 official test split subset (CC-BY-NC-SA 4.0; FLAC-redux-reduced mirror) | Deterministic 12-track test subset (`subsets/slakh2100_test_subset.json`, seed 20261218) | 12 tracks / 3,250.28 s | Per-source MIDI mapped via `metadata.yaml`: Piano/Guitar/Bass/Drums; generated accompaniment/unsupported classes/unmapped percussion excluded | mir_eval note onset+pitch F1 (50 ms, 50 cents); onset+pitch+offset F1 (offset ratio 0.2); 10 ms frame multi-pitch F1; drums as 5-class lane + per-lane | Production HTTP API: upload → SheetSage2 → htdemucs_6s → ByteDance piano → harmonic-comb guitar/bass → TCN drums → response; server stage breakdown in `studio_tracks.json` |
| **GuitarSet v1.1.0** | GuitarSet v1.1.0 (CC-BY 4.0; `audio_mono-mic` + JAMS `note_midi`) | Deterministic 24-clip subset (`subsets/guitarset_subset.json`: 4 clips/player = 2 comp + 2 solo) | 24 clips / 514.27 s | All six strings' `note_midi` annotations merged; MIDI rounded to integer | mir_eval note onset+pitch F1 (50 ms, 50 cents, offsets ignored); raw and final UI lane scored separately | Production Studio HTTP API; per-clip upload, transcribe wall, studio elapsed, separation, RTF |
| **IDMT-SMT-Drums v2** | IDMT-SMT-Drums v2 (CC-BY-NC-ND 4.0; Kaggle mirror of Zenodo 7544164) | All 94 annotated MIX tracks with available audio (WaveDrum 70, RealDrum 13, TechnoDrum 11) | 94 files / 1,431.05 s | XML events: KD→kick, SD→snare, HH→hi-hat; Studio closed/open/crash merged to HH | Greedy one-to-one onset matching, 50 ms tolerance; per-class / micro / macro F1; per-family; bootstrap 95% CI over files (1000 resamples, seed 20261218) | Direct call `studio_engine.transcribe_drum_stem(audio, bpm=None, duration=dur)`; per-file processing wall time, total wall, RTF |

### 2.2 Test-set details

- **MUSDB18-HQ:** all 50 official test tracks used; `fusion_4stem` outputs `vocals` from Mel-Band RoFormer and `drums`/`bass`/`other` from htdemucs applied to the RoFormer instrumental. No MUSDB test data was used for training or tuning.
- **Slakh2100 subset IDs:** Track01876, Track01880, Track01886, Track01929, Track01967, Track01973, Track01976, Track01978, Track02016, Track02040, Track02047, Track02094. All 12 tracks were fresh sessions in the final run (no cached separation). Full per-track rows are in `results/TEST_DATA_EN.md` §3.3 and `results/tables/slakh2100_per_track.csv`.
- **GuitarSet subset:** 24 clips from players `00`–`05`, two `comp` and two `solo` clips each. All 24 were fresh sessions in the final run, executed in two fresh batches because SheetSage2 on this GB10 host hit its known `CUDA error: device-side assert triggered` after 18 sequential fresh requests; the server was restarted and `--resume` completed the remaining 6 clips. No cached separation sessions were reused. Per-clip rows are in `results/TEST_DATA_EN.md` §4.2 and `results/tables/guitarset_per_clip.csv`.
- **IDMT files:** 95 XML files exist; one (`RealDrum01_13_MIX.xml`) is skipped because its audio is absent from the archive. The 94 evaluated MIX files cover all three families. Per-file rows are in `results/TEST_DATA_EN.md` §5.2 and `results/tables/idmt_drums_per_file.csv`.

### 2.3 Timing methodology

- **MUSDB:** separation wall includes the first-track model load (Mel-Band RoFormer + htdemucs loaded once per process and cached; production API server reuses the same process cache). Stage sums: vocal 779.514 s + instrument 394.614 s. Mean 23.504 s/track, median 23.899 s/track, overall RTF 10.612×, per-track RTF median 10.482×. BSSEval CPU wall 242.436 s (1 s windows at 22.05 kHz, 6 single-thread BLAS workers).
- **Slakh:** `transcribe_wall_seconds` covers upload → SheetSage2/API processing → studio bundle → response. Total benchmark wall 345.628 s, sum of transcribe walls 342.32 s, mean 28.53 s/track (min 24.49 s, max 38.89 s), studio elapsed sum 271.40 s (mean 22.62 s), separation sum 131.29 s (mean 10.94 s), overall RTF 9.50×. The new ByteDance piano inference (~5.6 s for a 4-minute stem) is included in studio elapsed; model loading is cached across tracks.
- **GuitarSet:** per-clip transcribe wall covers upload → SheetSage2 → htdemucs_6s → lanes → response; sum 67.36 s over 24 clips (mean 2.807 s, median 2.736 s, max 3.923 s); overall RTF 7.63×, median clip RTF 7.994× (min 5.388×, max 9.576×); separation sum 39.05 s (mean 1.627 s); studio elapsed sum 42.34 s.
- **IDMT:** per-file processing time around `transcribe_drum_stem`; sum 1.937 s for 1,431.05 s audio (mean 0.0206 s/file, median 0.0127 s/file, RTF 0.00135 ≈ 739×); total wall including I/O/eval print 2.079 s (≈688×).

---

## 3. Detailed results

Full per-item tables are exported to `results/TEST_DATA_EN.md`; the sections below summarize the comparable aggregates.

### 3.1 MUSDB18-HQ — 50-track official test split

| Stem | Pre-improvement BSSEval SDR median (dB) | Current SDR median (dB) | Δ (dB) | Reference: htdemucs_ft | Reference: mdx_extra_q |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drums | 9.4101 | **10.3474** | +0.9373 | 10.38 | 11.42 |
| Bass | 9.1161 | **10.0001** | +0.8840 | 10.11 | 11.49 |
| Other | 5.7171 | **7.4739** | +1.7568 | 6.34 | 7.67 |
| Vocals | 8.7088 | **11.4718** | +2.7630 | 9.19 | 9.04 |
| **Mean of stem medians** | **8.238** | **9.8233** | **+1.5853** | 9.01 | 9.91 |

Additional metrics (current run): track-macro SDR mean 9.5571 dB (median 9.5627 dB); overall median across track×stem values 9.40 dB; SI-SDR overall mean 8.7844 dB (median 8.8208 dB): drums 9.8013, bass 7.7747, other 5.9554, vocals 11.6062. SIR median: drums 16.44, bass 16.35, other 9.67, vocals 18.25. SAR median: drums 9.02, bass 6.07, other 6.26, vocals 9.55. ISR median: drums 17.01, bass 8.25, other 14.91, vocals 20.40.

Observations:
- The fusion's biggest win is **vocals**: 11.47 dB beats both `htdemucs_ft` (9.19) and `mdx_extra_q` (9.04) by **+2.28 / +2.43 dB**, because Mel-Band RoFormer is a dedicated vocal separator.
- Removing vocals before htdemucs also lifts `other` by **+1.76 dB** over the old 6-stem baseline (7.47 vs 5.72) and nearly matches `mdx_extra_q` (7.67, −0.20 dB).
- Relative to `mdx_extra_q`, remaining gaps are drums (−1.07 dB) and bass (−1.49 dB), where the MDX 4-model ensemble is stronger; overall the fusion is only **−0.087 dB** behind the top published entry while running ~2.8× faster than our measured `mdx_extra_q` realtime.

### 3.2 Slakh2100 — 12-track test subset (full Studio pipeline)

| Lane | Pre P/R/F1 | Current P/R/F1 | Δ F1 | Current frame F1 (mean) | Current onset+offset F1 |
| --- | --- | --- | ---: | ---: | ---: |
| Piano | 0.1151 / 0.0259 / 0.0422 | 0.4024 / 0.4637 / **0.4309** | +0.3887 (×10.2) | 0.2765 | 0.1338 |
| Guitar (final UI lane) | 0.1686 / 0.0195 / 0.0349 | 0.3375 / 0.0766 / **0.1248** | +0.0899 (×3.6) | 0.1801 | 0.0412 |
| Bass | 0.1453 / 0.1122 / 0.1266 | 0.2686 / 0.2155 / **0.2391** | +0.1125 (×1.9) | 0.3026 | 0.0800 |
| Drums (5-lane joint) | 0.3856 / 0.6960 / 0.4963 | 0.6769 / 0.6237 / **0.6492** | +0.1529 (×1.3) | 0.2606 | 0.0136 |
| **Macro / micro** | macro 0.17499 / micro 0.25998 | **macro 0.36101 / micro 0.38844** | **+0.18602** | **macro 0.25495** | **macro 0.06714** |

Drum 5-lane pooled results (current): kick P 0.6612 / R 0.9918 / F1 **0.7934** (3278/1680/27); snare 0.5736 / 0.8716 / **0.6919** (1703/1266/251); closed_hat 0.7761 / 0.4675 / **0.5835** (4306/1242/4905); open_hat 0.2599 / 0.1810 / **0.2134** (59/168/267); crash 0.0360 / 0.0204 / **0.0261** (4/107/192).

Observations:
- **Piano** improved by an order of magnitude through ByteDance CRNN on the separated piano stem with velocity ≥50 filtering (P 0.402, R 0.464). Track-level F1 ranges from 0.000 (Track01967, 138 GT notes, no recognized piano notes above threshold) to 0.693 (Track01973).
- **Drums** precision rose from 0.386 to 0.677 while recall moved 0.696→0.624; the TCN removed most over-triggering and also generalized from IDMT-synthesized training mixtures to Slakh's separated drum stems. Kick recall is 0.992; remaining weak spots are open_hat/crash classification (tiny share of notes, but open/crash F1 are 0.213/0.026).
- **Bass** improved from 0.127 to 0.239 via monophonic top-1 + onset-flux floor and raised note limits; slow/quiet tracks remain the main failure mode (e.g., Track01886/−, Track02016 0 note match).
- **Guitar** improved from 0.035 to 0.125; harmonic-comb top-k with octave-ghost suppression and display thinning are effective for GuitarSet but Slakh guitar recall remains low (0.077), reflecting harmonic-comb limits on dense synthetic guitar mixes.
- Updating the drum model also improved the 5-lane joint metric: kick/snare/closed-hat are strong; crash and open-hat remain low-recall because the TCN was trained with a single merged hi-hat class and high-band decay splitting cannot recover missed crashes.

### 3.3 GuitarSet v1.1.0 — 24-clip subset

| Output | Pre P/R/F1 | Current P/R/F1 | Δ P / R / F1 | TP / FP / FN |
| --- | --- | --- | --- | --- |
| Raw recognized guitar notes | 0.3510 / 0.6626 / 0.4589 | 0.5986 / 0.6066 / **0.6026** | +0.2476 / −0.0560 / **+0.1437** | 1636 / 1097 / 1061 |
| Final UI guitar lane | 0.4840 / 0.1902 / 0.2731 | 0.6252 / 0.4231 / **0.5046** | +0.1413 / +0.2329 / **+0.2316** | 1141 / 684 / 1556 |

Style and per-clip breakdown:
- `comp` (12 clips): raw P/R/F1 0.5945/0.5096/0.5488 (mean clip F1 0.5564); final 0.6124/0.3401/0.4373 (mean clip F1 0.4424).
- `solo` (12 clips): raw P/R/F1 0.6045/0.8307/0.6997 (mean clip F1 0.7059); final 0.6423/0.6147/0.6282 (mean clip F1 0.6284).
- Per-clip F1 ranges: raw 0.421–0.809; final 0.295–0.840. This is zero-shot recognition (no GuitarSet training/tuning of weights); raw precision gains came from harmonic-comb octave-ghost suppression and RMS-evidence validation of SheetSage Ins notes, while the final lane preserves more real notes after decoupling recognition from display thinning.

### 3.4 IDMT-SMT-Drums v2 — 94 MIX tracks

| Class | Pre F1 | Current P / R / F1 | Δ F1 | TP / FP / FN |
| --- | ---: | --- | ---: | --- |
| Kick | 0.5963 | 0.9769 / 0.9922 / **0.9845** | +0.3882 | 2154 / 51 / 17 |
| Snare | 0.4888 | 0.9167 / 0.9886 / **0.9513** | +0.4625 | 1475 / 134 / 17 |
| Hi-hat (closed+open+crash) | 0.9149 | 0.9671 / 0.9648 / **0.9659** | +0.0510 | 4081 / 139 / 149 |
| **Micro / macro** | 0.7059 / 0.6667 | **0.9682 / 0.9672** | **+0.2623 / +0.3006** | — |

Bootstrap 95% CI over files: micro **[0.9587, 0.9767]**, macro **[0.9560, 0.9765]**.

By family:

| Family | Files | Kick F1 | Snare F1 | HH F1 | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WaveDrum | 70 | 0.9894 | 0.9491 | 0.9709 | 0.9720 | 0.9698 |
| RealDrum | 13 | 0.9734 | 0.9772 | 0.9696 | 0.9721 | 0.9734 |
| TechnoDrum | 11 | 0.9681 | 0.9309 | 0.9345 | 0.9428 | 0.9445 |

The previous band-flux detector emitted nearly the same onset set in all three lanes (offsetting recall with very low precision: kick 0.431, snare 0.344). The TCN replaces independent band heuristics with a single learned multi-class onset map and a frame-accurate tempo-independent timestamp.

---

## 4. Advantages

### 4.1 Accuracy advantages (quantified)

1. **MUSDB18-HQ near-SOTA at realtime speed:** +1.585 dB over the previous production baseline; vocals +2.763 dB, other +1.757 dB, drums +0.937 dB, bass +0.884 dB. 9.823 dB is only **0.087 dB** below the top StemSplit 2026 reference (`mdx_extra_q` 9.91) and **+0.81 dB above `htdemucs_ft`**, while retaining ≥10× realtime (10.61× overall). The two-stage vocal-first design specifically fixes the dominant weakness of single-pass 4-stem models: vocal bleed into `other` and under-separated vocals.
2. **IDMT drums SOTA-level micro/macro F1:** +26.2 points micro and +30.1 points macro over baseline (0.706→0.968), with 0.977 kick / 0.917 snare precision and 0.965 hi-hat. Consistent across all three drum families (micro 0.943–0.972) with bootstrap CIs and zero failures on 94/94 files.
3. **Slakh end-to-end double-digit relative gains on all four lanes:** macro F1 0.175→0.361 (×2.06). Piano ×10.2, guitar ×3.6, bass ×1.9, drums ×1.3. The same drum TCN that reaches 0.968 on IDMT also raises Slakh drums F1 from 0.496 to 0.649, demonstrating useful cross-domain generalization without Slakh training.
4. **GuitarSet zero-shot precision + display recovery:** raw precision jumps from 0.351 to 0.599 and F1 from 0.459 to 0.603 without GuitarSet training; the final sparse UI lane F1 rises from 0.273 to 0.505 and recall from 0.190 to 0.423, meeting every Phase 1 GuitarSet target while remaining sparse (max 7 notes/bar, ≤2 notes/onset).
5. **New evaluation dimensions now quantified:** Slakh frame macro F1 0.255 and onset+offset macro F1 0.067; IDMT bootstrap 95% CIs; per-family breakdowns; per-stage timing breakdown. These expose where future gains are needed instead of optimizing a single invisible score.

### 4.2 Speed and deployment advantages

- **All four speed guardrails pass simultaneously:** MUSDB 10.61× (≥10×), Slakh 9.50× (≥5×, max track 38.9 s ≤40 s), GuitarSet 7.63× overall / 7.99× median clip (≥5×), IDMT ~739× (≥200×).
- **Model caching in process:** Mel-Band RoFormer separator, Demucs htdemucs, ByteDance piano CRNN, and drum TCN are all lazily loaded once and reused. ByteDance piano time dropped from ~20 s (reloading + batch=1) to ~5.6 s per 4-minute stem via cached model + batch=16.
- **Native fp16 for Mel-Band RoFormer:** verified output correlation 0.99999985 and peak difference 4.4e-4 vs autocast; saves ~15–20% vocal-stage time. htdemucs overlap tuned to 0.15 (pilot SDR cost only −0.034 dB) to keep the fusion above 10× realtime.
- **Graceful fallbacks and routing:** `studio_engine` keeps band-flux drum fallback and SheetSage piano fallback; `separate_vocals` retains `htdemucs_6s`/`htdemucs_ft`/`mel_band_roformer` and adds `fusion_4stem`, so fast and legacy paths remain available.
- **Stage-level timing:** Studio bundle records classification, piano, guitar, bass, electronic, drums, lanes, staff, total; MUSDB records vocal/instrument stage sums. Bottlenecks are now observable per request.

### 4.3 Engineering and reproducibility advantages

- **Regression gate:** `regression_gate.py` checks 10 invariants (accuracy non-regression vs frozen baseline + speed guardrails); current run = 10/10 PASS, exit code 0 usable in CI.
- **Frozen SOTA references and baseline snapshots:** `SOTA_REFERENCES.md` records external values/protocols/sources with fetch date 2026-12-18; pre-improvement results are preserved in `results/*.pre_*.json`; baseline metrics are in `baseline_reference.json`.
- **Reproducible artifacts:** deterministic Slakh 12-track / GuitarSet 24-clip subsets (seeded), training script for the drum TCN (`tools/music/train_drum_tcn.py`), model weights (`data/model/music/drum_onset_tcn.pt`), and a one-command exporter (`export_test_data.py`) for all English test-data tables.
- **Fresh-timing discipline:** final Slakh/GuitarSet runs used a fresh session directory; final MUSDB run forced fresh separation; cached-reuse timings are explicitly identified and not mixed into final numbers. SheetSage2’s known CUDA assert failure after many sequential requests is documented with restart + `--resume` procedure and was handled in the final GuitarSet run.
- **No errors:** 50 + 12 + 24 + 94 = 180 evaluation items, all completed successfully.

### 4.4 Product/UX advantages preserved

- Existing Studio UI features remain intact: progress overlay, stacked fixed-label lanes, guitar 6-line TAB, drum 5-line notation, chord symbols/next-harmony preview, sustain lines/long-sustain audio, constant-speed playback cursor, Piano/Guitar/Bass/Drum mute controls.
- Guitar display thinning and recognition are now decoupled: recognition retains full notes for metrics/future views while display uses a readable dynamic cap. The new `max_notes_per_onset=2` allows chord dyads in TAB, improving musical usefulness over strict monophonic thinning.

---

## 5. Modifications and changes (detailed)

### 5.1 Change summary by component

| Component | Files | Before | After (current) | Measured effect |
| --- | --- | --- | --- | --- |
| Drum transcription | `tools/music/drum_model.py` (new), `tools/music/train_drum_tcn.py` (new), `data/model/music/drum_onset_tcn.pt` (new), `veloxvoice/audio/music/studio_engine.py` | Band-flux peaks per lane; K/S/HH nearly duplicate same onsets; wide 16th-grid snap | Cached 6-layer dilated TCN (128 ch, 64 mels, 10 ms hop, ~1.1 MB), peak-normalized input, thresholds (0.92, 0.95, 0.85), 60 ms min distance; HF-decay 5-lane split; tight 15 ms snap; band-flux fallback | IDMT micro 0.706→0.968, macro 0.667→0.967; ~739× realtime; Slakh drums F1 0.496→0.649 |
| Shared harmonic comb | `veloxvoice/audio/music/harmonic_comb.py` | Hardcoded `extra_conf=0.42`, no onset flux floor, no octave-ghost skip, top_k=2; guitar/bass defaults identical | Added `min_onset_flux`, `extra_candidate_conf`, `skip_octave_candidates`, `max_notes_per_onset`; guitar: top_k=4, extra_conf=0.80, flux≥0.20, skip octave, ≤2 notes/onset; bass: top_k=1, flux≥0.15 | GuitarSet raw F1 0.459→0.603 (with Ins filtering); Slakh bass F1 0.127→0.239; Slakh guitar F1 0.035→0.125 |
| Guitar raw assembly | `veloxvoice/audio/music/studio_engine.py` (`assemble_guitar_raw_notes`), `benchmark/studio/eval_guitarset.py` | Stem notes + all SheetSage Ins deduped only by onset/pitch | Stem notes first; SheetSage Ins kept only if local RMS in guitar stem ≥1.0× stem RMS; dedupe same pitch within 40 ms; shared production helper used by API and benchmark | GuitarSet raw precision 0.351→0.599; evaluation matches production exactly |
| Guitar display thinning | `veloxvoice/audio/music/studio_engine.py` (`clean_guitar_lane`) | Merge repeats within 0.33 s; octave tol 0.22; collapse same-onset cluster to 1 note; cap 4/bar; min gap 0.24 s | Optional polyphony (`max_notes_per_onset`, default 1 for legacy tests; production 2); cluster-aware per-bar thinning; production params repeat 0.06, octave 0.04, cluster_tol 0, cap 7/bar, gap 0.10 s | GuitarSet UI F1 0.273→0.505, recall 0.190→0.423 (meets ≥0.40/≥0.40) |
| Note limits | `studio_engine.py`, `harmonic_comb.py`, `eval_guitarset.py` | Guitar max_onsets 700/max_notes 450, raw cap 700; bass 700/400 | Guitar max_onsets 1200/max_notes 1200, raw cap 1500; bass max_onsets 900/max_notes 1500 | Restores recall on long/large tracks (e.g., Slakh Track01876 raw F1 0.334→0.381) |
| Studio piano | `veloxvoice/audio/music/piano_engine.py` (`transcribe_a` cached/batched), `studio_engine.py` | SheetSage Ins melody only for piano unless `engine=piano_bytedance`; ByteDance script loaded model each call, batch=1 | When piano stem active, ByteDance note+pedal CRNN runs with cached model + lock + batched 16 10-s segments + identical postprocessor; raw velocity ≥50 filter; source `piano-bytedance`; SheetSage fallback | Slakh piano F1 0.042→0.431 (P/R 0.402/0.464); ~5.6 s per 4-minute stem; no error |
| MUSDB 4-stem backend | `tools/music/separate_fusion.py` (new), `tools/music/separate_vocals.py`, `veloxvoice/server/api_server.py`, `benchmark/studio/eval_musdb.py` | Single htdemucs_6s 6-stem path folded to 4 stems; model reload per track via CLI | `fusion_4stem`: cached Mel-Band RoFormer vocal/instrumental split (native fp16) → cached htdemucs (4-stem, overlap 0.15) on instrumental; vocals from RoFormer; stage timing; API model `fusion_4stem`; eval `--separator` option; other read directly | MUSDB 8.238→9.823 dB (+1.585), speed 22.07×→10.61×; still ≥10× guardrail |
| Evaluation metrics | `benchmark/studio/common.py` (`frame_f1`, `bootstrap_micro_f1`), `eval_slakh.py`, `eval_idmt_drums.py`, `eval_guitarset.py`, `eval_musdb.py` | Slakh note F1 only; IDMT point estimates; GuitarSet raw logic duplicated; MUSDB hardcoded 6-stem layout | Slakh adds frame F1 and onset+offset F1; IDMT adds bootstrap CI and family CI; GuitarSet uses production raw helper and reports display params; MUSDB supports separator arg, 4-stem other layout, stage sums, per-track stage timings | New metrics: Slakh frame macro 0.255, onset+offset macro 0.067; IDMT micro 95% CI [0.9587,0.9767] |
| Timing instrumentation | `veloxvoice/audio/music/studio_engine.py`, `eval_musdb.py`, `summarize.py` | Only total studio elapsed and separation seconds | Stage timings (classification, piano, guitar, bass, electronic, drums, lanes, staff), fusion vocal/instrument stages, MUSDB stage sums; summary renders all | Full timing breakdown per pipeline stage; gate checks ratios |
| Evaluation governance/docs | `regression_gate.py`, `baseline_reference.json`, `SOTA_REFERENCES.md`, `export_test_data.py`, `README.md`, `results/TEST_DATA_EN.md`, `results/tables/*` | Narrative README only; no frozen baseline/gate; pre-update results overwritten | Frozen baseline + 10-check gate; frozen external SOTA refs with URLs/date; English test-data digest and CSV exports; pre-improvement JSON snapshots; updated README/results | Gate 10/10 pass; full test-data exports reproducible |
| Bug fixes / robustness | `studio_engine.py`, `eval_slakh.py`, `eval_guitarset.py`, `eval_musdb.py`, `piano_engine.py` | Negative grid candidate could clamp to 0 breaking residual; `other` handling assumed 6-stem; stale sessions/timing pitfalls; ByteDance model reload each call | Grid snap only when candidate ≥0; TCN uses tight 15 ms snap; `eval_musdb` handles 4-stem dirs; `eval_slakh` robust frame-macro averaging; fresh-session timing documented; cached models thread-locked | Prevents silent timing/protocol skew; tests 23 passed; 0 benchmark errors |

### 5.2 Drums — TCN design and integration details

- **Training data generation** (`tools/music/train_drum_tcn.py`): extracts isolated kick/snare/hi-hat one-shots from all 285 IDMT `*_train.wav` files using internal peak detection (not the MIX-timeline SVL frames; skips rapid rolls <0.14 s; applies gain/velocity variation), then renders 1500 synthetic 4–12 s mixtures with family-specific Poisson hit rates (WaveDrum/TechnoDrum/RealDrum), random gains (0.45–1.15 with 12% half-gain hits), and optional 25–40 dB SNR noise. Mixtures are peak-normalized to 0.92.
- **Model:** `STFTMel` (22,050 Hz, n_fft=1024, hop=220 → 100.23 fps, 64 mel bands, `log1p(mel*1000)`) followed by a fully convolutional dilated TCN (channels 128, dilations 1/2/4/8/16/1, kernel 3, BatchNorm, ReLU, dropout 0.1, 1×1 3-class head). Trained 80 epochs AdamW lr 2e-3 cosine, BCE with class pos-weights [10, 15, 8], one-hot Gaussian targets σ=1 frame, clip grad norm 2.0. Checkpoint ~1.1 MB.
- **Inference** (`tools/music/drum_model.py`): lazy cached eager-PyTorch reference backend + mel frontend, device auto (`cuda` -> `mps` -> `cpu`, env `VELOX_DRUM_DEVICE` override), input peak normalized to 0.92 for gain invariance, chunked TCN inference (4000 frames = ~40 s chunks with 64-frame overlap) for arbitrarily long audio, `find_peaks` per class with distance 60 ms. Returns kick/snare/hh `(time, prob)`.
- **Studio integration** (`studio_engine.transcribe_drum_stem`): adds `method="auto"` (`tcn` default with band-flux fallback if no events in auto mode; explicit `method="tcn"` allowed). TCN hits become five lanes: kick/snare direct; hi-hat events split by high-band (5.5–11 kHz) energy decay: crash if decay ≥0.30 s, open_hat if ≥0.11 s, else closed_hat. Postprocess still does bleed suppression, weak-hit filtering, same-lane dedupe; TCN uses `snap_tolerance_s=0.015` (not the wide tempo-grid snap) because external BPM grids move accurate onsets away from truth; legacy flux path keeps its original behavior.
- **Evaluation:** IDMT protocol passes `bpm=None`, so TCN timestamps are unmodified; closed/open/crash merged to hi-hat for IDMT scoring. Slakh uses BPM/duration from Studio context for metadata but tight snap preserves TCN timing.

### 5.3 Pitch lanes — harmonic-comb and guitar/bass changes

- `harmonic_comb.transcribe_notes` gained explicit parameters:
  - `min_onset_flux`: drops onset peaks whose normalized broadband flux is below threshold before pitch scoring.
  - `extra_candidate_conf`: minimum relative comb confidence for non-top candidate acceptance (was hardcoded 0.42).
  - `skip_octave_candidates`: when accepting an additional pitch at the same onset, reject candidates whose pitch class matches an already accepted pitch (octave ghost suppression).
  - `max_notes_per_onset`: cap accepted pitches per onset (default 2; prevents chord explosion).
- `transcribe_stem` now sets instrument-specific calibrated defaults:
  - Guitar: `fmin=40, fmax=88`, top_k=4, extra_conf=0.80, min_flux=0.20, skip_octave=True, max 2 notes/onset. This retains distinct chord tones with high confidence while rejecting octave harmonics.
  - Bass: `fmin=28, fmax=60`, top_k=1, min_flux=0.15 (monophonic bass line).
  - Piano/electronic: legacy top_k=2, extra_conf=0.42, flux=0.
- `assemble_guitar_raw_notes` in `studio_engine.py` is the single production raw-guitar assembly:
  1. keeps harmonic-comb guitar-stem notes first;
  2. validates each SheetSage Ins note by `hc.note_evidence(guitar_stem, sr, start, pitch)` local RMS ratio ≥1.0 (and catches invalid evidence);
  3. drops SheetSage notes duplicating a stem note within 40 ms at same pitch;
  4. dedupes/sorts and caps raw notes (cap raised 700→1500).
- `eval_guitarset.compute_raw_guitar` now calls this production helper, eliminating drift between benchmark raw scores and production lanes. Guitar max limits raised to 1200 onsets/1200 notes; bass to 900/1500.
- `clean_guitar_lane` display algorithm:
  - Step 1 same-pitch repeat merge within `repeat_tol` (production 0.06 s vs legacy 0.33 s).
  - Step 2 octave/harmonic duplicate suppression within `octave_tol` (production 0.04 s vs legacy 0.22 s), preferring SheetSage-ins / velocity / lower pitch.
  - Step 3 same-onset clustering now supports up to `max_notes_per_onset` principal notes (legacy default 1; production 2) ranked by `_guitar_note_score`; groups tracked by first onset within `cluster_tol` (0 in production).
  - Step 4 per-bar thinning: when `max_notes_per_onset>1`, groups chord attacks within 40 ms, ranks groups by best note score, enforces `min_onset_gap` between group starts, then ranks individual notes and keeps up to `max_notes_per_bar` (production 7) per bar. Legacy single-note-per-onset path is preserved for existing tests/params.
- UI display remains sparse: GuitarSet production density ~212 notes/min (7 notes/bar cap, ≤2/onset) versus raw ~320 notes/min, keeping the 6-line TAB playable while recovering recall.

### 5.4 Studio piano — ByteDance CRNN integration

- `piano_engine.transcribe_a` now:
  - caches a single `PianoTranscription` model per process under a threading lock (`_BYTEDANCE_MODEL`, `_BYTEDANCE_LOCK`);
  - runs 10 s segments in batches (`VELOX_PIANO_BATCH` env, default 16; capped at 4 on CPU) through `pytorch_utils.forward` instead of package default batch=1;
  - suppresses verbose segment prints via `redirect_stdout`;
  - performs the exact same deframing and `RegressionPostProcessor` thresholds (`onset 0.3`, `offset 0.3`, `frame 0.1`, `pedal_offset 0.2`) as the reference package;
  - keeps the original note dict schema (`pitch`, `start`, `end`, `velocity`) so existing `finish_piano_bytedance` / API comparisons still work.
- `build_studio_bundle`:
  - if stems are present and `_stem_active(piano_stem)` is true, calls cached ByteDance CRNN, filters out notes with raw velocity <50 (≈ normalized <0.394), marks `source="piano-bytedance"`, and uses these as recognized `piano_r` notes (generated RH accompaniment remains `source="generated-chords"`, UI-only and excluded from Slakh accuracy);
  - falls back to SheetSage `piano_ins` if ByteDance fails/returns empty;
  - records `stage_seconds["piano"]` in `studio_tracks.json`.
- Speed impact: first call loads model (~8.5 s including load for a 4-minute stem); subsequent calls ~5.6–6.2 s; Slakh full pipeline mean increased from 24.63 s to 28.53 s/track but stays within the 40 s/track guardrail (9.5× realtime).

### 5.5 MUSDB fusion — architecture and routing

- New `tools/music/separate_fusion.py`:
  - `MODEL_NAME="fusion_4stem"`, `SOURCES=("drums","bass","other","vocals")`.
  - `_melband_separator()`: lazy cached `audio_separator.Separator` with `use_native_fp16=True`, `use_autocast=False`, `normalization_threshold=1.0`, `amplification_threshold=0.0`, `sample_rate=44100`, `mdxc_params={"batch_size": 2}`, loaded with MIT checkpoint `vocals_mel_band_roformer.ckpt`. Workaround for audio-separator writing output filenames relative to its own output dir: outputs are resolved under the dedicated `_fusion_work_out` dir and moved to a per-call work dir, then cleaned; no stale files.
  - `_demucs_model(device)`: lazy cached Demucs v4 `htdemucs` model; `_separate_instrument` loads instrumental via Demucs `load_track`, normalizes mean/std like CLI, calls `apply_model(..., shifts=1, split=True, overlap=0.15, progress=False)`, de-normalizes, writes `drums.wav`, `bass.wav`, `other.wav` as PCM_24 stereo 44.1 kHz; vocals from RoFormer copied as `vocals.wav`.
  - Input handling: WAV 44.1 kHz stereo used directly; otherwise ffmpeg converts to PCM_24 stereo 44.1 kHz.
  - Cache layout: `out_dir/stems/fusion_4stem/{drums,bass,other,vocals}.wav` + `stems.model` marker; returns `separation_seconds`, `cache_hit`, and `stage_seconds` (`vocal_seconds`, `instrument_seconds`).
- Routing:
  - `tools/music/separate_vocals.py`: added `FUSION_MODELS=("fusion_4stem",)` and `_load_fusion_module()` dispatch before validation; error message lists fusion model; existing `htdemucs_ft`, `htdemucs_6s`, `mel_band_roformer` untouched.
  - `veloxvoice/server/api_server.py`: `_stem_models` includes `fusion_4stem`; `_stem_names("fusion_4stem")` returns `("drums","bass","other","vocals")`; `/v1/audio/music/stems` docstring updated; job status/caching generic code works with the 4 outputs.
  - `benchmark/studio/eval_musdb.py`: added `--separator {htdemucs_6s,fusion_4stem}`; `run_separation` selects expected stems/marker/stem dir per separator; `eval_one_musdb` folds `other+guitar+piano` only when guitar/piano files exist, otherwise reads direct `other.wav`; manifest split per separator (`separation_manifest_fusion_4stem.json`); protocol text records separator/other estimate/speed; per-track timing includes `stage_seconds`; stage sums aggregated; tracks filter respected with `--reuse-refs`.
- Why fusion works: RoFormer supplies a cleaner vocal estimate (11.47 dB median SDR) and its instrumental removes vocal interference before htdemucs, allowing htdemucs to allocate capacity to drums/bass/other; on the 50-track test set, other improved +0.76 dB over htdemucs_6s and vocals +2.76 dB, for an overall +1.585 dB mean SDR at 10.61× realtime.

### 5.6 Evaluation, timing, and governance changes

- **`common.py`:**
  - `frame_f1(ref, est, hop=0.01, pitch_min, pitch_max)` — vectorized boolean pitch×time frame matrix; supports pitched MIDI range 21..108 or drum lane ids 0..4; returns frame F1/P/R/TP/FP/FN and protocol metadata.
  - `bootstrap_micro_f1(rows, class_names, n_boot=1000, seed=20261218)` — file-level bootstrap resampling of per-file TP/FP/FN; returns 95% CIs for micro and macro F1.
- **`eval_slakh.py`:** adds `onset_offset` (offset_ratio=0.2) and `frame` metrics per lane/drums; adds overall pooled onset+offset by lane, mean/median frame F1 by lane, macro values; graceful handling when evaluated list is empty/None; explicit error print if `studio_tracks.json` missing with `--sessions-dir` hint; protocol string lists ByteDance/TCN components.
- **`eval_idmt_drums.py`:** protocol description updated to TCN; adds `confidence_intervals` to overall and per family; imports `bootstrap_micro_f1`; keeps per-file/per-class schema backward compatible.
- **`eval_guitarset.py`:** protocol `outputs` descriptions updated (RMS-validated Ins, max 7 notes/bar, ≤2/onset); raw uses production `assemble_guitar_raw_notes`; limits updated; `--resume` works with partial result rows.
- **`eval_musdb.py`:** separator option, 4-stem other handling, stage timings/sums, manifest naming, fresh `--reuse-refs` track filtering; speed note distinguishes process-cached fusion vs per-track CLI 6-stem.
- **`studio_engine.build_studio_bundle`:** instrumented `stage_seconds` dict: classification, piano, guitar, bass, electronic, drums, lanes, staff, total; stored in `studio_tracks.json` and `meta`.
- **`summarize.py`:** dynamic separator/other labels, Slakh onset+offset/frame lines, IDMT bootstrap CI line, guitar fresh/median RTF fallback, MUSDB stage sums, MUSDB reference table.
- **New governance files:**
  - `baseline_reference.json`: frozen pre-change metrics (MUSDB 8.238 dB/22.07×, Slakh macro .17499, GuitarSet raw .45891/final .27309, IDMT .70592/.66667).
  - `regression_gate.py`: 10 checks; tolerates rounding noise; verifies non-regression and speed guardrails; JSON output option; exit status.
  - `SOTA_REFERENCES.md`: external reference values, protocols, URLs/date and comparability caveats.
  - `results/*.pre_*.json`: pre-improvement snapshots copied before overwriting results.
  - `README.md`: rewritten with current results, protocol details, Phase 0/1 changes, submission notes, file map.
- **New test-data export:** `export_test_data.py` writes all CSVs/Markdown English tables and `results/tables/README.md`; generated files committed under `benchmark/studio/results/`.

### 5.7 Fixes and robustness details

- Grid snap in `postprocess_drum_events` now requires `candidate >= 0.0`; previously a negative candidate at time ~0 clamped to 0 while reported phase remained negative, causing residual/grid inconsistency in tests and UI. Now only non-negative grid candidates snap.
- TCN path uses `snap_tolerance_s=0.015` instead of the default wide 16th-grid tolerance; prevents an inaccurate SheetSage BPM from shifting accurate TCN onsets by up to 50 ms (Slakh drum F1 0.571→0.646 after this fix).
- Drum model input peak-normalizes to 0.92: matches synthetic training normalization and makes separated stems gain-invariant (Slakh merged HH/kick/snare F1 improved from ~0.57 to ~0.75 before 5-lane split).
- Piano ByteDance model caching avoids per-call 4.8 s load and DataParallel construction churn; lock prevents concurrent threads from corrupting shared model state in a threaded API server.
- `separate_fusion` cleans its temporary work dirs and audio-separator output files per call; verified two sequential calls produce valid 30 s stems and second call reuses warm models (3.28 s vs 7.19 s on a 30 s clip).
- Benchmark timing hygiene: fresh session directories for Slakh/GuitarSet and `--force-sep` for MUSDB; handled SheetSage2 CUDA assert via server restart + `--resume`; documented in README so cached separation (0 s) is not mistaken for fresh timing.

---

## 6. Test data organization (English, under `benchmark/studio`)

Generated and ready to inspect:

| Path | Location | Description |
| --- | --- | --- |
| `results/TEST_DATA_EN.md` | `benchmark/studio/results/` | Complete English Markdown digest: headline test data, all 50 MUSDB tracks, 12 Slakh tracks + overall/drum lanes, 24 GuitarSet clips + style breakdown, 94 IDMT files + family breakdown |
| `results/tables/musdb18hq_per_track.csv` | `benchmark/studio/results/tables/` | Per-track timings and BSSEval/SI-SDR metrics (all stems) |
| `results/tables/slakh2100_per_track.csv` | same | Per-track timings, lane P/R/F1/counts, frame/onset+offset F1, per-drum-lane F1 |
| `results/tables/slakh2100_per_lane.csv` | same | Overall Slakh lane metrics |
| `results/tables/slakh2100_by_drum_lane.csv` | same | Pooled drum 5-lane metrics |
| `results/tables/guitarset_per_clip.csv` | same | Per-clip raw/final P/R/F1/TP/FP/FN and timings |
| `results/tables/guitarset_by_style.csv` | same | Comp/solo pooled metrics |
| `results/tables/idmt_drums_per_file.csv` | same | Per-file timings, event counts, class P/R/F1/TP/FP/FN |
| `results/tables/idmt_drums_by_family.csv` | same | WaveDrum/RealDrum/TechnoDrum metrics |
| `results/tables/README.md` | same | Data dictionary for every CSV column |

Regenerate at any time (after updating result JSONs):

```bash
cd /path/to/velox-voice
"${VENV_PY:-python3}" benchmark/studio/export_test_data.py
```

---

## 7. Caveats and limitations

1. **Subset sizes:** Slakh uses a deterministic 12-track subset of the 151-track official test set; GuitarSet uses 24 of 360 clips. These are sufficient for regression tracking and development decisions but not for official leaderboard submission claims.
2. **Protocol comparability:** BSSEval was run at 22.05 kHz resampling (pilot delta <0.02 dB vs 44.1 kHz) with direct 4-stem `other`; external leaderboard numbers may use different resampling/window/aggregation. Slakh/GuitarSet metrics differ from MT3/SOTA protocols (MT3 uses all-instrument frame/note metrics and supervised training; GuitarSet SOTA typically uses 6-fold player cross-validation and frame F1).
3. **IDMT supervision:** the TCN is trained on IDMT isolated `*_train.wav` one-shots rendered into synthetic mixtures. This is in-domain supervised training, not zero-shot, and the `*_train.wav` reference only produces isolated hits from IDMT kits. Reference models N2N/ADTOF may use different training datasets (e.g., E-GMD) or inputs (drum stems vs MIX); direct leaderboard ranking requires verifying protocol alignment.
4. **GuitarSet fresh timing:** all 24 clips used fresh sessions, but the run was split into two batches (18 + 6) after SheetSage2 hit its known CUDA device-side assert; timing is per-clip wall times summed across both fresh batches. `total_wall_seconds` in the JSON reflects the last resume batch only; overall RTF is computed from summed per-clip wall times.
5. **MUSDB model cache timing:** `fusion_4stem` caches models in process; the first track includes checkpoint load, remaining 49 reuse warm models. This matches a long-lived API server but differs from an isolated per-track CLI cold-start measurement. The reported overall RTF (10.61×) is for the process-cached production path; a cold-start per-track path would add ~1–2 s once per process only.
6. **SheetSage2 stability:** the underlying SheetSage2 model can hit `CUDA error: device-side assert triggered` under long sequences/GPU contention. The benchmark documents restart + `--resume`; production stability work (auto-restart/queue isolation) remains a roadmap item from the original plan.
7. **Licenses:** MUSDB18-HQ is research-only; Slakh CC-BY-NC-SA 4.0; GuitarSet CC-BY 4.0; IDMT CC-BY-NC-ND 4.0. Drum TCN weights are derived from IDMT data (research-only pending legal review). Mel-Band RoFormer checkpoint is MIT; Demucs checkpoint follows upstream terms. No audio datasets are committed (`data/`, `cache/` gitignored).
8. **Leaderboard submission status:** no result has been submitted by us yet. MUSDB18-HQ is ready for manual MVSEP upload after re-running `fusion_4stem` on MVSEP's `musdb18_mixtures.zip` naming (`musdb_XXX_{vocals,bass,drums,other}.wav`, zip of 200 files). StemSplit benchmark is not an open upload leaderboard; Slakh/GuitarSet/IDMT public leaderboards (sota2.com) are paper-result indexes requiring full official splits, matching protocols, public report/code, and contact via hello@sota2.com.

---

## 8. Submission readiness checklist

| Dataset | Ready now? | What remains before a leaderboard submission |
| --- | --- | --- |
| MUSDB18-HQ | **Ready to submit now** via MVSEP (manual) | Download MVSEP `musdb18_mixtures.zip`; run `fusion_4stem` on its 50 mixtures; name outputs `musdb_XXX_{vocals,bass,drums,other}.wav`; zip 200 files; upload at https://mvsep.com/quality_checker (Dataset Type = MUSDB18 (Test)); declare no test-set training. Optional: contact StemSplit team for benchmark inclusion. |
| IDMT-SMT-Drums | Near-ready (full 94 MIX set evaluated) | Publish short technical report/arXiv + public code/weights (with license/derived-weights notice); clearly state in-domain training on IDMT isolated train one-shots and protocol details; email hello@sota2.com requesting inclusion/correction. |
| GuitarSet | Not yet for leaderboard | Run full 360 clips (zero-shot or standard 6-fold protocol), report Frame F1 / Onset F1 / Onset+Offset F1 matching sota2/MT3-style protocol; publish report + code; contact sota2. |
| Slakh2100 | Not yet for leaderboard | Run full official 151-track test split; support all Slakh instrument classes or clearly match sota2/MT3 Flat/Piece-wise/Instrument-wise note F1 with offsets; publish report + code; contact sota2. |
