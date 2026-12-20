# Accuracy

VeloxStudio Transcription algorithm (`engine=studio`), current production
pipeline: `htdemucs_6s` stems → SheetSage2/MERT upstream + Basic Pitch ONNX
(guitar/bass/piano stems) + IDMT-trained drum TCN; MUSDB18-HQ uses the
4-stem `fusion_4stem` route. Only the current scheme and current results are
reported here; tuning notes and open problems for agents live in
[`accuracy-tuning.md`](../../../.opencode/skills/veloxvoice-music/references/accuracy-tuning.md).

Metrics of record:

- **MUSDB18-HQ** — BSSEval v4 median SDR per stem, mean of the 4 stem medians
  (dB, higher better), official 50-track test split.
- **Slakh2100** — `mir_eval` note onset+pitch macro F1 (50 ms / 50 cents),
  10 ms frame macro F1 and onset+offset macro F1 (offset ratio 0.2) over four
  supported lanes (Piano/Guitar/Bass/Drums); 12/151 Slakh2100-redux test subset,
  zero-shot, raw recognized guitar.
- **GuitarSet v1.1.0** — `mir_eval` note onset+pitch F1 (50 ms / 50 cents);
  raw recognized guitar and sparse UI lane; 24/360 clips, zero-shot.
- **IDMT-SMT-Drums v2** — 3-class onset F1 at 50 ms (micro / macro); 94/95
  available MIX files.

## Current results (tested 2026-12-19, fresh sessions)

![VeloxStudio accuracy vs SOTA](accuracy_benchmark.png)

| Dataset | Split / items | Metric | Current | SOTA / reference | Gap |
| --- | --- | --- | ---: | ---: | ---: |
| **MUSDB18-HQ** | 50/50 official test tracks | mean SDR (dB) | **9.823** | 9.91 (`mdx_extra_q`) | −0.087 dB (~−0.9%) |
| **Slakh2100** | 12/151 test tracks (redux subset) | note F1 / frame F1 / onset+offset F1 | **0.450 / 0.391 / 0.270** | 0.79 frame F1 (MT3; different protocol) | not directly comparable |
| **GuitarSet v1.1.0** | 24/360 clips (zero-shot) | raw F1 (P/R) | **82.15%** (86.26 / 78.42) | 91.2% (GAPS+GS supervised); zero-shot ref 88.1% | −9.05 pp vs supervised (−9.9% rel); −5.95 pp vs zero-shot ref |
| **GuitarSet v1.1.0** | same | UI lane F1 (P/R) | **75.52%** (94.84 / 62.74) | ours raw 82.15% | −6.63 pp display thinning |
| **IDMT-SMT-Drums v2** | 94/95 MIX files | micro / macro onset F1 | **96.82% / 96.72%** | 94.90% N2N / 94.67% ADTOF | nominal +1.92 / +2.15 pp* |

\* IDMT reference scores are external-supervised (E-GMD / ADTOF) and our TCN
is trained in-domain on IDMT isolated train one-shots; treat as an in-domain
result until protocols are aligned.

Per-lane detail:

| Dataset / lane | Precision | Recall | F1 | Notes |
| --- | ---: | ---: | ---: | --- |
| Slakh piano | 0.4749 | 0.4204 | **0.4460** | frame 0.362; onset+offset 0.124 |
| Slakh guitar (raw) | 0.5185 | 0.3257 | **0.4001** | frame 0.457; onset+offset 0.176; UI-only lane F1 0.2705 |
| Slakh bass | 0.3704 | 0.2596 | **0.3053** | frame 0.361; onset+offset 0.230 |
| Slakh drums (5-lane joint) | 0.6766 | 0.6227 | **0.6485** | frame 0.382; onset+offset 0.550 |
| GuitarSet raw | 0.8626 | 0.7842 | **0.8215** | 24/360 clips, zero-shot |
| GuitarSet UI lane | 0.9484 | 0.6274 | **0.7552** | max 7 notes/bar, ≤2/onset |
| IDMT kick / snare / hi-hat | 0.9769 / 0.9167 / 0.9671 | 0.9922 / 0.9886 / 0.9648 | **0.9845 / 0.9513 / 0.9659** | micro 0.9682 [0.9587, 0.9767]; macro 0.9672 [0.9560, 0.9765] |

MUSDB per-stem SDR (median dB): drums 10.35, bass 10.00, other 7.47, vocals
11.47; clean held-out references `htdemucs_ft` 9.01 and `htdemucs` 8.69.
`mdx_extra_q` is the top leaderboard entry but used extra training data
including the MUSDB test set (see `reference.md`).

All runs: 0 errors; 32 targeted tests pass; regression gate 10/10.

## Speed / RTF advantage

RTF is reported as **audio seconds / wall seconds** (higher = faster than
realtime); for source separation, separation-only wall time is used. The
bottom panel of `accuracy_benchmark.png` plots these measured speedups against
the 1× realtime line and the configured guardrails.

| Dataset | Ours RTF (× realtime) | Ours wall time | Guardrail | SOTA accuracy reference | SOTA ref. size | SOTA RTF | Speedup vs SOTA RTF |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **MUSDB18-HQ** | **10.61×** (median 10.48×) | 23.50 s/track mean; 1,175.2 s total | ≥10× | `mdx_extra_q` | 334.5M (4× HDemucs v3) | n/r | n/r |
| **Slakh2100** | **11.35×** | 23.88 s/track mean; max 34.80 s; 290.6 s total | ≥5× (max ≤40 s) | MT3 | ~60M (T5 seq2seq) | n/r | n/r |
| **GuitarSet v1.1.0** | **7.54×** (median clip 7.68×) | 2.84 s/clip mean; 68.2 s total | ≥5× | GAPS+GS | ~20.2M (CRNN) | n/r | n/r |
| **IDMT-SMT-Drums v2** | **~739×** | 0.0206 s/file mean; 1.94 s total processing | ≥200× | N2N (10-step) | 380M (50M + MERT-330M) | n/r | n/r |

`n/r` = not reported in the cited source, and no hardware-matched RTF is
frozen in [`reference.md`](reference.md); therefore no numeric speedup against
SOTA RTF is claimed here. The measured × realtime figures and guardrail
margins above are the reproducible speed advantage of the current pipeline.

## What moves the metric (and what does not)

| Lever | Current measured contribution | Verdict |
| --- | --- | --- |
| **Basic Pitch ONNX** on active guitar/bass/piano stems | GuitarSet raw F1 **82.15%**, UI **75.52%**; Slakh note **0.450**, frame **0.391**, onset+offset **0.270** | primary recognizer; main accuracy lever |
| **50 ms release-tail trim** + **50 ms drum event duration** | Slakh onset+offset macro **0.270**, frame macro **0.391**; drums onset+offset **0.550** | keep |
| **Parallel per-stem Basic Pitch** (thread-local ONNX sessions) | Slakh mean **23.9 s/track**, RTF **11.35×** | keep speed headroom |
| **Raw `guitar_raw` lane** with sparse UI thinning | Slakh guitar raw **0.400** vs UI **0.271**; GuitarSet raw **0.822** vs UI **0.755** | keep; TAB stays readable (≤7 notes/bar) |
| **`htdemucs_6s` / `fusion_4stem` separation** | MUSDB **9.823 dB**; Slakh errors dominated by dense-mix stem bleed/misses | keep MUSDB; Slakh separation/fine-tune is the main lever |
| **SheetSage2/MERT upstream** | main Studio engine for vocal/lead-sheet Ins, chords, classification and playback | keep upstream; not a polyphonic piano-note model |
| **Harmonic-comb deterministic tracker** | deterministic fallback and note-evidence gate; lower ceiling on dense polyphony/noisy timbres | fallback + evidence only |
| Naive unions of Basic Pitch with ByteDance/harmonic-comb notes; expanding bass pitch range | degraded current F1 on piano/guitar/bass | do not use (ablations in skill reference) |

## Defaults

- **Studio stems:** `VELOX_DEMUCS_MODEL=htdemucs_6s`; MUSDB route `fusion_4stem`
  (Mel-Band RoFormer vocals + `htdemucs` 4-stem on instrumental).
- **Guitar/bass/piano:** `tools/music/basic_pitch_model.py` on separated stems;
  model `data/model/music/basic_pitch/nmp.onnx` (230 KB, Apache-2.0);
  guitar 40–88, bass 28–60 with confidence ≥ 0.50, piano 21–108; 50 ms
  release-tail trim; fallback harmonic-comb / ByteDance / SheetSage.
- **Drums:** `tools/music/drum_model.py` TCN, 5 lanes via high-band decay split,
  50 ms event durations.
- **UI/raw guitar:** `lanes.guitar_raw` persisted before display thinning;
  `lanes.guitar` keeps max 7 notes/bar, ≤2 notes/onset.
- **Upstream:** SheetSage2 + MERT-v2-FullSong remain the upstream vocal,
  lead-sheet, chord and classification engine.
- **Weights:** default `<repo>/data/model/music` (`data/model/music/README.md`);
  `scripts/check_music_models.py` checks/downloads core weights; `onnxruntime
  >= 1.17` in `requirements/server.txt`.

## Known gaps (summary)

- **P0 Slakh timing/offset:** onset+offset macro 0.270 (piano 0.124, guitar
  0.176, bass 0.230, drums 0.550); frame macro 0.391. Still the weakest metric
  family; energy-decay release/offset modeling is the next target.
- **P1 Slakh multi-instrument accuracy:** macro note F1 0.450 vs MT3-level
  supervised multi-instrument systems; dense-mix stem errors and zero-shot
  Basic Pitch domain gap dominate. Full official 151-track test needed before
  any leaderboard claim; supervised Slakh fine-tuning is the main path.
- **P1 GuitarSet:** zero-shot 24/360 subset raw 82.15% is −9.9% relative to
  supervised SOTA 91.2% and −6.8% to zero-shot 88.1%; run full 360 clips before
  paper claims; UI thinning costs ~0.066 F1 / 0.157 recall.
- **P2 speed:** MUSDB RTF margin is tight (+6.1% overall, +4.8% per-track
  median above 10×); Slakh longest track 34.80 s vs 40 s cap (13% headroom).
- **P3 protocol:** IDMT in-domain caveat; `mdx_extra_q` training-data caveat;
  Slakh original 225-track vs 12/151 redux subset; GuitarSet subset and
  onset-F1 protocol.

## Files

- Methodology, reproduction, weights and dataset licenses:
  [`README.md`](README.md)
- Frozen SOTA references, protocols and comparability notes:
  [`reference.md`](reference.md)
- Per-item test data and CSV column dictionary:
  [`results/TEST_DATA_EN.md`](results/TEST_DATA_EN.md)
  and machine-readable [`results/tables/*.csv`](results/tables/)
- Raw result JSONs: [`results/`](results/)
- Unified benchmark CLI: `tools/bench_studio.py` (`report` regenerates
  `accuracy_benchmark.png`, `results/TEST_DATA_EN.md` and `results/tables/*.csv`;
  `gate` runs the regression checks)
- Agent tuning/gap/workflow notes:
  [`accuracy-tuning.md`](../../../.opencode/skills/veloxvoice-music/references/accuracy-tuning.md)
