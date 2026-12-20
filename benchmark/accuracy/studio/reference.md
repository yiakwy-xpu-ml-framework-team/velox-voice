# VeloxVoice — VeloxStudio SOTA reference snapshot

Frozen external references plus the current VeloxStudio (ours) rows for the
benchmark suite. External values are published/leaderboard numbers, not re-run
here unless stated; verified 2026-12-19. `M` = million parameters; `n/r` = not
reported in the cited source.

## MUSDB18-HQ (4-stem source separation)

| Model | Arch | Size | Bass | Drums | Other | Vocals | Mean SDR (dB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mdx_extra_q` | HDemucs v3 × 4 | 334.5M (162MB) | 11.42 | 11.49 | 7.67 | 9.04 | **9.91** |
| `htdemucs_ft` | HTDemucs v4 × 4 (fine-tuned) | 168M (~337MB fp16) | 10.38 | 10.11 | 6.34 | 9.19 | 9.01 |
| `htdemucs` | HTDemucs v4 | 42.0M (~84MB fp16) | 9.78 | 10.01 | 6.42 | 8.53 | 8.69 |
| `htdemucs_6s` | HTDemucs v4 (6-source) | 27.4M (~55MB fp16) | 9.11 | 9.54 | 5.74 | 8.66 | 8.26 |
| **VeloxStudio `fusion_4stem` (ours)** | Mel-Band RoFormer + HTDemucs v4 | 42.0M (HTDemucs) + RoFormer | 10.0001 | 10.3474 | 7.4739 | 11.4718 | **9.8233** |

- **Dataset / protocol:** MUSDB18-HQ official 50-track test split (4 stems);
  BSSEval v4 median SDR per stem, 1 s window/hop, mean of 4 stem medians.
  Ours: 50/50 tracks, 22.05 kHz BSSEval (pilot delta <0.02 dB vs 44.1 kHz),
  same leaderboard convention.
- **Comparability:** same split/metric; `mdx_extra_q` is a leaderboard entry
  trained with extra data including the MUSDB test set per Demucs README, so
  clean held-out references are `htdemucs_ft` 9.01 and `htdemucs` 8.69.
  `htdemucs_6s` (Meta internal training; `other` = piano+guitar+other summed)
  and partial `mdx_net_inst_hq3` (vocals only 5.81, excluded from mean) are not
  full clean 4-stem references. Ours vs `mdx_extra_q`: mean −0.087 dB
  (−0.9%); per stem bass −1.42, drums −1.14, other −0.20, vocals +2.43 dB;
  vs `htdemucs_ft`: mean +0.81 dB.
- **Sources / models:** StemSplitio `stem-separation-benchmark-2026` HF
  leaderboard (<https://huggingface.co/datasets/StemSplitio/stem-separation-benchmark-2026>,
  fetched 2026-12-19); HDemucs (Défossez, "Hybrid Spectrogram and Waveform
  Source Separation", 2021); HTDemucs (Rouard, Massa, Défossez, "Hybrid
  Transformers for Music Source Separation", ICASSP 2023,
  arXiv:2211.08553); training-data notes from the Demucs README.

## Slakh2100 (multi-instrument transcription)

| Model | Arch | Size | Test set / setting | Frame F1 | Onset F1 | Note F1 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| MT3 (SOTA ref) | T5 encoder–decoder Transformer | ~60M | Original test split (225 tracks); supervised multi-dataset, all instruments | **0.79** | 0.76 | — |
| **VeloxStudio (ours)** | Basic Pitch + TCN pipeline (`htdemucs_6s` stems) | 230KB + 1.1MB | Redux subset (12/151 tracks); zero-shot, 4 lanes | 0.391 | — | **0.450** (macro) |

- **Dataset / protocol:** Slakh2100-redux (CC-BY-NC-SA 4.0), 151 official redux
  test tracks; ours uses deterministic 12/151 subset (seed 20261218,
  3,250.28 s), four lanes Piano/Guitar/Bass/Drums (generated/unsupported
  classes excluded). `mir_eval` note onset+pitch F1 (50 ms/50 cents),
  onset+offset F1 (offset ratio 0.2), 10 ms frame F1.
- **Comparability:** not directly comparable — 12/151 redux subset vs original
  225-track test split, 4 supported lanes vs all instruments, zero-shot vs
  supervised, note F1 vs frame F1. Ours macro note **0.4500** (micro 0.4760),
  frame **0.3907**, onset+offset **0.2701**; lane note F1 piano 0.4460,
  guitar 0.4001 (raw), bass 0.3053, drums 0.6485. Directional only; full
  151-track run is planned after optimization.
- **Sources / models:** MT3 — Gardner et al., "MT3: Multi-Task Multitrack
  Music Transcription", ICLR 2022, arXiv:2111.03017 (T5 encoder–decoder;
  size ~60M per main text, Appendix Table 4 lists 93.7M).

## GuitarSet v1.1.0 (guitar transcription)

| Model (configuration) | Arch | Size | Setting | P (%) | R (%) | F1 (%) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **GAPS+GS** (fine-tuned) | CRNN (freq-CNN + GRU) | ~20.2M (~99MB) | Supervised test split | 91.3 | 90.7 | **91.2** |
| Lu et al. 2023 (Perceiver TF) | Time–frequency Perceiver | n/r | Supervised test split | — | — | 91.1 |
| SpecTNT | Time–frequency Transformer | n/r | Supervised test split | — | — | 90.7 |
| MT3 | T5 encoder–decoder Transformer | ~60M | Supervised test split | — | — | 90.0 |
| Riley et al. GS+FL | CRNN | ~20.2M | Supervised test split | 91.1 | 88.5 | 89.7 |
| GAPS (fine-tuned, zero-shot) | CRNN | ~20.2M | Zero-shot, entire set | 91.1 | 85.9 | 88.1 |
| Riley et al. FL | CRNN | ~20.2M | Zero-shot, entire set | 88.0 | 87.1 | 87.3 |
| GAPS (from scratch, zero-shot) | CRNN | ~20.2M | Zero-shot, entire set | 92.4 | 81.8 | 86.1 |
| **VeloxStudio (ours)** | Basic Pitch + SheetSage2/`htdemucs_6s` | 230KB ONNX | Zero-shot, 24/360 subset | 86.26 | 78.42 | **82.15** |

- **Dataset / protocol:** GuitarSet v1.1.0 (CC-BY 4.0), 360 clips; ours uses
  deterministic 24/360 subset (players `00`–`05`; 2 comp + 2 solo each;
  514.27 s), mono-mic audio + JAMS `note_midi`. Metric: onset-only note F1 at
  50 ms/50 cents (`mir_eval`; no offsets/velocity), standard test split for
  supervised rows and entire set for zero-shot rows (GAPS ISMIR 2024 Tables
  3–4). F1 is the common metric; P/R are listed where reported.
- **Comparability:** metric convention matches; ours is a 24/360 subset and
  zero-shot. Raw F1 82.15% (P 86.26 / R 78.42) is −9.05 pp (~9.9% relative)
  below supervised SOTA 91.2% and −5.95 pp (~6.8%) below best zero-shot 88.1%.
  UI-only sparse lane: F1 75.52% (P 94.84 / R 62.74; display metric, not SOTA
  comparison). Directional until the full 360-clip run.
- **Sources / models:** GAPS — Riley et al., "GAPS: A Large and Diverse
  Classical Guitar Dataset and Benchmark Transcription Model", ISMIR 2024,
  arXiv:2408.08653; Lu et al., "Multitrack Music Transcription with a
  Time-Frequency Perceiver", ICASSP 2023, arXiv:2306.10785; SpecTNT — Lu et
  al., ISMIR 2021; MT3 — Gardner et al., ICLR 2022, arXiv:2111.03017; Riley
  et al. GS+FL / domain adaptation — ICASSP 2024, arXiv:2402.15258; CRNN —
  Kong et al., high-resolution piano transcription, IEEE/ACM TASLP 2021
  (~20.2M note-model params).

## IDMT-SMT-Drums v2 (drum transcription)

| Model | Arch | Size | Training data | IDMT onset F1 (%) |
| --- | --- | --- | --- | ---: |
| **N2N (10-step)** | Diffusion Transformer | 380M (50M + MERT-330M) | E-GMD (440 h) | **94.90** |
| ADTOF | CRNN | n/r | ADTOF dataset | 94.67 |
| N2N (5-step) | Diffusion Transformer | 50M + MERT-330M | E-GMD | 93.74 |
| DT-Ensemble | CRNN | n/r | TMIDT, MDB, ENST, RBMA | 91.49 |
| N2N (1-step) | Diffusion Transformer | 50M + MERT-330M | E-GMD | 91.22 |
| OaF Drums | CRNN | n/r | E-GMD | 85.72 |
| hFT-Transformer | Transformer | 5.5M | E-GMD | 70.61 |
| **VeloxStudio (ours)** | 6-layer dilated TCN | 0.27M (~1.1MB) | In-domain: IDMT train one-shots (synthetic mixtures) | **96.82 micro / 96.72 macro** |

- **Dataset / protocol:** IDMT-SMT-Drums v2 (CC-BY-NC-ND 4.0); ours evaluates
  94/95 annotated MIX files with available audio (WaveDrum 70, RealDrum 13,
  TechnoDrum 11; 1,431.05 s), 3 classes KD/SD/HH (closed/open/crash merged to
  HH); `mir_eval` note-wise onset F1, 50 ms tolerance, predicted duration
  100 ms, IDMT 3-hit setting; bootstrap 95% CI micro [95.87, 97.67], macro
  [95.60, 97.65].
- **Comparability:** metric, 50 ms tolerance and 3-class target align; training
  differs — ours is in-domain supervised on IDMT isolated `*_train.wav`
  one-shots rendered into synthetic mixtures, while N2N uses E-GMD and ADTOF
  uses ADTOF dataset; one missing-audio MIX file is skipped (94/95). Treat as
  in-domain result, not a leaderboard rank.
- **Sources / models:** N2N — Yeung et al., "Noise-to-Notes: Diffusion-based
  Generation and Refinement for Automatic Drum Transcription",
  arXiv:2509.21739v2, Table 1; ADTOF — Zehren et al., ISMIR 2021; OaF Drums —
  Callender et al. (E-GMD); DT-Ensemble — Vogl et al.; hFT-Transformer —
  Toyama et al., ISMIR 2023; sota2 IDMT-SMT-Drums listing (fetched 2026-12-19).

## Other tasks (outside the current SOTA matrix)

- **Chord/harmony recognition:** Studio uses SheetSage2/harmony bundle;
  no public benchmark or frozen SOTA yet (next: standard chord corpus +
  `mir_eval`).
- **Beat/tempo tracking:** used for grid snapping/UI; no frozen SOTA (next:
  beat F1 / tempo on GTZAN/Ballroom).
- **String/fret accuracy:** TAB UI invariants only; no accuracy metric yet
  (next: exact-match against GuitarSet annotations).
- **Note offset/sustain:** evaluated on Slakh2100 (onset+offset macro 0.2701,
  frame macro 0.3907); no external SOTA frozen yet.
- **Audio MOS:** no listening test / reference-free metric yet.
