# VeloxVoice — VeloxStudio SOTA reference snapshot (locked 2026-12-18)

This file freezes the reference numbers, protocols, and sources used by the
VeloxStudio (VeloxVoice `studio` mode) benchmark suite so later comparisons cannot drift silently.
Reference values are external published/leaderboard numbers, not re-run on
this machine unless stated. Update quarterly with a new dated snapshot.

## MUSDB18-HQ (4-stem source separation, official 50-track test split)

- **Leaderboard / source**: StemSplitio `stem-separation-benchmark-2026`
  (Hugging Face dataset, README fetched 2026-12-18):
  <https://huggingface.co/datasets/StemSplitio/stem-separation-benchmark-2026>
- **Protocol**: MUSDB18-HQ test split, BSSEval v4 median SDR per stem over
  1 s windows/hop, mean of the four stem medians (leaderboard convention).
  Closest to our protocol; our BSSEval runs at 22.05 kHz resampling (pilot
  delta vs 44.1 kHz < 0.02 dB) and SI-SDR at native 44.1 kHz.

| Model (4-stem) | Drums | Bass | Other | Vocals | Mean SDR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mdx_extra_q` (MDX, 4-model ensemble) | 11.42 | 11.49 | 7.67 | 9.04 | **9.91** |
| `htdemucs_ft` (Demucs v4 fine-tuned) | 10.38 | 10.11 | 6.34 | 9.19 | 9.01 |
| `htdemucs` (Demucs v4 single) | — | — | — | — | 8.69 |
| `htdemucs_6s` (6-stem folded to 4) | 9.54 | 9.11 | 5.74 | 8.66 | 8.26 |

- Note: the `other` column has a documented evaluation caveat for 6-stem
  models (guitar/piano folded); our result records the aggregation used.
- Our previous snapshot in this repo quoted the same values from the
  StemSplit 2026 table (fetched 2026-12-18).

## Slakh2100 (multi-instrument transcription)

- **Dataset**: Slakh2100, CC-BY-NC-SA 4.0 (Zenodo / HF mirrors). Our
  benchmark uses a deterministic 12-track subset of the official test split
  with `mix.flac`, `all_src.mid`, `metadata.yaml`.
- **Reference**: MT3 supervised multi-instrument frame F1 ≈ **0.79** on
  Slakh2100 (Gardner et al., "MT3: Multi-Task Multitrack Music
  Transcription", ICLR 2022). Protocol differs: MT3 is supervised and
  reports frame F1 over all Slakh instruments; our benchmark reports
  onset+pitch note F1 over the four supported lanes plus (Phase 0 addition)
  10 ms frame F1 and onset+offset F1, with unsupported classes ignored.
- Prior hFT-Transformer / SOTA references for Slakh are protocol-dependent;
  treat only the same-protocol numbers as directly comparable.

## GuitarSet v1.1.0 (guitar transcription)

- **Dataset**: GuitarSet v1.1.0, CC-BY 4.0 (Zenodo record 3371780).
  Our subset: deterministic 24 clips (4 per player; 2 comp + 2 solo);
  mono-mic audio + JAMS `note_midi` ground truth.
- **Reference**: supervised note-level (onset+pitch) F1 on GuitarSet
  ≈ **0.86–0.91** as reported in recent guitar transcription work:
  GAPS 86.1%, SpecTNT ≈ 90.7%, High-Resolution Guitar Transcription
  GS+FL ≈ 89.7% (names quoted from earlier benchmark README; protocol
  varies by paper/training split).
- VeloxStudio (VeloxVoice `studio` mode) runs zero-shot for raw recognition and additionally scores
  the sparse UI display lane separately.

## IDMT-SMT-Drums v2 (drum transcription)

- **Dataset**: IDMT-SMT-Drums v2, CC-BY-NC-ND 4.0 (Zenodo record 7544164;
  Kaggle mirror of the same archive). Our benchmark: 94 annotated MIX tracks
  with available audio.
- **Leaderboard / reference**: sota2 IDMT-SMT-Drums onset F1 listing
  (quoted in repo benchmark README; snapshot date 2026-12-18):
  - N2N 94.9% (Noise-to-Notes, diffusion-based drum transcription,
    <https://arxiv.org/html/2509.21739v2>, 2025)
  - ADTOF 94.67%
  - N2N 93.74%
  - DT-Ensemble 91.49%
  - OaF Drums 85.72%
  - hFT-Transformer 70.61%
- **Protocol caveat**: these references are supervised models; our production
  path is evaluated on the 94 MIX files with no bpm/duration prior, using our
  own 50 ms greedy onset matching and merging closed/open/crash into hi-hat
  (matching IDMT's 3-class ground truth). Our TCN is trained on the isolated
  `*_train.wav` one-shots bundled with IDMT; this is in-domain supervised
  training, not zero-shot. Track per-family and bootstrap 95% CIs.

## Other tasks (not yet in SOTA matrix)

- Chord/harmony recognition, beat/tempo tracking, string/fret accuracy,
  note-offset/sustain accuracy, and audio MOS are not yet benchmarked on
  public leaderboards; Phase 0/2 roadmap tracks these as evaluation backlog.
