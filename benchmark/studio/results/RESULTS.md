# VeloxVoice — VeloxStudio benchmark results

## MUSDB18-HQ test split (50 tracks, 4-stem separation)

`fusion_4stem (Mel-Band RoFormer vocals + htdemucs 4-stem on instrumental; model cached in process)` (VeloxStudio production separation path; other = other (4-stem model output)).

| Stem | BSSEval SDR median (dB) | SIR median | SAR median | SI-SDR mean (dB) |
| --- | ---: | ---: | ---: | ---: |
| drums | 10.35 | 16.44 | 9.02 | 9.80 |
| bass | 10.00 | 16.35 | 6.07 | 7.77 |
| other | 7.47 | 9.67 | 6.26 | 5.96 |
| vocals | 11.47 | 18.25 | 9.55 | 11.61 |

- Mean of per-stem SDR medians (leaderboard convention): **9.82 dB** (StemSplit 2026 reference: htdemucs_6s 8.26, htdemucs_ft 9.01, mdx_extra_q 9.91 dB)
- BSSEval SDR track-macro mean: 9.56 dB (median 9.56 dB; outlier-sensitive, not the leaderboard convention)
- SI-SDR overall mean: 8.78 dB
- Separation wall: 1175.232 s total; mean 23.504 s / track; median 23.899 s / track; RTF median 10.482x realtime; overall audio/separation 10.612x; total audio 12470.98 s.
- BSSEval evaluation wall: 242.436 s (CPU workers).
- Stage sums: vocal_seconds=779.514s, instrument_seconds=394.614s

## Slakh2100 test subset (12 tracks, full Studio pipeline)

| Lane | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| piano | 0.4024 | 0.4637 | **0.4309** | 5434 / 8069 / 6286 |
| guitar | 0.3375 | 0.0766 | **0.1248** | 1685 / 3308 / 20321 |
| bass | 0.2686 | 0.2155 | **0.2391** | 1172 / 3192 / 4266 |
| drums | 0.6769 | 0.6237 | **0.6492** | 9350 / 4463 / 5642 |

- Macro F1: **0.3610**, micro F1: 0.3884 (12 tracks, supported classes Piano/Guitar/Bass/Drums).
- Onset+pitch+offset F1 (offset ratio 0.2): piano=0.1338, guitar=0.0412, bass=0.0800, drums=0.0136; macro 0.0671.
- Frame F1 (10 ms multi-pitch, mean over tracks): piano=0.2765, guitar=0.1801, bass=0.3026, drums=0.2606; macro 0.2550.
- Full pipeline wall: 345.628 s for 3250.28 s audio (mean 28.53 s/track, overall RTF 0.1053 = 9.5x realtime).

## GuitarSet v1.1.0 (24-clip subset, mono mic)

| Output | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| Raw recognized guitar notes | 0.5986 | 0.6066 | **0.6026** | 1636 / 1097 / 1061 |
| Final Studio guitar lane (UI) | 0.6252 | 0.4231 | **0.5046** | 1141 / 684 / 1556 |

- Clips evaluated: 24/24; total audio 514.27 s; transcribe-wall sum 67.36 s.
- Fresh clips: 24; mean 2.81 s, median 2.736 s, median clip RTF 7.994x realtime, overall RTF 7.63x; fresh separation mean 1.627 s.

## IDMT-SMT-Drums v2 (94 annotated MIX tracks)

| Class | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| kick | 0.9769 | 0.9922 | **0.9845** | 2154 / 51 / 17 |
| snare | 0.9167 | 0.9886 | **0.9513** | 1475 / 134 / 17 |
| hh | 0.9671 | 0.9648 | **0.9659** | 4081 / 139 / 149 |

- Micro F1: **0.9682**, macro F1: 0.9672.
- Bootstrap 95% CI over files: micro [0.9587, 0.9767], macro [0.9560, 0.9765].
- Total wall 2.079 s for 1431.05 s audio (mean 0.0206 s/file, RTF 0.00135).
