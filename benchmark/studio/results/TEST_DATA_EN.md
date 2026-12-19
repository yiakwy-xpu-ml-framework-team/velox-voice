# VeloxVoice — VeloxStudio Test Data (English)

Generated from `benchmark/studio/results/*.json` on 2026-12-19 03:40 UTC by `benchmark/studio/export_test_data.py`.

Machine-readable CSV versions of every table are in `benchmark/studio/results/tables/` (column dictionaries in `results/tables/README.md`). Narrative analysis and methodology live in `benchmark/studio/BENCHMARK_REPORT_EN.md` and `benchmark/studio/README.md`.

## 1. Headline test data

| Dataset | Evaluation items | Headline metric | Value | Second metric | Speed |
| --- | --- | --- | --- | --- | --- |
| MUSDB18-HQ (official test) | 50 tracks (50/50, 0 errors) | BSSEval v4 SDR mean of 4 stem medians | 9.823 dB | SI-SDR overall mean 8.784 dB | 10.61x realtime |
| Slakh2100 (test subset) | 12 tracks (0 errors) | Macro note F1 (Piano/Guitar/Bass/Drums) | 0.3610 | Frame macro F1 0.2550; onset+offset macro 0.0671 | 9.5x realtime |
| GuitarSet v1.1.0 (subset) | 24 clips (0 errors) | Raw guitar note F1 | 0.6026 | Final UI guitar F1 0.5046 (recall 0.4231) | 7.63x realtime |
| IDMT-SMT-Drums v2 (94 MIX) | 94 files (0 errors) | Micro onset F1 (50 ms) | 0.9682 | Macro onset F1 0.9672 | ~739x realtime |

## 2. MUSDB18-HQ — 50 official test tracks

Protocol: `fusion_4stem` = Mel-Band RoFormer vocals/instrumental + htdemucs 4-stem on instrumental; BSSEval v4 (`museval`, 1 s windows/hop, no permutation, `framewise_filters=False`, evaluated at 22.05 kHz stereo); SI-SDR native 44.1 kHz. SDR track mean is the mean of the four stem SDRs for that track. Full columns (SIR/SAR/ISR/SI-SDR/eval time) are in `results/tables/musdb18hq_per_track.csv`.

| Track | Audio (s) | Sep (s) | SDR drums | SDR bass | SDR other | SDR vocals | SDR track mean | SI-SDR mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AM Contra - Heart Peripheral | 210.1 | 19.18 | 8.18 | -9.76 | 0.44 | 13.76 | 3.15 | 2.38 |
| Al James - Schoolboy Facination | 200.5 | 19.19 | 7.48 | 12.72 | 6.63 | 11.37 | 9.55 | 8.01 |
| Angels In Amplifiers - I'm Alright | 179.6 | 18.97 | 7.81 | 10.95 | 9.13 | 13.04 | 10.23 | 9.81 |
| Arise - Run Run Run | 219.4 | 22.02 | -2.69 | 12.03 | 1.00 | 15.94 | 6.57 | 3.86 |
| BKS - Bulldozer | 337.0 | 29.22 | 12.85 | 9.98 | 7.41 | 7.10 | 9.34 | 9.94 |
| BKS - Too Much | 220.1 | 20.83 | 10.53 | 14.74 | 7.23 | 14.89 | 11.85 | 11.28 |
| Ben Carrigan - We'll Talk About It All Tonight | 254.9 | 24.27 | 10.51 | 13.39 | 7.51 | 7.85 | 9.81 | 9.71 |
| Bobby Nobody - Stitch Up | 221.2 | 19.96 | 8.00 | 11.82 | 6.58 | 13.26 | 9.92 | 8.81 |
| Buitraker - Revo X | 275.8 | 26.85 | 14.64 | 11.54 | 8.30 | 9.56 | 11.01 | 10.53 |
| Carlos Gonzalez - A Place For Us | 250.2 | 24.62 | 6.70 | -0.20 | 8.90 | 9.99 | 6.35 | 6.35 |
| Cristina Vane - So Easy | 254.1 | 25.05 | 14.09 | 7.37 | 6.98 | 15.22 | 10.91 | 10.11 |
| Detsky Sad - Walkie Talkie | 190.5 | 18.54 | 10.82 | 5.83 | 2.69 | 14.84 | 8.54 | 3.94 |
| Enda Reilly - Cur An Long Ag Seol | 187.0 | 19.53 | 16.60 | 11.65 | 13.26 | 17.36 | 14.72 | 13.92 |
| Forkupines - Semantics | 273.6 | 25.62 | 11.89 | 8.14 | 6.69 | 9.06 | 8.94 | 8.77 |
| Georgia Wonder - Siren | 430.4 | 38.66 | 11.12 | 10.74 | 7.47 | 9.14 | 9.62 | 9.26 |
| Girls Under Glass - We Feel Alright | 317.3 | 27.18 | 9.57 | 5.81 | 6.14 | 6.84 | 7.09 | 6.05 |
| Hollow Ground - Ill Fate | 141.7 | 13.96 | 6.78 | 3.63 | 5.40 | 8.83 | 6.16 | 4.93 |
| James Elder & Mark M Thompson - The English Actor | 205.5 | 18.32 | 8.16 | 8.27 | 9.50 | 10.90 | 9.21 | 9.52 |
| Juliet's Rescue - Heartbeats | 267.6 | 24.36 | 19.08 | 0.12 | 6.90 | 11.81 | 9.48 | 8.84 |
| Little Chicago's Finest - My Own | 281.6 | 23.72 | 8.38 | 7.69 | 3.83 | 18.40 | 9.57 | 6.22 |
| Louis Cressy Band - Good Time | 292.8 | 26.96 | 10.95 | 11.35 | 10.26 | 13.80 | 11.59 | 10.69 |
| Lyndsey Ollard - Catching Up | 227.4 | 20.26 | 8.44 | 11.96 | 9.39 | 16.41 | 11.55 | 11.99 |
| M.E.R.C. Music - Knockout | 270.0 | 24.34 | 12.44 | 14.41 | 9.33 | 13.63 | 12.45 | 11.16 |
| Moosmusic - Big Dummy Shake | 198.9 | 18.53 | 13.61 | 9.63 | 8.20 | 14.25 | 11.42 | 10.85 |
| Motor Tapes - Shore | 246.7 | 22.19 | 9.78 | 12.26 | 13.42 | 8.77 | 11.06 | 10.94 |
| Mu - Too Bright | 272.2 | 26.07 | 16.18 | 12.52 | 8.95 | 16.11 | 13.44 | 9.89 |
| Nerve 9 - Pray For The Rain | 343.7 | 30.68 | 13.34 | 8.71 | 9.41 | 11.49 | 10.74 | 10.68 |
| PR - Happy Daze | 162.7 | 17.70 | 22.70 | 7.48 | 8.80 | 1.66 | 10.16 | 10.68 |
| PR - Oh No | 76.2 | 8.76 | 6.92 | 0.04 | 0.30 | 0.28 | 1.89 | 2.05 |
| Punkdisco - Oral Hygiene | 221.6 | 21.31 | 5.41 | 3.59 | 1.21 | 14.26 | 6.12 | 5.00 |
| Raft Monk - Tiring | 212.2 | 21.21 | 9.11 | 10.02 | 6.11 | 8.18 | 8.36 | 7.50 |
| Sambasevam Shanmugam - Kaathaadi | 317.9 | 29.13 | 11.74 | 14.72 | 8.90 | 18.18 | 13.38 | 12.21 |
| Secretariat - Borderline | 286.9 | 25.89 | 6.95 | 6.21 | 9.24 | 9.98 | 8.09 | 8.01 |
| Secretariat - Over The Top | 251.1 | 24.60 | 8.52 | 11.02 | 7.48 | 11.17 | 9.55 | 10.00 |
| Side Effects Project - Sing With Me | 243.7 | 23.29 | 18.57 | 16.03 | 4.73 | 18.53 | 14.46 | 12.70 |
| Signe Jakobsen - What Have You Done To Me | 177.4 | 17.15 | 5.51 | 3.75 | 7.96 | 14.23 | 7.86 | 7.19 |
| Skelpolu - Resurrection | 395.7 | 34.70 | 11.70 | 13.57 | 4.27 | 3.52 | 8.26 | 8.94 |
| Speak Softly - Broken Man | 253.2 | 25.43 | 9.66 | 18.26 | 13.03 | 9.97 | 12.73 | 12.46 |
| Speak Softly - Like Horses | 312.7 | 30.08 | 8.19 | 22.06 | 10.47 | 10.33 | 12.76 | 12.20 |
| The Doppler Shift - Atrophy | 331.4 | 28.70 | 9.16 | 1.11 | 9.43 | 10.55 | 7.57 | 7.17 |
| The Easton Ellises (Baumi) - SDRNR | 234.7 | 20.86 | 10.68 | 6.18 | 5.05 | 7.07 | 7.25 | 7.65 |
| The Easton Ellises - Falcon 69 | 247.0 | 24.37 | 10.76 | 9.30 | 5.94 | 8.30 | 8.58 | 7.05 |
| The Long Wait - Dark Horses | 305.7 | 29.23 | 9.10 | 10.68 | 8.44 | 11.90 | 10.03 | 9.09 |
| The Mountaineering Club - Mallory | 244.5 | 24.73 | 12.88 | 12.20 | 6.13 | 14.94 | 11.54 | 11.69 |
| The Sunshine Garcia Band - For I Am The Moon | 320.3 | 31.66 | 11.41 | 12.56 | 6.48 | 15.76 | 11.55 | 9.68 |
| Timboz - Pony | 253.1 | 23.27 | 5.46 | 3.48 | 9.24 | 5.62 | 5.95 | 4.67 |
| Tom McKenzie - Directions | 175.8 | 19.27 | 15.71 | 5.55 | 1.95 | 12.02 | 8.81 | 8.87 |
| Triviul feat. The Fiend - Widow | 235.1 | 24.08 | 9.89 | 16.31 | 6.31 | 13.03 | 11.39 | 10.48 |
| We Fell From The Sky - Not You | 207.9 | 19.54 | 12.48 | 5.02 | 8.89 | 8.28 | 8.67 | 7.88 |
| Zeno - Signs | 234.4 | 21.17 | 10.19 | 4.47 | 8.42 | 11.45 | 8.63 | 7.61 |

## 3. Slakh2100 — 12-track test subset (full Studio pipeline)

Metrics: note onset+pitch F1 (50 ms / 50 cents, offsets ignored), 10 ms frame F1, and onset+pitch+offset F1 (offset ratio 0.2). Generated accompaniment, unsupported instrument classes, and unmapped GM percussion are excluded. All 12 tracks were fresh sessions.

### 3.1 Overall lane metrics

| Lane | Precision | Recall | Note F1 | TP / FP / FN | Frame F1 (mean) | Onset+offset F1 |
| --- | --- | --- | --- | --- | --- | --- |
| piano | 0.4024 | 0.4637 | 0.4309 | 5434 / 8069 / 6286 | 0.2765 | 0.1338 |
| guitar | 0.3375 | 0.0766 | 0.1248 | 1685 / 3308 / 20321 | 0.1801 | 0.0412 |
| bass | 0.2686 | 0.2155 | 0.2391 | 1172 / 3192 / 4266 | 0.3026 | 0.0800 |
| drums | 0.6769 | 0.6237 | 0.6492 | 9350 / 4463 / 5642 | 0.2606 | 0.0136 |

### 3.2 Drum 5-lane pooled metrics

| Drum lane | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| kick | 0.6612 | 0.9918 | 0.7934 | 3278 | 1680 | 27 |
| snare | 0.5736 | 0.8716 | 0.6918 | 1703 | 1266 | 251 |
| closed_hat | 0.7761 | 0.4675 | 0.5835 | 4306 | 1242 | 4905 |
| open_hat | 0.2599 | 0.1810 | 0.2134 | 59 | 168 | 267 |
| crash | 0.0360 | 0.0204 | 0.0261 | 4 | 107 | 192 |

### 3.3 Per-track results and timing

| Track | Audio (s) | Wall (s) | Studio (s) | Sep (s) | Piano F1 | Guitar F1 | Bass F1 | Drums F1 | Frame macro | Onset+offset macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Track01876 | 259.0 | 28.55 | 23.40 | 10.57 | 0.2969 | 0.2597 | 0.3339 | 0.7695 | 0.2626 | 0.1008 |
| Track01880 | 246.5 | 31.13 | 22.45 | 10.97 | 0.4208 | 0.0341 | 0.0483 | 0.6779 | 0.2452 | 0.0308 |
| Track01886 | 268.9 | 26.86 | 22.51 | 11.45 | 0.2470 | 0.1837 | 0.0098 | 0.1973 | 0.1153 | 0.0385 |
| Track01929 | 244.9 | 25.74 | 20.73 | 10.03 | 0.4450 | 0.2783 | 0.3162 | 0.4481 | 0.4061 | 0.1095 |
| Track01967 | 252.2 | 24.49 | 19.68 | 9.12 | 0.0000 | 0.0491 | 0.2313 | 0.6290 | 0.1575 | 0.0227 |
| Track01973 | 267.4 | 25.32 | 21.19 | 10.52 | 0.6929 | 0.0493 | 0.1084 | 0.7106 | 0.3114 | 0.0667 |
| Track01976 | 262.8 | 28.54 | 22.15 | 10.28 | 0.1338 | 0.2318 | 0.6143 | 0.6258 | 0.2911 | 0.0740 |
| Track01978 | 303.2 | 29.86 | 24.63 | 11.99 | 0.3152 | 0.1789 | 0.2528 | 0.3756 | 0.2745 | 0.0573 |
| Track02016 | 253.3 | 29.07 | 22.52 | 10.66 | 0.2442 | 0.1285 | 0.0000 | 0.5892 | 0.2690 | 0.0440 |
| Track02040 | 236.8 | 24.57 | 19.26 | 9.59 | 0.5131 | 0.2387 | 0.3132 | 0.7227 | 0.3620 | 0.0472 |
| Track02047 | 367.3 | 38.89 | 30.45 | 14.14 | 0.4675 | 0.0634 | 0.1730 | 0.7807 | 0.2293 | 0.0485 |
| Track02094 | 288.0 | 29.31 | 22.43 | 11.97 | 0.1143 | 0.1098 | 0.1839 | 0.6909 | 0.1355 | 0.0504 |

## 4. GuitarSet v1.1.0 — 24-clip subset (mono mic)

Raw = recognized guitar notes (guitar-stem comb + RMS-validated SheetSage Ins, deduped); final = sparse UI lane (`clean_guitar_lane`, max 7 notes/bar, <=2 notes/onset). Metrics: mir_eval onset+pitch F1 (50 ms / 50 cents). All 24 clips were fresh sessions across two fresh batches (server restart after its known SheetSage2 CUDA assert).

### 4.1 Style breakdown

| Style | Clips | Raw precision | Raw recall | Raw F1 | Final precision | Final recall | Final F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| comp | 12 | 0.5945 | 0.5096 | 0.5488 | 0.6124 | 0.3401 | 0.4373 |
| solo | 12 | 0.6045 | 0.8307 | 0.6997 | 0.6423 | 0.6147 | 0.6282 |

### 4.2 Per-clip results and timing

| Clip | Style | Audio (s) | Wall (s) | Sep (s) | Raw P | Raw R | Raw F1 | Final P | Final R | Final F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00_BN1-129-Eb_comp | comp | 22.3 | 3.066 | 1.650 | 0.7000 | 0.4737 | 0.5650 | 0.7838 | 0.4361 | 0.5604 |
| 00_Jazz2-187-F#_comp | comp | 20.5 | 2.436 | 1.390 | 0.6387 | 0.3140 | 0.4210 | 0.6517 | 0.2397 | 0.3504 |
| 00_BN1-129-Eb_solo | solo | 22.3 | 2.331 | 1.360 | 0.6849 | 0.7042 | 0.6944 | 0.7500 | 0.6338 | 0.6870 |
| 00_Jazz2-187-F#_solo | solo | 20.5 | 2.812 | 1.770 | 0.6765 | 0.6900 | 0.6832 | 0.4915 | 0.2900 | 0.3648 |
| 01_BN1-129-Eb_comp | comp | 22.3 | 3.065 | 1.860 | 0.5185 | 0.5333 | 0.5258 | 0.4750 | 0.3619 | 0.4108 |
| 01_Jazz2-187-F#_comp | comp | 20.5 | 2.184 | 1.160 | 0.5000 | 0.4036 | 0.4467 | 0.4865 | 0.3253 | 0.3899 |
| 01_BN1-129-Eb_solo | solo | 22.3 | 2.840 | 1.670 | 0.7125 | 0.9344 | 0.8085 | 0.7857 | 0.9016 | 0.8397 |
| 01_Jazz2-187-F#_solo | solo | 20.5 | 2.854 | 1.390 | 0.6443 | 0.7500 | 0.6931 | 0.7431 | 0.6328 | 0.6835 |
| 02_BN1-129-Eb_comp | comp | 22.3 | 2.563 | 1.380 | 0.7107 | 0.7338 | 0.7220 | 0.6747 | 0.3636 | 0.4726 |
| 02_Jazz2-187-F#_comp | comp | 20.5 | 2.313 | 1.220 | 0.6043 | 0.6462 | 0.6245 | 0.5859 | 0.4461 | 0.5065 |
| 02_BN1-129-Eb_solo | solo | 22.3 | 2.570 | 1.400 | 0.4474 | 0.8947 | 0.5965 | 0.2836 | 0.3333 | 0.3065 |
| 02_Jazz2-187-F#_solo | solo | 20.5 | 2.447 | 1.400 | 0.5100 | 0.9273 | 0.6581 | 0.6049 | 0.8909 | 0.7206 |
| 03_BN1-129-Eb_comp | comp | 22.3 | 3.010 | 1.840 | 0.5345 | 0.5924 | 0.5619 | 0.5714 | 0.3057 | 0.3983 |
| 03_Jazz2-187-F#_comp | comp | 20.5 | 2.283 | 1.400 | 0.4673 | 0.4902 | 0.4785 | 0.4259 | 0.2255 | 0.2949 |
| 03_BN1-129-Eb_solo | solo | 22.3 | 3.923 | 2.560 | 0.6111 | 0.9483 | 0.7432 | 0.7424 | 0.8448 | 0.7903 |
| 03_Jazz2-187-F#_solo | solo | 20.5 | 3.191 | 1.940 | 0.5454 | 0.9167 | 0.6839 | 0.7419 | 0.6389 | 0.6866 |
| 04_BN1-129-Eb_comp | comp | 22.3 | 3.117 | 1.930 | 0.7568 | 0.6614 | 0.7059 | 0.8072 | 0.5276 | 0.6381 |
| 04_Jazz2-187-F#_comp | comp | 20.5 | 3.810 | 2.260 | 0.4872 | 0.4444 | 0.4648 | 0.4688 | 0.2632 | 0.3371 |
| 04_BN1-129-Eb_solo | solo | 22.3 | 3.188 | 1.710 | 0.5714 | 0.8571 | 0.6857 | 0.4667 | 0.5000 | 0.4828 |
| 04_Jazz2-187-F#_solo | solo | 20.5 | 2.464 | 1.450 | 0.6163 | 0.8030 | 0.6974 | 0.6571 | 0.6970 | 0.6765 |
| 05_BN1-129-Eb_comp | comp | 22.3 | 2.607 | 1.360 | 0.7540 | 0.6419 | 0.6934 | 0.7654 | 0.4189 | 0.5415 |
| 05_Jazz2-187-F#_comp | comp | 20.5 | 3.097 | 1.880 | 0.5368 | 0.4130 | 0.4668 | 0.6577 | 0.2955 | 0.4078 |
| 05_BN1-129-Eb_solo | solo | 22.3 | 2.659 | 1.550 | 0.7826 | 0.8182 | 0.8000 | 0.8947 | 0.7727 | 0.8293 |
| 05_Jazz2-187-F#_solo | solo | 20.5 | 2.527 | 1.520 | 0.5938 | 0.9344 | 0.7261 | 0.5094 | 0.4426 | 0.4737 |

## 5. IDMT-SMT-Drums v2 — 94 annotated MIX tracks

Metric: greedy one-to-one onset matching, 50 ms tolerance; closed/open/crash merged into hi-hat. Bootstrap 95% CI over files (1000 resamples, seed 20261218): micro [0.9587, 0.9767], macro [0.9560, 0.9765].

### 5.1 Family breakdown

| Family | Files | Kick P | Kick R | Kick F1 | Snare P | Snare R | Snare F1 | HH P | HH R | HH F1 | Micro F1 | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WaveDrum | 70 | 0.9790 | 1.0000 | 0.9894 | 0.9104 | 0.9912 | 0.9491 | 0.9791 | 0.9627 | 0.9709 | 0.9720 | 0.9698 |
| RealDrum | 13 | 0.9513 | 0.9966 | 0.9734 | 0.9590 | 0.9961 | 0.9772 | 0.9423 | 0.9986 | 0.9696 | 0.9720 | 0.9734 |
| TechnoDrum | 11 | 0.9927 | 0.9446 | 0.9681 | 0.8978 | 0.9665 | 0.9309 | 0.9363 | 0.9328 | 0.9345 | 0.9428 | 0.9445 |

### 5.2 Per-file results and timing

| File | Family | Audio (s) | Proc (s) | Ref K/S/H | Est K/S/H | Kick F1 | Snare F1 | HH F1 | Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RealDrum01_00_MIX | RealDrum | 17.68 | 0.6723 | 23/21/42 | 23/20/50 | 1.0000 | 0.9756 | 0.9130 |  |
| RealDrum01_01_MIX | RealDrum | 17.68 | 0.0150 | 20/13/45 | 20/13/46 | 1.0000 | 1.0000 | 0.9890 |  |
| RealDrum01_02_MIX | RealDrum | 17.55 | 0.0157 | 22/21/54 | 22/21/53 | 1.0000 | 1.0000 | 0.9907 |  |
| RealDrum01_03_MIX | RealDrum | 17.55 | 0.0140 | 23/18/46 | 23/19/48 | 1.0000 | 0.9730 | 0.9787 |  |
| RealDrum01_04_MIX | RealDrum | 16.31 | 0.0143 | 21/19/60 | 21/19/60 | 1.0000 | 1.0000 | 1.0000 |  |
| RealDrum01_05_MIX | RealDrum | 16.86 | 0.0165 | 19/20/65 | 25/20/65 | 0.8636 | 1.0000 | 1.0000 |  |
| RealDrum01_06_MIX | RealDrum | 17.99 | 0.0180 | 24/23/58 | 29/23/58 | 0.9057 | 1.0000 | 1.0000 |  |
| RealDrum01_07_MIX | RealDrum | 18.50 | 0.0178 | 25/23/68 | 25/23/68 | 1.0000 | 1.0000 | 1.0000 |  |
| RealDrum01_08_MIX | RealDrum | 18.74 | 0.0204 | 29/23/71 | 29/23/71 | 1.0000 | 1.0000 | 1.0000 |  |
| RealDrum01_09_MIX | RealDrum | 16.57 | 0.0179 | 28/20/59 | 28/20/59 | 1.0000 | 1.0000 | 1.0000 |  |
| RealDrum01_10_MIX | RealDrum | 21.25 | 0.0244 | 24/29/33 | 24/29/53 | 1.0000 | 1.0000 | 0.7674 |  |
| RealDrum01_11_MIX | RealDrum | 19.57 | 0.0222 | 18/14/50 | 19/19/53 | 0.9730 | 0.8485 | 0.9709 |  |
| RealDrum01_12_MIX | RealDrum | 20.97 | 0.0218 | 18/14/52 | 20/19/61 | 0.8947 | 0.8485 | 0.9204 |  |
| TechnoDrum01_00_MIX | TechnoDrum | 19.12 | 0.0210 | 26/14/93 | 26/14/93 | 1.0000 | 1.0000 | 1.0000 |  |
| TechnoDrum01_01_MIX | TechnoDrum | 16.94 | 0.0194 | 18/13/48 | 18/13/47 | 1.0000 | 1.0000 | 0.9895 |  |
| TechnoDrum01_02_MIX | TechnoDrum | 18.00 | 0.0180 | 19/14/48 | 19/14/46 | 1.0000 | 1.0000 | 0.9575 |  |
| TechnoDrum01_03_MIX | TechnoDrum | 18.00 | 0.0183 | 50/21/49 | 50/21/43 | 1.0000 | 1.0000 | 0.8261 |  |
| TechnoDrum01_04_MIX | TechnoDrum | 20.47 | 0.0219 | 23/16/56 | 23/16/47 | 1.0000 | 1.0000 | 0.9126 |  |
| TechnoDrum01_05_MIX | TechnoDrum | 16.42 | 0.0175 | 16/23/29 | 16/23/26 | 1.0000 | 1.0000 | 0.9455 |  |
| TechnoDrum01_06_MIX | TechnoDrum | 17.43 | 0.0174 | 51/53/51 | 53/57/51 | 0.9808 | 0.8364 | 0.8823 |  |
| TechnoDrum01_07_MIX | TechnoDrum | 19.14 | 0.0191 | 28/17/65 | 28/17/65 | 1.0000 | 1.0000 | 1.0000 |  |
| TechnoDrum01_08_MIX | TechnoDrum | 16.57 | 0.0133 | 23/15/56 | 23/15/56 | 1.0000 | 1.0000 | 1.0000 |  |
| TechnoDrum01_09_MIX | TechnoDrum | 16.57 | 0.0127 | 23/15/56 | 7/27/52 | 0.4667 | 0.7143 | 0.9630 |  |
| TechnoDrum02_00_MIX | TechnoDrum | 7.62 | 0.0081 | 12/8/0 | 12/8/23 | 1.0000 | 1.0000 | 0.0000 |  |
| WaveDrum01_00_MIX | WaveDrum | 21.38 | 0.0164 | 25/14/90 | 31/15/92 | 0.8929 | 0.9655 | 0.9890 |  |
| WaveDrum01_01_MIX | WaveDrum | 16.94 | 0.0131 | 18/13/90 | 21/13/90 | 0.9231 | 1.0000 | 1.0000 |  |
| WaveDrum01_02_MIX | WaveDrum | 18.35 | 0.0152 | 19/14/99 | 19/15/99 | 1.0000 | 0.9655 | 1.0000 |  |
| WaveDrum01_03_MIX | WaveDrum | 17.29 | 0.0143 | 51/20/44 | 53/21/39 | 0.9808 | 0.9756 | 0.9398 |  |
| WaveDrum01_04_MIX | WaveDrum | 17.65 | 0.0146 | 51/20/44 | 53/20/44 | 0.9808 | 1.0000 | 0.9773 |  |
| WaveDrum01_05_MIX | WaveDrum | 20.84 | 0.0165 | 26/22/85 | 26/22/88 | 1.0000 | 1.0000 | 0.9827 |  |
| WaveDrum01_06_MIX | WaveDrum | 19.14 | 0.0142 | 27/19/49 | 27/19/49 | 1.0000 | 1.0000 | 1.0000 |  |
| WaveDrum01_07_MIX | WaveDrum | 16.86 | 0.0127 | 22/15/40 | 22/15/40 | 1.0000 | 1.0000 | 1.0000 |  |
| WaveDrum01_08_MIX | WaveDrum | 20.57 | 0.0153 | 29/17/66 | 29/16/55 | 1.0000 | 0.9697 | 0.9091 |  |
| WaveDrum01_09_MIX | WaveDrum | 21.00 | 0.0175 | 30/29/98 | 33/32/78 | 0.9524 | 0.9508 | 0.8864 |  |
| WaveDrum02_01_MIX | WaveDrum | 17.07 | 0.0142 | 15/14/28 | 15/27/28 | 1.0000 | 0.6829 | 1.0000 |  |
| WaveDrum02_02_MIX | WaveDrum | 14.86 | 0.0129 | 12/12/24 | 12/23/24 | 1.0000 | 0.6857 | 1.0000 |  |
| WaveDrum02_03_MIX | WaveDrum | 13.38 | 0.0117 | 12/12/24 | 12/23/24 | 1.0000 | 0.6857 | 1.0000 |  |
| WaveDrum02_04_MIX | WaveDrum | 15.02 | 0.0129 | 21/20/51 | 21/21/50 | 1.0000 | 0.9756 | 0.9901 |  |
| WaveDrum02_05_MIX | WaveDrum | 16.35 | 0.0130 | 20/19/48 | 23/19/48 | 0.9302 | 1.0000 | 1.0000 |  |
| WaveDrum02_06_MIX | WaveDrum | 14.12 | 0.0120 | 20/19/48 | 20/22/44 | 1.0000 | 0.9268 | 0.9565 |  |
| WaveDrum02_07_MIX | WaveDrum | 15.02 | 0.0108 | 32/19/32 | 32/20/32 | 1.0000 | 0.9744 | 1.0000 |  |
| WaveDrum02_08_MIX | WaveDrum | 14.57 | 0.0120 | 28/17/29 | 29/17/29 | 0.9825 | 1.0000 | 1.0000 |  |
| WaveDrum02_09_MIX | WaveDrum | 13.38 | 0.0121 | 29/17/28 | 29/17/29 | 1.0000 | 1.0000 | 0.9825 |  |
| WaveDrum02_10_MIX | WaveDrum | 14.12 | 0.0111 | 10/10/37 | 10/10/34 | 1.0000 | 1.0000 | 0.9577 |  |
| WaveDrum02_11_MIX | WaveDrum | 14.12 | 0.0120 | 10/10/36 | 10/21/34 | 1.0000 | 0.6452 | 0.9429 |  |
| WaveDrum02_12_MIX | WaveDrum | 14.12 | 0.0122 | 10/10/36 | 10/30/20 | 1.0000 | 0.5000 | 0.6786 |  |
| WaveDrum02_13_MIX | WaveDrum | 12.92 | 0.0132 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_14_MIX | WaveDrum | 12.92 | 0.0111 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_15_MIX | WaveDrum | 12.92 | 0.0116 | 31/11/55 | 31/11/47 | 1.0000 | 1.0000 | 0.9020 |  |
| WaveDrum02_16_MIX | WaveDrum | 13.33 | 0.0129 | 31/17/36 | 31/18/37 | 1.0000 | 0.9714 | 0.9863 |  |
| WaveDrum02_17_MIX | WaveDrum | 13.33 | 0.0122 | 31/17/36 | 31/18/36 | 1.0000 | 0.9714 | 1.0000 |  |
| WaveDrum02_18_MIX | WaveDrum | 13.33 | 0.0120 | 31/17/36 | 31/18/27 | 1.0000 | 0.9714 | 0.6984 |  |
| WaveDrum02_19_MIX | WaveDrum | 14.34 | 0.0119 | 12/12/23 | 12/12/24 | 1.0000 | 1.0000 | 0.9787 |  |
| WaveDrum02_20_MIX | WaveDrum | 15.60 | 0.0142 | 12/12/23 | 12/12/24 | 1.0000 | 1.0000 | 0.9787 |  |
| WaveDrum02_21_MIX | WaveDrum | 14.12 | 0.0114 | 12/12/23 | 12/12/24 | 1.0000 | 1.0000 | 0.9787 |  |
| WaveDrum02_22_MIX | WaveDrum | 13.65 | 0.0129 | 17/17/42 | 18/17/41 | 0.9714 | 1.0000 | 0.9879 |  |
| WaveDrum02_23_MIX | WaveDrum | 16.35 | 0.0141 | 20/19/47 | 23/19/48 | 0.9302 | 1.0000 | 0.9895 |  |
| WaveDrum02_24_MIX | WaveDrum | 14.86 | 0.0139 | 20/19/47 | 20/19/50 | 1.0000 | 1.0000 | 0.9691 |  |
| WaveDrum02_25_MIX | WaveDrum | 15.02 | 0.0137 | 32/19/32 | 32/20/31 | 1.0000 | 0.9744 | 0.9841 |  |
| WaveDrum02_26_MIX | WaveDrum | 14.57 | 0.0123 | 28/17/29 | 29/17/29 | 0.9825 | 1.0000 | 1.0000 |  |
| WaveDrum02_27_MIX | WaveDrum | 14.12 | 0.0115 | 28/17/29 | 29/17/29 | 0.9825 | 1.0000 | 1.0000 |  |
| WaveDrum02_28_MIX | WaveDrum | 13.38 | 0.0117 | 10/10/36 | 10/10/34 | 1.0000 | 1.0000 | 0.9429 |  |
| WaveDrum02_29_MIX | WaveDrum | 14.86 | 0.0130 | 10/10/36 | 10/13/36 | 1.0000 | 0.8696 | 0.9722 |  |
| WaveDrum02_30_MIX | WaveDrum | 14.12 | 0.0118 | 10/10/36 | 10/10/36 | 1.0000 | 1.0000 | 0.9722 |  |
| WaveDrum02_31_MIX | WaveDrum | 12.92 | 0.0122 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_32_MIX | WaveDrum | 12.92 | 0.0122 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_33_MIX | WaveDrum | 12.92 | 0.0118 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_34_MIX | WaveDrum | 12.00 | 0.0119 | 31/17/36 | 31/18/36 | 1.0000 | 0.9714 | 1.0000 |  |
| WaveDrum02_35_MIX | WaveDrum | 12.00 | 0.0103 | 31/17/36 | 31/18/36 | 1.0000 | 0.9714 | 1.0000 |  |
| WaveDrum02_36_MIX | WaveDrum | 12.00 | 0.0105 | 31/18/35 | 31/18/36 | 1.0000 | 1.0000 | 0.9859 |  |
| WaveDrum02_37_MIX | WaveDrum | 15.02 | 0.0136 | 12/12/23 | 12/19/24 | 1.0000 | 0.7742 | 0.9787 |  |
| WaveDrum02_38_MIX | WaveDrum | 14.12 | 0.0112 | 12/12/23 | 12/12/24 | 1.0000 | 1.0000 | 0.9787 |  |
| WaveDrum02_39_MIX | WaveDrum | 15.60 | 0.0124 | 12/12/23 | 17/12/24 | 0.8276 | 1.0000 | 0.9787 |  |
| WaveDrum02_40_MIX | WaveDrum | 16.38 | 0.0138 | 20/19/49 | 21/19/47 | 0.9756 | 1.0000 | 0.9792 |  |
| WaveDrum02_41_MIX | WaveDrum | 14.86 | 0.0118 | 20/19/47 | 20/19/49 | 1.0000 | 1.0000 | 0.9583 |  |
| WaveDrum02_42_MIX | WaveDrum | 17.09 | 0.0145 | 20/19/47 | 20/19/45 | 1.0000 | 1.0000 | 0.9565 |  |
| WaveDrum02_43_MIX | WaveDrum | 14.12 | 0.0114 | 21/12/20 | 21/12/21 | 1.0000 | 1.0000 | 0.9756 |  |
| WaveDrum02_44_MIX | WaveDrum | 14.12 | 0.0121 | 29/17/28 | 29/17/29 | 1.0000 | 1.0000 | 0.9825 |  |
| WaveDrum02_45_MIX | WaveDrum | 14.57 | 0.0119 | 28/17/29 | 29/17/29 | 0.9825 | 1.0000 | 1.0000 |  |
| WaveDrum02_46_MIX | WaveDrum | 15.60 | 0.0121 | 10/10/36 | 10/12/36 | 1.0000 | 0.9091 | 0.9722 |  |
| WaveDrum02_47_MIX | WaveDrum | 13.38 | 0.0101 | 10/10/37 | 10/10/34 | 1.0000 | 1.0000 | 0.9577 |  |
| WaveDrum02_48_MIX | WaveDrum | 14.86 | 0.0121 | 10/10/36 | 10/10/36 | 1.0000 | 1.0000 | 0.9722 |  |
| WaveDrum02_49_MIX | WaveDrum | 12.92 | 0.0100 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_50_MIX | WaveDrum | 12.92 | 0.0110 | 31/11/56 | 31/11/55 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_51_MIX | WaveDrum | 12.92 | 0.0117 | 31/11/55 | 31/11/56 | 1.0000 | 1.0000 | 0.9910 |  |
| WaveDrum02_52_MIX | WaveDrum | 13.33 | 0.0109 | 31/17/36 | 32/18/36 | 0.9841 | 0.9714 | 1.0000 |  |
| WaveDrum02_53_MIX | WaveDrum | 13.33 | 0.0117 | 31/18/35 | 31/18/36 | 1.0000 | 1.0000 | 0.9859 |  |
| WaveDrum02_54_MIX | WaveDrum | 13.33 | 0.0113 | 31/17/36 | 31/18/36 | 1.0000 | 0.9714 | 1.0000 |  |
| WaveDrum02_55_MIX | WaveDrum | 8.00 | 0.0088 | 13/10/34 | 13/11/33 | 1.0000 | 0.9524 | 0.9552 |  |
| WaveDrum02_56_MIX | WaveDrum | 8.00 | 0.0075 | 13/10/26 | 13/10/31 | 1.0000 | 1.0000 | 0.9123 |  |
| WaveDrum02_57_MIX | WaveDrum | 9.60 | 0.0103 | 18/14/28 | 18/14/32 | 1.0000 | 1.0000 | 0.9333 |  |
| WaveDrum02_58_MIX | WaveDrum | 9.60 | 0.0089 | 18/14/28 | 18/16/31 | 1.0000 | 0.9333 | 0.9492 |  |
| WaveDrum02_59_MIX | WaveDrum | 9.60 | 0.0097 | 18/9/56 | 18/2/56 | 1.0000 | 0.3636 | 1.0000 |  |
| WaveDrum02_60_MIX | WaveDrum | 9.60 | 0.0097 | 18/9/59 | 18/8/59 | 1.0000 | 0.9412 | 0.9661 |  |

## 6. Export files

| File | Contents |
| --- | --- |
| `results/tables/musdb18hq_per_track.csv` | 50 MUSDB tracks: timings, SDR/SIR/SAR/ISR/SI-SDR per stem |
| `results/tables/slakh2100_per_track.csv` | 12 Slakh tracks: timings, lane P/R/F1, frame/onset+offset, drum lanes |
| `results/tables/slakh2100_per_lane.csv` | Slakh overall per-lane metrics |
| `results/tables/slakh2100_by_drum_lane.csv` | Slakh pooled drum 5-lane metrics |
| `results/tables/guitarset_per_clip.csv` | 24 GuitarSet clips: raw/final P/R/F1/TP/FP/FN and timings |
| `results/tables/guitarset_by_style.csv` | GuitarSet comp/solo pooled metrics |
| `results/tables/idmt_drums_per_file.csv` | 94 IDMT MIX files: timings, counts, per-class P/R/F1/TP/FP/FN |
| `results/tables/idmt_drums_by_family.csv` | IDMT WaveDrum/RealDrum/TechnoDrum metrics |
| `results/tables/README.md` | Column dictionaries for all CSV files |
