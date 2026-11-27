# Vocal separation benchmark (2026-11-27)

This note records why `mel_band_roformer` is the new high-quality 2-stem
backend for `/v1/audio/music/stems`, while `htdemucs_6s` remains the
instrument-stem backend and `htdemucs_ft` remains the lightweight fallback.

Hardware: DGX Spark GB10, CUDA, `torch 2.14.1+cu130`.
Test material:

- `cdb74bb4867c` — first 120 s of Queen, "Bohemian Rhapsody" (dense vocal
  harmonies; reference lyrics from LRCLIB).
- `a14efbef6910` — 30 s instrumental, used as a "vocal stem should be silent"
  bleed test.
- `c4f5fc9cc530` — full 343.6 s Bohemian, long-audio check.

The scoring is a proxy, not a formal SDR benchmark: there is no ground-truth
multitrack for these uploads. WER is measured with faster-whisper `small`
(CPU int8) against the known LRCLIB lyrics; lower is better. Bleed is the
vocal-stem RMS relative to the instrumental input; lower is better.

## Results

### 120 s vocal song (WER, lower is better)

| Method | WER | Notes |
| --- | ---: | --- |
| original mix | 0.075 | baseline |
| `htdemucs_ft` | 0.075 | fast Demucs baseline |
| `htdemucs_6s` (vocals) | 0.108 | 6-stem model, weaker vocal |
| BS-RoFormer ep317 | 0.100 | 50 s separation, slower |
| Mel-Band RoFormer (becruily FT) | 0.067 | best bleed |
| **Mel-Band RoFormer (Kim, MIT)** | **0.050** | **chosen** |
| Inworld Voice Isolator v1 | 0.283 | speech denoiser, not music |

### 30 s instrumental bleed (vocal-stem RMS relative to input, lower is better)

| Method | Relative RMS | Peak |
| --- | ---: | ---: |
| `htdemucs_ft` | -57.8 dB | -67.9 dBFS |
| `htdemucs_6s` | -53.4 dB | -51.8 dBFS |
| BS-RoFormer ep317 | -60.5 dB | -55.8 dBFS |
| Mel-Band RoFormer (becruily FT) | **-70.7 dB** | -75.5 dBFS |
| Mel-Band RoFormer (Kim, MIT) | -59.9 dB | -54.0 dBFS |
| Inworld Voice Isolator v1 | -43.6 dB | -41.0 dBFS |

Bleed is material-dependent: on the separate 60 s instrumental
`5d5c35abdd63`, Mel-Band (Kim) measured -52.9 dB vs Demucs `htdemucs_ft`
-56.9 dB. Both are low; do not claim Mel-Band is uniformly cleaner on every
instrumental.

### Speed and format

| Method | 30 s | 120 s | 343.6 s | Output |
| --- | ---: | ---: | ---: | --- |
| `htdemucs_ft` | 6.2 s | 14.3 s | — | stereo 44.1 kHz |
| `htdemucs_6s` | 2.36 s | 5.9 s | 15.28 s | stereo 44.1 kHz (6 stems) |
| BS-RoFormer ep317 | 11 s | 50 s | — | stereo 44.1 kHz |
| Mel-Band RoFormer (becruily FT) | 3 s | 12 s | — | stereo 44.1 kHz |
| **Mel-Band RoFormer (Kim, MIT)** | **3.85 s** | **7.72 s** | **20.34 s** | **stereo 44.1 kHz** |
| Inworld Voice Isolator v1 | 11 s | 39 s | — | **mono 48 kHz** |

The API numbers include ffmpeg decode, model load and file moves; direct
CLI runs are slightly faster. The 343.6 s Mel-Band run produced two 58 MB
PCM_16 stems.

## Decision

Use **Mel-Band RoFormer, Kimberley Jensen checkpoint (MIT)** as
`model=mel_band_roformer`:

- best 120 s lyric intelligibility (0.050 WER);
- low vocal bleed on the 30 s test (and within a few dB of Demucs on the
  60 s instrumental);
- 6.5x faster than BS-RoFormer ep317 and 5x faster than Voice Isolator;
- MIT-licensed weights, unlike the BS-RoFormer and becruily fine-tunes;
- preserves stereo 44.1 kHz, so it drops into the existing stem contract.

The `becruily` Mel-Band fine-tune had better bleed (-70.7 dB) but its Hugging
Face repository does not declare a license, so it is not shipped. If the
license is clarified, it can be added as an optional
`mel_band_roformer_bleedless` model.

BS-RoFormer ep317 was slower and slightly worse on WER in this test. Inworld
Voice Isolator v1 is a speech denoiser: it removed most singing and is not a
music stem model. Demucs remains the fallback and the only 6-stem option.

## Reproduce

```bash
# one-time model provisioning (871 MB checkpoint + 944 B config)
bash scripts/fetch_roformer_models.sh

# API
curl -s -X POST -F "session=cdb74bb4867c" \
  -F "model=mel_band_roformer" \
  http://127.0.0.1:8000/v1/audio/music/stems
curl -s "http://127.0.0.1:8000/v1/audio/music/stems/cdb74bb4867c?model=mel_band_roformer"

# CLI
python tools/music/separate_roformer.py song.mp3 -o out_dir \
  -n mel_band_roformer --force
```

Caveats: this is one song plus one instrumental, and WER favors intelligible
lead vocals rather than "pleasant" mixing. Before locking the model, listen
to the returned stems on several genres (rap, dense harmonies, live, lo-fi).
The 6-stem instrument lanes still come from `htdemucs_6s`; do not mix stems
from different models without checking phase and level.
