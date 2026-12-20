<div align="center">
  <p align="center">

  <picture>
    <img alt="Velox Voice" src="assets/veloxvoice.svg" width="50%">
  </p>

  <h3>🎙️ Velox Voice :  Frontier Cross Platforms (Hopper / DGX Spark / MacStudio) Paged Voice Inference Engine with JIT Kernels</h3>
  <a href="#cite-us">📝 Papers</a> | <a href="#QuickStart">🚀 Quick Start</a> | <a href="#support-dits">🎯 Supported Velox Voice JIT Kernels</a> | <a href="#dev-guide">📚 Dev Guide </a> | <a href="https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/discussions">📈  Discussion </a> | <a href="#Highlight">📝 Highlight </a></strong>
  <p></p>

</div>

This repository is porting our "Flash Float JIT Kernels" into audio tasks. Besides practical conformer (see below) with JIT kerenls, we are also supporting frontier AR models with JIT kernels from frontier audio lab.

<h2 id="highlight"> Highlight </h2>

- Sep 10 2026, [🔥 Transcribing 1-hour candonese audio within few seconds on DGX Spark , RTF 0.001 (x1000 acceleration) 🚀 with almost good Condonese Recoginition 🎯!](#Transcribing-1-hrs-audio-in-seconds-on-dgx-spark)

- Oct 16 2026, [📣 update rescore algorithm, prefix beam serach is 3999x faster 💥](https://github.com/yiakwy-xpu-ml-framework-team/velox-voice/pull/13), with 13.2% Corpus CER for AISHELL-4 and updated [accuracy coverage](https://github.com/yiakwy-xpu-ml-framework-team/velox-voice/blob/main/benchmark/accuracy/asr/accuracy.md)

- Nov 27 2026, [🎹 land our new ASR, i.e. Audio Symbol Recognition with CUDA backend; RTF 0.01 achieved in DGX Spark for 1600 steps, RTF 0.001 in Hopper](https://github.com/yiakwy-xpu-ml-framework-team/velox-voice/pull/21)

<h2 id="Transcribing-1-hrs-audio-in-seconds-on-dgx-spark">🔥 Transcribing 1-hour audio in seconds on DGX Spark</h2>

**Transcribing 1-hour audio into few seconds**

<div align="center">
  <video src="https://github.com/user-attachments/assets/fd26e9dc-9830-4d6a-a243-0d17ae425254" width="60%"> </video>
</div>

**Live (WebRTC) Transcribing instantly**

<div align="center">
  <video src="https://github.com/user-attachments/assets/31c056a7-1d24-49e4-bf59-a439004f4b20" width="60%"> </video>
</div>

Prior VeloxVoice, transcribing long audio with wenet alike model (Conformer encoder + CTC) suffers from extremely computation imbalance.

Take the [power mel log](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/33) for example, the task typically involves a matrix of shape **[T, M]**, where **M** is **80** and depends on the audio sampling rate, while **T** represents the number of frames and depends on the duration of the audio. As a result, for a long audio inputs, traditional torch GEMM does not handle this computation characteristics efficiently.

We identified the issue and proposed solutions with fused JIT kernel operations to address that bottlenect.

In DGX Spark, our latest results show that we can achive an RTF **0.0015** for 1-hour audio, while on Hopper platform, an RTF **0.0003** is achieved.

This restul fundamental changed the streaming logics of previous audio tasks, where **velox voice** is good for.


| workload                    | GPU              | wall       | RTF        |
|-----------------------------|------------------|------------|------------|
| baseline (torchscript lane) | dgx spark (GB10) |   3.52 s   | 0.0353     |
| 99.6 s audio                | dgx spark (GB10) | **99 ms**  | **0.0010** |
| multi worker, 1-h audio     | dgx spark (GB10) |   5.3  s   | **0.0015** |
| multi worker, 1-h audio     | Hopper superPod  | **997 ms** | **0.0003** |


<h2 id="new-asr">🎹 New ASR : Audio Symbol Recognition</h2>

**New ASR for Music notes in multiple tracks**

#### Snaphost
<div align="center">
   <img alt="Velox Voice" src="https://github.com/user-attachments/assets/54a7868a-5fe7-42a3-85b8-824c94f6c8f8" width="60%">
</div>


#### w/o vocals transcribing

<div align="center">
  <video src="https://github.com/user-attachments/assets/7420efed-cea4-443d-beef-c67b17f70dde
" width="100%"> </video>
</div>

#### w/ vocals transcribing

<div align="center">
  <video src="https://github.com/user-attachments/assets/f1c94a00-bba0-4f78-8e4b-ef8c7dd1e50b" width="100%"> </video>
</div>

Traditional ASR transcribe audio with vocals merely into text. For a piece of melody with vocals, the text can be lyrics, music notes and they can span in different tracks as their pitches vary.

Introducing the new ASR, we can transcribe music into notes of left hand piano, right hand side piano and underlying bass in **few seconds**. Some optimization we have explored :

- built on sheetsage (ss) v2 models, besides reuse the conformer kernels we developed few days ago 
- we extensively explore sub-megakernel pattern within decoding add K1/K2/K3 splittable piecewise graph acceleration under PDL : 

> in cuda remapping of threads happen essentially in the stage of  kernel launch, a distributed layout
for one kernel does not mean it is suitable for another since they require distinct computing pattners. 

This finally a low latency decoding for **1600** decoding steps in a music of 5 or 7 minutes length.

With pitch mathing algorithm and SheetSage2, we canseparating vocles from instruments, and capture both the lyrics and notes on multiple tracks definitely.

For more advantage usage, see our free software **VeloxForge** for personal users, powered and hosted by our proprietory computing agent and platforms.

## Overview

One python frontend, two module backends : PyTorch torch modules on
NVIDIA GB10/H800, MLX modules on Apple M3.

No/Less CPU : Every stage of the streaming chunk loop stays on the accelerator and is driven by custom JIT kernels.

| Platform                      | Python frontend | Kernel path                                    | Chunk execution                       |
|-------------------------------|-----------------|------------------------------------------------|---------------------------------------|
| H800 (Hopper, sm_90a)         | torch modules   | CUDA `csrc/` FP8 scaled WASP wgmma             | eager / piecewise / fused CUDA graphs |
| DGX-Spark (GB10, sm_121a)     | torch modules   | CUDA `csrc/dgx/` NVFP4 WASP / multi stage mma  | eager / piecewise / fused CUDA graphs |
| Mac Studio (M5/M3 Ultra/Mini) | mlx modules     | Metal (`mx.fast.metal_kernel`)                 | mx.compile segments + `async_eval`    |

#### Hardware Requirements

- Hopper SuperPod : CUDA 12.8/13.0, driver > 580 (compatible for CUDA13)
- DGX Spark : CUDA 13.0
- M5/M3 Ultra : mlx-lm, mlx latest, details will be updated soon.
- Torch 2.10
- Triton (3.7+)

## How do we transcribe audio ?

Follow the gold standard GPU fbank from Kaldi, we implemented GPU JIT kernels such as `power_mel_log`, `CMVN`, `pwlin` (conv1), `fused layer norm` and so on so forth on DGX spark.

Before sending audio chunk to Went Conformer on GPU, we unified continous (fbank) Tokenizer with the discret one through compaction via codebook for AR models.

CTC greedy decode also plays an important role in achieving peak performance. Traditional implementation freqeuntly transfer tokens in and out from GPU to remove duplicates, and we maximize the duration of the data on GPU and use piecewise graph capture to acclerate computation.

#### Usage:

**Transcribe API (full-context)**

```python
from veloxvoice import Velox

vx = Velox.load("/path/to/model-dir")   # giant: final.zip / asr_model.pt / units.txt / train.yaml hosted by HF, e.g. : data/models/asr_model in our usage case

# Old API
# session = vx.new_session()
# session.accept(pcm_chunk)              # streaming of raw PCM
# print(session.text())                  # real lyrics (LLM text matched by WER/Torchscript ref)

# New API
result = vx.transcribe_pcm(pcm_16k)    # mono float32 PCM, [-1, 1]

print(result.text)
print(result.rtf)

# For chunked uploads, keep pooling enough audio before invoking the encoder.
for partial in vx.transcribe_pcm_iter(pcm_chunks, pool_seconds=20):
    print(partial.text)
```

`Velox.load` loads `WenetConformerASR`, enables the fused JIT path by default,
and exposes only the public API lane. It does not return the model object as the
normal application-facing API.

**CLI transcription**

```bash
# Full-context transcription
python examples/transcribe.py     --model-dir data/models/asr_model   --audio speaker_test/meeting-test.wav

# Streaming pooled partials
python examples/transcribe.py     --model-dir data/models/asr_model   --audio speaker_test/meeting-test.wav   --stream --pool-seconds 20

# API timing harness
python tools/bench_velox_api.py   --model-dir data/models/asr_model   --audio speaker_test/meeting-test.wav   --iters 5
```

**Using ASR Model for short audio**

```bash
ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/" && pwd  )"

audio=$ROOT/speaker_test/meeting-test.wav
model=$ROOT/data/models/asr_model

python $ROOT/tools/bench_wenet.py \
         --model-dir $model --audio $audio --use-jit
```

**Using ASR Model for long (1-hour) audio**

```bash

ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/" && pwd  )"

# WENET_INPROC_MAX_CALLS:
#   9999/unset : encode per-spans in-process (multi-threaded CUDA-stream
#                 pipeline; frontend runs once, no subprocess spawn cost)
#   3          : fresh subprocess workers for spans>3 calls
export WENET_INPROC_MAX_CALLS=9999

# WENET_PAR_WORKERS (subprocess path only; the threaded in-proc path ignores it):
#   serial : one worker processes ALL span groups sequentially (default;
#             workers share one GPU, so parallel CUDA contexts only contend)
#   <N>    : run N span-groups concurrently (helps only if workers are
#             CPU/IO-bound, not GPU-bound)
# export WENET_PAR_WORKERS=serial


audio=$ROOT/speaker_test/meeting-test.wav
model=$ROOT/data/models/asr_model

python $ROOT/tools/bench_wenet_multi_worker.py \
         --iters 3 \
         --model-dir $model --audio $audio --use-jit --fp16
```

**SGLang-Omni-compatible ASR server**

```bash
python -m veloxvoice.server \
  --model-dir data/models/asr_model \
  --host 0.0.0.0 --port 8000
```

Third-party clients can discover the service at:

- `GET /docs` — Swagger UI
- `GET /openapi.json` — machine-readable schema
- `GET /api` — compact route and quickstart index
- `GET /client` — optional browser test client
- `GET /` — redirect to `/docs`

Routes:

| route | purpose |
|---|---|
| `GET /health` | SGLang-Omni readiness probe |
| `GET /v1/models` | model discovery |
| `GET /sitemap.xml` | XML sitemap |
| `POST /v1/audio/transcriptions` | multipart transcription, including `stream=true` SSE |
| `POST /v1/audio/uploads` | upload-only staging; returns an `audio_id` for deferred transcription |
| `POST /v1/audio/translations` | explicit HTTP 400 (translation is unsupported) |
| `WS   /v1/audio/ws` | chunked streaming and pooled partials |

Example:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F 'model=asr_model' \
  -F 'language=en' \
  -F 'response_format=json' \
  -F 'file=@audio.mp3'
```

Streaming example:

```bash
curl -N -X POST http://localhost:8000/v1/audio/transcriptions \
  -F 'file=@audio.mp3' \
  -F 'response_format=json' \
  -F 'stream=true'
```

## Feature set

**Kernels** (`veloxvoice/kernels/`):

- csrc/:
  - `velox_power_mel_log` : extremely unbalanced GEMM in long duration audio task
  - `velox_layernorm`, `velox_silu_glu`, `velox_depthwise_causal_conv1d` : opt w/ NoC
  - `velox_chunk_rel_pos_attn` : masked rel-pos multi-head attention (opt WIP)
  - `velox_fused_qkv` : small-m fused GEMV
  - `velox_prefix_beam_search` : to our best knowledge, the first gpu parallel implementation of ctc prefix beam search accelerated by our Multi Chunks (blocks) Parallel beams w/ NoC
  - `flash-float-jit-kernel` libs
    - `distRadixTopK` : ctc produce [T, 14128] logits, our exact match topk is good at dealing long seqeunces
- csrc/dgx/ (DGX-Spark sm_121a):
  - **WASP 1p2c packed nvfp4/mxfp4 GEMM** with NoC and warp level m16n8k64
    `mma.sync.aligned.kind::mxf4nvf4.block_scale` with e8m0 scales.
- triton3_7/: gluon references for the same ops.
- csrc/mlx/: Metal urban suite:
  - `depthwise-causal-conv1d`, `silu_glu`, `power_mel_log` : metal kernel support
  - **sub-1bit streamk GEMM** multi stage XOR matrix-multiply acculation (mma)
  - **stream GEMM** multi stage metal simdgroup mma
  - layernorm
  - chunk_rel_pos_attn

Also see report from [flash-float-jit-kernel](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/33).

**Graphs**: eager / piecewise CUDA graph / MLX metal-graph

**Tokenizer**: TextTokenizer (asr_model/units.txt mapping for CTC), VoiceTokenizer
(continuous + FSQ-discrete per chunk).

## Performance of common test

Instead of the proprietory 1-hour Candonese audio, we also try the common availabel mp3 file in English.

#### DGX Spark (GB10, sm_121a) on Sep 10 2026 — LibriVox 12 min

Same workload and command as the Hopper table above

> `tools/bench_wenet.py --audio /tmp/librivox.mp3 --use-jit`

with bf16 frontend, and JIT kernels: fused power-mel-log + layernorm + silu_glu; long audio segmented into 6
spans at the pos_pe window:

| Metric                                        | Value                                 |
|-----------------------------------------------|---------------------------------------|
| ffmpeg decode + resample (mp3 → 16 kHz mono)  | 723.62 s, 6 segments                  |
| verify: JIT-ON ≡ JIT-OFF                      | tokens_same=True, max\|Δenc\|=0.00000 |
| encoder wall (6 segments)                     | 1614.71 ms → encoder RTF **0.0022**   |
| CTC logp + greedy decode                      | 113.0 ms                              |
| end-to-end wall (decode+frontend+encode+CTC)  | 3218.09 ms → **total RTF 0.0044**     |

#### Hopper (NVIDIA H800, sm_90a, CUDA 12.8, torch 2.10.0+cu128) on Sep 10 2026 — LibriVox 12 min

Same workload and command as the DGX Spark table above :

| Metric                                        | Value                              |
|-----------------------------------------------|------------------------------------|
| ffmpeg decode + resample (mp3 → 16 kHz mono)  | 723.62 s, 6 segments               |
| verify: JIT-ON ≡ JIT-OFF                      | tokens_same=True, max\|Δenc\|=0.00000 |
| encoder wall (6 segments)                     | 309.52 ms → encoder RTF **0.0004** |
| CTC logp + greedy decode                      | 5.7 ms                             |
| end-to-end wall (decode+frontend+encode+CTC)  | 1574.89 ms → **total RTF 0.0022**  |

**Cross-platform:**

H800 is ~5.2× faster on the encoder (0.0004 vs 0.0022 RTF), ~2× faster end-to-end (0.0022 vs 0.0044 RTF).

Both platforms produce identical tokens (n=548) in this test.

## Install

Device-agnostic deps live in `requirements/common.txt`; the accelerator stack
is per-device and referenced with `-r`:

```bash
pip install -r requirements/requirements-cuda.txt   # DGX Spark / H800 (torch cu130 wheels)
pip install -r requirements/server.txt              # FastAPI/WebSocket server (also needs ffmpeg)
pip install -r requirements/vocal-separation.txt    # optional/default Studio stems + Demucs

# NOTE (yiakwy) : pending to update
pip install -r requirements/requirements-mlx.txt    # Apple Silicon
```

### Music model weights

All music-lane weights default to `data/model/music/` (gitignored; override
with `VELOX_MUSIC_MODEL_ROOT`). See
[data/model/music/README.md](data/model/music/README.md) for the manifest:
download sources (SheetSage2, MERT-v2-FullSong, Demucs, Mel-Band RoFormer,
ByteDance piano) and how the self-trained drum TCN (`drum_onset_tcn.pt`) was
trained with `tools/music/train_drum_tcn.py`. The drum TCN inference wrapper
(`tools/music/drum_model.py`) is a reference eager backend pending promotion to
the optimized multi-backend model tree; see
`.opencode/skills/veloxvoice-music/references/model-placement.md`.

```bash
python scripts/check_music_models.py          # check + auto-download core weights
python scripts/check_music_models.py --all    # also optional backends
VENV_PY=/path/to/venv/bin/python bash scripts/run_music_server.sh  # runs check before start
```

## Accuracy (WER/CER, 100 samples per set — tools/bench_accuracy.py)

| dataset (50 samples)                 | WER%  | CER%  | cpWER% (oracle spk) |
|--------------------------------------|-------|-------|---------------------|
| AMI IHM (English, headset)           | 36.20 | 30.37 | 24.59 |
| AMI SDM (English, far single mic)    | 68.94 | 59.62 | 42.08 |
| AISHELL-4 (Mandarin meetings)        | 28.67 | 28.67 | 25.01 |
| AliMeeting (Mandarin far-field, 8k)  | 16.45 | 16.45 | 12.70 |
| Cantonese (cantonese_daily)          | 23.26 | 23.26 | 23.26 |

<picture>
  <img alt="velox-voice-conformer-accuracy" src="benchmark/accuracy/asr/accuracy_benchmark.png">
</picture>

We follow the [VibeVoice](https://github.com/microsoft/VibeVoice) project to produce the benchmark.

English sets are out-of-domain for this WenETSpeech-trained model; cpWER with
oracle (perfect) speaker attribution recovers most of the gap on the meeting set.

TF32 `mma.sync` **truncates** (RZ) unconverted fp32 operands, which may be attributed to
the mis-recognition (see tests/kernels/test_power_mel_log.py).

## Citation

If you use this codebase, or otherwise find our work valuable, please cite VeloxVoice:

```bibtex
@misc{VeloxVoice,
  title   = {Velox Voice : Frontier Cross Platforms Paged Voice Inference Engine with JIT Kernels},
  author  = {LEI WANG, Bei Liu, Yi Peng, Ruibing Yuan , Hao Gu, Sirui Han, Qifeng Chen, Wei Xue, Yike Guo},
  year    = {2026},
  url     = {https://github.com/yiakwy-xpu-ml-framework-team/velox-voice}
}
