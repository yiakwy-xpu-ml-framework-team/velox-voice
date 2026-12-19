#!/usr/bin/env bash
# Run the VeloxVoice VeloxStudio benchmark suite (after prepare_data.sh).
# Slakh2100 / GuitarSet call the running music server on :8000; run them
# sequentially (do not run heavy GPU jobs alongside SheetSage2).
#
# Environment template (fill in your own paths):
#   PYTHON=/path/to/venv/bin/python             # venv built from requirements/
#   MUSIC_MODEL_DIR=/path/to/SheetSage2         # for starting the server if needed
#   BASE_MODEL_DIR=/path/to/MERT-v2-FullSong
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
cd "$HERE/../.."

echo "== IDMT-SMT-Drums =="
"$PY" -u benchmark/studio/eval_idmt_drums.py

echo "== Slakh2100 (12-track subset, Studio API) =="
"$PY" -u benchmark/studio/eval_slakh.py

echo "== GuitarSet (24-clip subset, Studio API) =="
"$PY" -u benchmark/studio/eval_guitarset.py
# If SheetSage2 hits its CUDA assert after many requests, restart the server
# and resume with:
#   "$PY" -u benchmark/studio/eval_guitarset.py --resume

echo "== MUSDB18-HQ (50-track official test split) =="
# Production 4-stem backend: fusion_4stem = Mel-Band RoFormer (MIT) vocal /
# instrumental split -> htdemucs 4-stem on the instrumental (vocals from
# RoFormer).  Process-cached models; ~10-11x realtime on GB10, ~9.8 dB SDR.
# Phase 1: GPU separation only (record wall time, no CPU BSSEval contention).
# Phase 2: CPU BSSEval with 6 single-threaded workers (BLAS threading disabled
# per worker avoids oversubscription; large malloc threshold avoids aarch64
# mmap/munmap TLB-shootdown storms in museval's per-window fftconvolve; ~30-45
# s/track wall, ~5 min for 50 tracks).
"$PY" -u benchmark/studio/eval_musdb.py --separator fusion_4stem \
  --eval-sr 22050 --separation-only
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=1073741824 \
  MALLOC_TRIM_THRESHOLD_=-1 \
  "$PY" -u benchmark/studio/eval_musdb.py --separator fusion_4stem \
  --workers 6 --eval-sr 22050 --reuse-refs --eval-only
# To reproduce the previous 6-stem baseline instead:
#   "$PY" benchmark/studio/eval_musdb.py --separator htdemucs_6s --eval-sr 22050 --separation-only

echo "== Summary + regression gate =="
"$PY" benchmark/studio/summarize.py
"$PY" benchmark/studio/regression_gate.py

echo "Results written to benchmark/studio/results/"
