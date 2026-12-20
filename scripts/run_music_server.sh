#!/usr/bin/env bash
# run_music_server.sh — launch VeloxVoice with the SheetSage2 music lane.
#
# All music weights default to <repo>/data/model/music (override the root with
# VELOX_MUSIC_MODEL_ROOT).  Before starting, scripts/check_music_models.py
# verifies the required weights and auto-downloads missing downloadable ones
# (SheetSage2, MERT-v2-FullSong, Demucs htdemucs_6s).  See
# data/model/music/README.md for the full manifest and optional backends.
#
# Environment template (all optional; fill in your own paths to override):
#   VENV_PY=/path/to/venv/bin/python            # venv built from requirements/
#   MUSIC_MODEL_DIR=/path/to/SheetSage2         # default $ROOT/data/model/music/SheetSage2
#   BASE_MODEL_DIR=/path/to/MERT-v2-FullSong    # default $ROOT/data/model/music/MERT-v2-FullSong
#   MODEL_DIR=/path/to/asr_checkpoint           # optional; enables WeNet ASR
#   VELOX_DEMUCS_MODEL=htdemucs_6s              # default htdemucs_6s (VeloxStudio 6-stem)
#   VELOX_MUSIC_OUTPUT_DIR=/path/to/sessions    # default $ROOT/output/music_sessions
#   VELOX_SKIP_MODEL_CHECK=1                    # optional; skip pre-start weight check
#
# Example:
#   VENV_PY=/path/to/venv/bin/python bash scripts/run_music_server.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-}"
MODEL_ROOT="${VELOX_MUSIC_MODEL_ROOT:-$ROOT/data/model/music}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU="${GPU:-0}"
VENV_PY="${VENV_PY:-python3}"
# Default htdemucs_6s: VeloxStudio 6-stem (drums/bass/other/vocals/guitar/piano);
# htdemucs_ft is only an optional legacy 2-stem fallback.
VELOX_DEMUCS_MODEL="${VELOX_DEMUCS_MODEL:-htdemucs_6s}"
VELOX_MUSIC_OUTPUT_DIR="${VELOX_MUSIC_OUTPUT_DIR:-$ROOT/output/music_sessions}"
MUSIC_MODEL_DIR="${MUSIC_MODEL_DIR:-$MODEL_ROOT/SheetSage2}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$MODEL_ROOT/MERT-v2-FullSong}"
VELOX_PIANO_CHECKPOINT="${VELOX_PIANO_CHECKPOINT:-$MODEL_ROOT/piano_transcription/note_pedal.pth}"
VELOX_ROFORMER_MODEL_DIR="${VELOX_ROFORMER_MODEL_DIR:-$MODEL_ROOT/separators}"
VELOX_DRUM_TCN_CHECKPOINT="${VELOX_DRUM_TCN_CHECKPOINT:-$MODEL_ROOT/drum_onset_tcn.pt}"
TORCH_HOME="${TORCH_HOME:-$MODEL_ROOT/torch}"
HF_HOME="${HF_HOME:-$MODEL_ROOT/huggingface}"
# Export computed defaults so the pre-flight check and uvicorn see the same paths.
export VELOX_MUSIC_MODEL_ROOT="$MODEL_ROOT"
export MUSIC_MODEL_DIR BASE_MODEL_DIR VELOX_PIANO_CHECKPOINT
export VELOX_ROFORMER_MODEL_DIR VELOX_DRUM_TCN_CHECKPOINT TORCH_HOME HF_HOME
export VELOX_DEMUCS_MODEL

if [[ "${VELOX_SKIP_MODEL_CHECK:-0}" != "1" ]]; then
    "$VENV_PY" "$ROOT/scripts/check_music_models.py" \
        --demucs-model "$VELOX_DEMUCS_MODEL" --check-deps
fi
for _var in MUSIC_MODEL_DIR BASE_MODEL_DIR; do
    if [[ ! -d "${!_var}" ]]; then
        echo "error: $_var directory does not exist: ${!_var}" >&2
        exit 2
    fi
done

OUTPUT_DIR="$ROOT/logs/user/output"
LOG_FILE="$OUTPUT_DIR/veloxvoice-server.log"
PID_FILE="$OUTPUT_DIR/veloxvoice-server.pid"
mkdir -p "$OUTPUT_DIR"

if [[ -f "$PID_FILE" ]]; then
    old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
        echo "Stopping existing server pid=$old_pid"
        kill "$old_pid"; sleep 3
    fi
    rm -f "$PID_FILE"
fi

cd "$ROOT"
printf '\n[%s] Starting VeloxVoice (ASR=%s, Music=%s) on GPU %s\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "${MODEL_DIR:-disabled}" \
    "$MUSIC_MODEL_DIR" "$GPU" >> "$LOG_FILE"

nohup env \
    CUDA_VISIBLE_DEVICES="$GPU" \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    HF_HOME="$HF_HOME" \
    TORCH_HOME="$TORCH_HOME" \
    MODEL_DIR="$MODEL_DIR" \
    VELOX_MUSIC_MODEL_ROOT="$MODEL_ROOT" \
    MUSIC_MODEL_DIR="$MUSIC_MODEL_DIR" \
    BASE_MODEL_DIR="$BASE_MODEL_DIR" \
    VELOX_PIANO_CHECKPOINT="$VELOX_PIANO_CHECKPOINT" \
    VELOX_ROFORMER_MODEL_DIR="$VELOX_ROFORMER_MODEL_DIR" \
    VELOX_DRUM_TCN_CHECKPOINT="$VELOX_DRUM_TCN_CHECKPOINT" \
    VELOX_DEMUCS_MODEL="$VELOX_DEMUCS_MODEL" \
    VELOX_MUSIC_OUTPUT_DIR="$VELOX_MUSIC_OUTPUT_DIR" \
    VELOX_MODEL_CHECK_DONE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="$ROOT" \
    stdbuf -oL -eL "$VENV_PY" -m uvicorn \
        launch_music_server:app \
        --host "$HOST" --port "$PORT" \
    >> "$LOG_FILE" 2>&1 < /dev/null &

pid=$!
echo "$pid" > "$PID_FILE"
disown "$pid" 2>/dev/null || true
host_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "VeloxVoice server started: pid=$pid, gpu=$GPU, log=$LOG_FILE"
echo "  ASR model:   ${MODEL_DIR:-disabled}"
echo "  Music model: $MUSIC_MODEL_DIR (+ $BASE_MODEL_DIR)"
echo "  Demucs:      $VELOX_DEMUCS_MODEL (default htdemucs_6s for VeloxStudio 6-stem)"
echo "  Sessions:    $VELOX_MUSIC_OUTPUT_DIR"
echo "  Local UI:    http://localhost:$PORT/client"
if [[ -n "$host_ip" ]]; then
    echo "  LAN UI:      http://$host_ip:$PORT/client"
    echo "  Music UI:    http://$host_ip:$PORT/client?tab=music"
fi
echo "  Note: localhost only works on this host; remote browsers need the LAN"
echo "        URL above or: ssh -N -L $PORT:127.0.0.1:$PORT <user>@<host>"
