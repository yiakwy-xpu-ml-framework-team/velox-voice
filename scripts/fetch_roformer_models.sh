#!/usr/bin/env bash
# Provision the optional Mel-Band RoFormer vocal checkpoint.
#
# The checkpoint is ~871 MB and is intentionally not committed.  It is the
# MIT-licensed Kimberley Jensen Mel-Band RoFormer (vocals) used by
# tools/music/separate_roformer.py and /v1/audio/music/stems.
#
# Default: <repo>/data/model/music/separators
# Override: VELOX_ROFORMER_MODEL_DIR=/path/to/separators
#           VELOX_MUSIC_MODEL_ROOT=/path/to/music-root
#
# Network note: huggingface.co and github.com are not directly reachable on
# every DGX host in this lab, so downloads prefer hf-mirror.com and a GitHub
# release proxy.  Both artifacts are SHA-256 verified.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_ROOT="${VELOX_MUSIC_MODEL_ROOT:-$ROOT/data/model/music}"
DEST="${VELOX_ROFORMER_MODEL_DIR:-$MODEL_ROOT/separators}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
CHECKPOINT="vocals_mel_band_roformer.ckpt"
CONFIG="vocals_mel_band_roformer.yaml"
CHECKPOINT_SHA="87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"
CONFIG_SHA="b958b29c8f7195f0d86bee6759a33980db675c4ecaf2fcaa80fa125828e6cd38"

mkdir -p "$DEST"

fetch() {
  local url="$1" out="$2"
  echo "[fetch] $url"
  curl -L --fail --retry 3 --connect-timeout 20 --max-time 1800 \
    -o "$out.part" "$url"
  mv "$out.part" "$out"
}

verify() {
  local file="$1" expected="$2"
  local actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: checksum mismatch for $file" >&2
    echo "  expected $expected" >&2
    echo "  actual   $actual" >&2
    rm -f "$file"
    exit 1
  fi
  echo "[ok] $(basename "$file")  $actual"
}

if [[ ! -f "$DEST/$CHECKPOINT" ]]; then
  fetch "$HF_ENDPOINT/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt" \
    "$DEST/$CHECKPOINT"
fi
verify "$DEST/$CHECKPOINT" "$CHECKPOINT_SHA"

# python-audio-separator fetches this tiny file from raw.githubusercontent.com
# on first load.  That host is slow/blocked on some DGX networks and made a
# model load take six minutes in our test, so provision it through a proxy.
if [[ ! -f "$DEST/download_checks.json" ]]; then
  checks_url="https://raw.githubusercontent.com/TRvlvr/application_data/main/filelists/download_checks.json"
  for proxy in "https://gh-proxy.com/" "https://ghfast.top/"; do
    if fetch "${proxy}${checks_url}" "$DEST/download_checks.json"; then
      break
    fi
  done
fi
[[ -s "$DEST/download_checks.json" ]] || {
  echo "ERROR: could not provision download_checks.json" >&2
  exit 1
}
echo "[ok] download_checks.json"

if [[ ! -f "$DEST/$CONFIG" ]]; then
  config_url="https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/$CONFIG"
  for proxy in "https://gh-proxy.com/" "https://ghfast.top/"; do
    if fetch "${proxy}${config_url}" "$DEST/$CONFIG"; then
      break
    fi
  done
fi
verify "$DEST/$CONFIG" "$CONFIG_SHA"

echo
echo "RoFormer model ready in $DEST"
echo "  $DEST/$CHECKPOINT"
echo "  $DEST/$CONFIG"
