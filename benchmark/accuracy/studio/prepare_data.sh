#!/usr/bin/env bash
# Download the four public benchmark datasets into benchmark/accuracy/studio/data.
# Data is NOT committed (see .gitignore). Check each dataset's licence before
# redistribution:
#   MUSDB18-HQ     research-only corpus (download via public mirror)
#   Slakh2100      CC-BY-NC-SA 4.0 (12-track deterministic test subset)
#   GuitarSet 1.1  CC-BY 4.0 (mono mic audio + JAMS annotations)
#   IDMT-SMT-Drums v2  CC-BY-NC-ND 4.0 (Kaggle mirror of Zenodo 7544164)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
DATA="$HERE/data"
PYTHON="${PYTHON:-python3}"
BENCH_CLI="$ROOT/tools/bench_studio.py"
mkdir -p "$DATA"

# 1. Slakh2100 deterministic 12-track test subset (mix.flac + midi + metadata)
if [ ! -f "$DATA/slakh/subset_done" ] && [ "$(find "$DATA/slakh" -name mix.flac 2>/dev/null | wc -l)" -lt 12 ]; then
  echo "[data] Slakh2100 subset..."
  "$PYTHON" "$BENCH_CLI" prepare-slakh
fi

# 2. GuitarSet mono-mic audio + annotations (696 MB)
if [ ! -d "$DATA/guitarset/audio" ]; then
  echo "[data] GuitarSet v1.1.0..."
  mkdir -p "$DATA/guitarset/annotations" "$DATA/guitarset/audio"
  BASE="https://hf-mirror.com/datasets/Emulated-Inc/guitar-tablature-transcription/resolve/main"
  curl -fL "$BASE/annotation.zip" -o "$DATA/guitarset/annotation.zip"
  curl -fL "$BASE/audio_mono-mic.zip" -o "$DATA/guitarset/audio_mono-mic.zip"
  unzip -q -o "$DATA/guitarset/annotation.zip" -d "$DATA/guitarset/annotations"
  unzip -q -o "$DATA/guitarset/audio_mono-mic.zip" -d "$DATA/guitarset/audio"
fi

# 3. IDMT-SMT-Drums v2 (287 MB zip)
if [ ! -d "$DATA/idmt_drums/IDMT-SMT-DRUMS-V2/audio" ]; then
  echo "[data] IDMT-SMT-Drums v2..."
  mkdir -p "$DATA/idmt_drums"
  curl -fL "https://www.kaggle.com/api/v1/datasets/download/notptsp/idmt-smt-drums-v2" \
    -o "$DATA/idmt_drums/idmt-smt-drums-v2.zip"
  (cd "$DATA/idmt_drums" && unzip -q -o idmt-smt-drums-v2.zip)
fi

# 4. MUSDB18-HQ official test split (HF validation parquet = 50 tracks x 5 files, ~9.3 GB)
if [ "$(find "$DATA/musdb18hq_validation" -name 'validation-*.parquet' 2>/dev/null | wc -l)" -lt 22 ]; then
  echo "[data] MUSDB18-HQ validation/test parquets..."
  mkdir -p "$DATA/musdb18hq_validation"
  "$PYTHON" - <<'PY' > "$DATA/musdb18hq_validation/urls.txt"
import json, urllib.request
from pathlib import Path
url = "https://hf-mirror.com/api/datasets/danjacobellis/musdb18HQ/tree/main/data?recursive=true"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 velox-bench/1.0"})
with urllib.request.urlopen(req, timeout=60) as r:
    data = json.load(r)
for x in sorted(data, key=lambda v: v.get("path", "")):
    if x.get("type") == "file" and x["path"].startswith("data/validation-"):
        print("https://hf-mirror.com/datasets/danjacobellis/musdb18HQ/resolve/main/" + x["path"])
        print("  out=" + Path(x["path"]).name)
PY
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x8 -s8 -j3 -q --file-allocation=none \
      -i "$DATA/musdb18hq_validation/urls.txt" -d "$DATA/musdb18hq_validation"
  else
    awk '/^https:/{print}' "$DATA/musdb18hq_validation/urls.txt" | while read -r u; do
      curl -fL "$u" -o "$DATA/musdb18hq_validation/$(basename "$u")"
    done
  fi
fi
echo "[data] ready under $DATA"
