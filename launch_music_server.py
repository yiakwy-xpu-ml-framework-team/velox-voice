"""Launch VeloxVoice with the music tab (SheetSage2 + MERT-v2).

ASR is optional: pass MODEL_DIR to load the WeNet style ASR model as well; leave
it empty for a music-only server.

    MUSIC_MODEL_DIR=/path/to/SheetSage2 \
    BASE_MODEL_DIR=/path/to/MERT-v2-FullSong \
    [MODEL_DIR=/path/to/asr_checkpoint] \
    python -m uvicorn launch_music_server:app --host 0.0.0.0 --port 8000

All music weights default to <repo>/data/model/music (see
data/model/music/README.md and scripts/check_music_models.py).  MUSIC_MODEL_DIR
/ BASE_MODEL_DIR / TORCH_HOME / VELOX_ROFORMER_MODEL_DIR /
VELOX_PIANO_CHECKPOINT / VELOX_DRUM_TCN_CHECKPOINT override those defaults.
The pre-start check runs automatically unless VELOX_SKIP_MODEL_CHECK=1 or
VELOX_MODEL_CHECK_DONE=1 (set by scripts/run_music_server.sh).
"""

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_MODEL_ROOT = Path(
    os.environ.get("VELOX_MUSIC_MODEL_ROOT")
    or _ROOT / "data" / "model" / "music"
).expanduser()


def _set_default(name: str, value: str | Path) -> None:
    if not os.environ.get(name):
        os.environ[name] = str(value)


_set_default("VELOX_MUSIC_MODEL_ROOT", _MODEL_ROOT)
_set_default("MUSIC_MODEL_DIR", _MODEL_ROOT / "SheetSage2")
_set_default("BASE_MODEL_DIR", _MODEL_ROOT / "MERT-v2-FullSong")
_set_default("VELOX_PIANO_CHECKPOINT",
             _MODEL_ROOT / "piano_transcription" / "note_pedal.pth")
_set_default("VELOX_ROFORMER_MODEL_DIR", _MODEL_ROOT / "separators")
_set_default("VELOX_DRUM_TCN_CHECKPOINT", _MODEL_ROOT / "drum_onset_tcn.pt")
_set_default("TORCH_HOME", _MODEL_ROOT / "torch")
_set_default("HF_HOME", _MODEL_ROOT / "huggingface")

if (os.environ.get("VELOX_SKIP_MODEL_CHECK") != "1"
        and os.environ.get("VELOX_MODEL_CHECK_DONE") != "1"):
    subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "check_music_models.py"),
         "--demucs-model", os.environ.get("VELOX_DEMUCS_MODEL", "htdemucs_6s"),
         "--check-deps"],
        check=True,
    )

sys.path.insert(0, str(_ROOT))

from veloxvoice.server.api_server import create_app  # noqa: E402

app = create_app(
    model_dir=os.environ.get("MODEL_DIR") or None,
    music_model_dir=os.environ.get("MUSIC_MODEL_DIR") or None,
    base_model_dir=os.environ.get("BASE_MODEL_DIR") or None,
    device=os.environ.get("DEVICE", "cuda"),
)
