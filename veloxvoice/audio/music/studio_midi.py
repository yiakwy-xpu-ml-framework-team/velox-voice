"""Export VeloxStudio lanes/drums as per-lane MIDI and a Studio mix MIDI.

The MusicXML/ABC staff remains the display artifact; these files are the
machine-readable MIDI counterparts of the recognized Studio lanes so external
players (and DAWs) can inspect each track separately:

    studio_mix.mid
    studio_piano.mid / studio_guitar.mid / studio_bass.mid
    studio_vocal.mid / studio_electronic.mid / studio_drums.mid

Programs follow General MIDI: piano 0, guitar 25 (steel), bass 32 (acoustic),
vocal 52 (choir aahs), electronic 80 (square lead); drums use channel 10
(``is_drum=True``) with the standard kick 36 / snare 38 / hats 42,46 / crash 49
mapping used by the Studio drum staff.
"""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pretty_midi

RESOLUTION = 960

LANE_SPECS = (
    ("piano", "Piano", 0),
    ("guitar", "Guitar", 25),
    ("bass", "Bass", 32),
    ("vocal", "Vocal", 52),
    ("electronic", "Electronic", 80),
)

MIDI_FILES = {
    "studio_mix": "studio_mix.mid",
    "studio_piano": "studio_piano.mid",
    "studio_guitar": "studio_guitar.mid",
    "studio_bass": "studio_bass.mid",
    "studio_drums": "studio_drums.mid",
    "studio_vocal": "studio_vocal.mid",
    "studio_electronic": "studio_electronic.mid",
}

DRUM_MIDI = {"kick": 36, "snare": 38, "closed_hat": 42, "open_hat": 46, "crash": 49}
DRUM_DURATION = {"kick": 0.18, "snare": 0.18, "closed_hat": 0.08,
                 "open_hat": 0.35, "crash": 0.9}


def _midi_velocity(value, default: int = 96) -> int:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v <= 1.0:
        v = v * 127.0
    return int(max(1, min(127, round(v))))


def _lane_notes(lanes: dict, lane: str) -> list[tuple[float, float, int, int]]:
    out = []
    rows = []
    if lane == "piano":
        rows = (list(lanes.get("piano_r") or []) +
                list(lanes.get("piano_l") or []))
    else:
        rows = list(lanes.get(lane) or [])
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            pitch = int(round(float(row.get("pitch", row.get("midi")))))
            start = float(row.get("start", row.get("time", 0.0)))
            end = float(row.get("end", start + float(row.get("duration", 0.25))))
        except (TypeError, ValueError):
            continue
        if not (0 <= pitch <= 127) or start < 0 or end <= start:
            continue
        out.append((start, end, pitch, _midi_velocity(row.get("velocity"))))
    out.sort(key=lambda item: (item[0], item[2], item[1]))
    return out


def _drum_notes(drums: dict) -> list[tuple[float, float, int, int]]:
    out = []
    events = drums.get("events") if isinstance(drums, dict) else []
    for event in events or []:
        if not isinstance(event, dict):
            continue
        lane = str(event.get("lane") or "").strip().lower()
        pitch = event.get("midi")
        if pitch is None:
            pitch = DRUM_MIDI.get(lane)
        try:
            pitch = int(pitch)
            start = float(event.get("time", event.get("start", 0.0)))
            duration = float(event.get("duration") or DRUM_DURATION.get(lane, 0.2))
        except (TypeError, ValueError):
            continue
        if not (0 <= pitch <= 127) or start < 0:
            continue
        duration = max(0.03, min(4.0, duration))
        out.append((start, start + duration, pitch,
                    _midi_velocity(event.get("velocity"))))
    out.sort(key=lambda item: (item[0], item[2], item[1]))
    return out


def _build_tracks(lanes: dict, drums: dict):
    """Return (per-lane instruments dict, drums instrument)."""
    instruments = {}
    for key, name, program in LANE_SPECS:
        notes = _lane_notes(lanes, key)
        if not notes:
            continue
        inst = pretty_midi.Instrument(program=program, name=name)
        inst.notes = [pretty_midi.Note(velocity=vel, pitch=pitch,
                                       start=start, end=end)
                      for start, end, pitch, vel in notes]
        instruments[key] = inst
    drum_notes = _drum_notes(drums)
    drum_inst = None
    if drum_notes:
        drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        drum_inst.notes = [pretty_midi.Note(velocity=vel, pitch=pitch,
                                            start=start, end=end)
                           for start, end, pitch, vel in drum_notes]
    return instruments, drum_inst


def _serialize(instruments, drum_inst=None) -> bytes:
    midi = pretty_midi.PrettyMIDI(resolution=RESOLUTION)
    for inst in instruments:
        midi.instruments.append(inst)
    if drum_inst is not None:
        midi.instruments.append(drum_inst)
    stream = BytesIO()
    midi.write(stream)
    return stream.getvalue()


def build_studio_midis(lanes: dict | None, drums: dict | None = None) -> dict[str, bytes]:
    """Build MIDI bytes for each non-empty Studio lane plus the Studio mix."""
    lanes = lanes or {}
    drums = drums or {}
    instruments, drum_inst = _build_tracks(lanes, drums)
    out: dict[str, bytes] = {}
    for key, inst in instruments.items():
        out[f"studio_{key}"] = _serialize([inst])
    if drum_inst is not None:
        out["studio_drums"] = _serialize([], drum_inst)
    all_tracks = [instruments[k] for k, _name, _program in LANE_SPECS
                  if k in instruments]
    if all_tracks or drum_inst is not None:
        out["studio_mix"] = _serialize(all_tracks, drum_inst)
    return out


def _clean_lanes(tracks: dict) -> dict:
    lanes = dict(tracks.get("lanes") or {})
    try:
        from .studio_engine import clean_guitar_lane

        context = tracks.get("context") or {}
        stems = tracks.get("stems") or {}
        stems_available = bool(stems and not stems.get("error"))
        lanes["guitar"] = clean_guitar_lane(
            lanes.get("guitar") or [],
            stems_available=stems_available,
            bar_seconds=float(context.get("bar_seconds") or 2.0),
            repeat_tol=0.06,
            octave_tol=0.04,
            cluster_tol=0.0,
            max_notes_per_bar=7,
            min_onset_gap=0.10,
            max_notes_per_onset=2,
        )
    except Exception:
        pass
    return lanes


def ensure_studio_midis(session_dir: Path | str, *, tracks: dict | None = None,
                        lanes: dict | None = None, drums: dict | None = None,
                        force: bool = False) -> dict[str, Path]:
    """Ensure the Studio MIDI files exist for a session; return path map."""
    session_dir = Path(session_dir)
    tracks_path = session_dir / "studio_tracks.json"
    if tracks is None and tracks_path.is_file():
        try:
            tracks = json.loads(tracks_path.read_text(encoding="utf-8"))
        except Exception:
            tracks = {}
    tracks = tracks or {}
    if lanes is None:
        lanes = _clean_lanes(tracks)
    if drums is None:
        drums = tracks.get("drums") or {}
        drums_path = session_dir / "studio_drums.json"
        if not drums and drums_path.is_file():
            try:
                drums = json.loads(drums_path.read_text(encoding="utf-8"))
            except Exception:
                drums = {}
    out: dict[str, Path] = {}
    for key, filename in MIDI_FILES.items():
        path = session_dir / filename
        if path.is_file() and not force:
            out[key] = path
    if force or not out:
        blobs = build_studio_midis(lanes, drums)
        for key, content in blobs.items():
            path = session_dir / MIDI_FILES[key]
            tmp = path.with_suffix(".mid.tmp")
            tmp.write_bytes(content)
            tmp.replace(path)
            out[key] = path
    else:
        # Fill any missing per-lane files (e.g. old session with only some).
        missing = [key for key in MIDI_FILES if key not in out]
        if missing:
            blobs = build_studio_midis(lanes, drums)
            for key, content in blobs.items():
                if key not in missing:
                    continue
                path = session_dir / MIDI_FILES[key]
                tmp = path.with_suffix(".mid.tmp")
                tmp.write_bytes(content)
                tmp.replace(path)
                out[key] = path
    return out
