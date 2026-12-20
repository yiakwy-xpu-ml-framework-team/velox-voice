"""Regression tests for guitar/staff session reopen and cached transcription."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


def _make_app(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("VELOX_MUSIC_OUTPUT_DIR", str(tmp_path))
    with patch("veloxvoice.models.sheetsage.v2.api.load_model",
               return_value=object()), \
         patch("veloxvoice.server.api_server._music_warmup_by_model",
               return_value=None):
        from veloxvoice.server.api_server import create_app
        return create_app(music_model_dir="dummy-music",
                          base_model_dir="dummy-base", device="cpu")


def _write_session(root: Path, session: str = "abcdef123456") -> Path:
    sess = root / session
    sess.mkdir(parents=True)
    (sess / "song.wav").write_bytes(b"RIFF0000WAVE")
    (sess / "session_meta.json").write_text(json.dumps({
        "session": session,
        "original_filename": "song.wav",
        "created_at": "2026-12-18T00:00:00+00:00",
    }))
    (sess / "result.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "num_events": 1,
        "elapsed_seconds": 0.1,
    }))
    (sess / "playback.json").write_text(json.dumps({
        "version": 1,
        "duration": 2.0,
        "tracks": [
            {"name": "Ins", "notes": [
                {"pitch": 60, "start": 0.0, "end": 0.45, "velocity": 100},
                {"pitch": 64, "start": 1.0, "end": 1.45, "velocity": 100},
            ]},
            {"name": "Vocal", "notes": []},
        ],
        "measures": [
            {"bar": 0, "start": 0.0, "end": 1.0},
            {"bar": 1, "start": 1.0, "end": 2.0},
        ],
    }))
    (sess / "score.abc").write_text(
        "X:1\nT:test\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\nV:Ins\nC4 D4 E4 F4|\n",
        encoding="utf-8")
    (sess / "chord.lab").write_text("0.000\t2.000\tC:maj\n", encoding="utf-8")
    (sess / "sheet_staff.abc").write_text(
        "X:1\nT:sheet\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\nV: RH\nC4|\n",
        encoding="utf-8")
    (sess / "sheet_staff_events.json").write_text(json.dumps({
        "version": 7, "duration": 2.0, "tempo": 120, "meter": "4/4",
        "key": "C", "bars": 2, "bar_seconds": 1.0,
        "measures": [{"bar": 0, "start": 0.0, "end": 1.0}],
        "parts": [{"name": "RH", "events": []}],
    }))
    return sess


def test_guitar_staff_is_selected_and_returns_tab_payload(tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    sess = _write_session(tmp_path)
    # Older sheet artifacts must not win over the newer guitar bundle.
    sheet_time = 1_700_000_000.0
    (sess / "guitar_staff.abc").write_text(
        "X:1\nT:Guitar\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\nV: Guitar\nC4|\n")
    (sess / "guitar_events.json").write_text(json.dumps({
        "version": 7, "engine": "guitar", "title": "Guitar - Acoustic / Tab",
        "duration": 2.0, "tempo": 120, "meter": "4/4", "key": "C",
        "bars": 2, "bar_seconds": 1.0,
        "measures": [{"bar": 0, "start": 0.0, "end": 1.0},
                     {"bar": 1, "start": 1.0, "end": 2.0}],
        "parts": [{"name": "Guitar", "clef": "treble", "snm": "Gtr.",
                   "events": [{"start": 0.0, "end": 0.45, "pitches": [60],
                               "bar": 0}]}],
    }))
    (sess / "guitar_tab.json").write_text(json.dumps({
        "version": 1, "engine": "guitar",
        "tuning": [64, 59, 55, 50, 45, 40],
        "stringNames": ["e", "B", "G", "D", "A", "E"],
        "bpm": 120.0, "meter": "4/4", "key": "C", "duration": 2.0,
        "notes": [{"pitch": 60, "start": 0.0, "end": 0.45,
                   "duration": 0.45, "velocity": 0.8,
                   "string": 2, "fret": 1}],
        "chords": [{"name": "C", "start": 0.0, "end": 2.0}],
    }))
    os.utime(sess / "sheet_staff.abc", (sheet_time, sheet_time))
    os.utime(sess / "sheet_staff_events.json", (sheet_time, sheet_time))
    os.utime(sess / "guitar_staff.abc", (sheet_time + 20, sheet_time + 20))
    os.utime(sess / "guitar_events.json", (sheet_time + 20, sheet_time + 20))

    client = TestClient(app)
    info = client.get("/v1/audio/music/session/abcdef123456").json()
    assert info["staff_mode"] == "guitar"
    assert info["staff_url"].endswith("mode=guitar")
    assert info["abc_url"].endswith("guitar_staff.abc")
    assert info["guitar_tab_url"].endswith("guitar_tab.json")

    data = client.get("/piano-staff/data?session=abcdef123456&mode=guitar").json()
    assert data["mode"] == "guitar"
    assert data["tab"]["stringNames"] == ["e", "B", "G", "D", "A", "E"]
    assert len(data["tab"]["notes"]) == 1
    assert data["parts"][0]["name"] == "Guitar"

    staff_html = client.get(
        "/piano-staff?session=abcdef123456&mode=guitar").text
    assert "renderGuitarTab" in staff_html
    assert "tab-svg" in staff_html
    assert "guitarView" in staff_html

    sessions = client.get("/v1/audio/music/sessions").json()["sessions"]
    assert sessions and sessions[0]["engine"] == "guitar"
    assert sessions[0]["staff_mode"] == "guitar"


def test_guitar_transcription_reuses_cached_sheetsage(tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    sess = _write_session(tmp_path)
    client = TestClient(app)
    with patch("veloxvoice.models.sheetsage.v2.api.transcribe",
               side_effect=AssertionError("cached session must not rerun model")):
        resp = client.post("/v1/audio/music/transcriptions",
                           data={"upload_id": "abcdef123456", "engine": "guitar"})
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["staff_mode"] == "guitar"
    assert payload["processing"]["cached_transcription"] is True
    assert payload["processing"]["wall_time_seconds"] < 1.0
    assert (sess / "guitar_tab.json").is_file()
    assert (sess / "guitar_staff.abc").is_file()
    meta = json.loads((sess / "session_meta.json").read_text())
    assert meta["last_engine"] == "guitar"
    assert meta["last_staff_mode"] == "guitar"
    info = client.get("/v1/audio/music/session/abcdef123456").json()
    assert info["staff_mode"] == "guitar"

def test_studio_staff_returns_drums_and_original_audio(tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    sess = _write_session(tmp_path)
    # Generated studio drum stems must never be mistaken for the uploaded song.
    for lane in ("kick", "snare", "closed_hat", "open_hat", "crash"):
        (sess / f"studio_drum_{lane}.wav").write_bytes(b"RIFF0000WAVE")
    (sess / "studio_staff.abc").write_text(
        "X:1\nT:Studio\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\n"
        "V: Guitar clef=treble name=\"Guitar\" snm=\"Gtr.\"\n"
        "V: Bass clef=bass name=\"Bass\" snm=\"Bass\"\n"
        "V: Guitar\nC4|\nV: Bass\nC,4|\n", encoding="utf-8")
    (sess / "studio_staff_events.json").write_text(json.dumps({
        "version": 7, "engine": "studio", "title": "Studio - Piano / Guitar / Bass / Drum",
        "duration": 2.0, "tempo": 120, "meter": "4/4", "key": "C",
        "bars": 2, "bar_seconds": 1.0,
        "measures": [{"bar": 0, "start": 0.0, "end": 1.0}],
        "parts": [
            {"name": "Guitar", "events": [{"start": 0.0, "end": 0.4, "pitches": [60], "bar": 0}]},
            {"name": "Bass", "events": [{"start": 0.0, "end": 0.4, "pitches": [36], "bar": 0}]},
        ],
    }))
    (sess / "studio_drums.json").write_text(json.dumps({
        "source": "htdemucs_6s-drums",
        "kit": {"name": "Velox Studio Drum Kit", "keys": {
            "kick": {"step": -3, "midi": 36, "head": "normal"},
            "snare": {"step": 1, "midi": 38, "head": "normal"},
            "closed_hat": {"step": 5, "midi": 42, "head": "x"},
            "open_hat": {"step": 5, "midi": 46, "head": "circle-x"},
            "crash": {"step": 6, "midi": 49, "head": "x"},
        }},
        "events": [
            {"lane": "kick", "time": 0.0, "midi": 36, "position": -3,
             "head": "normal", "velocity": 0.9},
            {"lane": "closed_hat", "time": 0.5, "midi": 42, "position": 5,
             "head": "x", "velocity": 0.7},
        ],
        "lanes": {"kick": [], "snare": [], "closed_hat": [], "open_hat": [], "crash": []},
        "stems": {},
        "duration": 2.0,
    }))

    client = TestClient(app)
    info = client.get("/v1/audio/music/session/abcdef123456").json()
    assert info["audio_url"].endswith("/song.wav")

    data = client.get("/piano-staff/data?session=abcdef123456&mode=studio").json()
    assert data["audio_url"].endswith("/song.wav")
    assert data["mode"] == "studio"
    assert [p["name"] for p in data["parts"]] == ["Guitar", "Bass"]
    assert len(data["drums"]["events"]) == 2

    html = client.get("/piano-staff?session=abcdef123456&mode=studio").text
    assert "renderStudioDrums" in html
    assert "drum-svg" in html

def test_studio_guitar_tab_toggle_and_solo_stems(tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    sess = _write_session(tmp_path)
    (sess / "studio_tracks.json").write_text(json.dumps({
        "engine": "studio", "bpm": 120, "meter": "4/4", "key": "C",
        "duration": 2.0, "bars": 2,
        "context": {"meter": "4/4", "tempo": 120, "q_num": 1, "q_den": 4,
                    "key": "C", "units_per_bar": 16,
                    "unit_seconds": 0.25, "bar_seconds": 2.0},
        "lanes": {
            "vocal": [],
            "piano_r": [], "piano_l": [],
            "guitar": [{"pitch": 60, "start": 0.0, "end": 0.4,
                        "duration": 0.4, "velocity": 0.8,
                        "instrument": "guitar", "source": "guitar-stem",
                        "string": 2, "fret": 1}],
            "electronic": [],
            "bass": [{"pitch": 36, "start": 0.0, "end": 0.4,
                      "duration": 0.4, "velocity": 0.8,
                      "instrument": "bass", "source": "bass-stem",
                      "string": 5, "fret": 1}],
        },
    }))
    (sess / "studio_staff.abc").write_text(
        "X:1\nT:Studio\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\n"
        "V: Guitar clef=treble name=\"Guitar\" snm=\"Gtr.\"\n"
        "V: Bass clef=bass name=\"Bass\" snm=\"Bass\"\n"
        "V: Guitar\nC4|\nV: Bass\nC,4|\n", encoding="utf-8")
    (sess / "studio_staff_events.json").write_text(json.dumps({
        "version": 7, "engine": "studio", "title": "Studio",
        "duration": 2.0, "tempo": 120, "meter": "4/4", "key": "C",
        "bars": 2, "bar_seconds": 0.5,
        "measures": [{"bar": 0, "start": 0.0, "end": 1.0},
                     {"bar": 1, "start": 1.0, "end": 2.0}],
        "parts": [{"name": "Guitar", "events": []},
                  {"name": "Bass", "events": []}],
    }))
    (sess / "studio_drums.json").write_text(json.dumps({
        "source": "htdemucs_6s-drums",
        "kit": {"name": "Velox Studio Drum Kit", "keys": {}},
        "events": [{"lane": "kick", "time": 0.0, "midi": 36,
                    "position": -3, "head": "normal", "velocity": 0.9}],
        "lanes": {}, "stems": {}, "duration": 2.0,
    }))
    stems = sess / "stems" / "htdemucs_6s"
    stems.mkdir(parents=True)
    for name in ("guitar", "bass", "drums", "piano", "vocals", "other"):
        (stems / f"{name}.wav").write_bytes(b"RIFF0000WAVE")

    client = TestClient(app)
    tab_data = client.get(
        "/piano-staff/data?session=abcdef123456&mode=studio&guitar=tab").json()
    assert [p["name"] for p in tab_data["parts"]] == ["Bass"]
    assert len(tab_data["lanes"]["guitar"]) == 1
    assert "guitar" in tab_data["stems"] and "drums" in tab_data["stems"]
    assert "electronic" in tab_data["stems"]

    staff_data = client.get(
        "/piano-staff/data?session=abcdef123456&mode=studio&guitar=staff").json()
    assert [p["name"] for p in staff_data["parts"]] == ["Guitar", "Bass"]

    html = client.get("/piano-staff?session=abcdef123456&mode=studio").text
    assert "renderStudioGuitarTab" in html
    assert "renderStudioDrums" in html
    assert "cellLeft" in html and "cellRight" in html
    assert "fretLegend" in html and "fretColors" in html
    assert "0 0 340 64" in html and "rotate(-45)" in html
    assert "45°" in html
    assert "tab-note-depth" in html
    assert "pointer-events:none" in html
    assert "pluck-string-wave" in html
    assert "solo-bar" not in html
    assert "renderSoloBar" not in html
    info = client.get("/v1/audio/music/session/abcdef123456").json()
    assert "studio_mix" in info["midi_files"]
    assert "studio_guitar" in info["midi_files"]
    assert "studio_bass" in info["midi_files"]
    assert "studio_drums" in info["midi_files"]
    # Mute buttons are filtered by recognized lanes and stem playback keeps
    # the original mix audible until the audible stems are ready.
    assert "availableMuteTracks" in html
    assert "playableStemUrls" in html
    assert "stemModeActive" in html
    client_html = client.get("/client").text
    assert "studioAvailableTracks" in client_html
    assert "button.hidden = !available" in client_html
    assert "__veloxStaffMute" in client_html


def test_studio_stale_generated_guitar_lane_is_hidden(tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    sess = _write_session(tmp_path)
    (sess / "studio_tracks.json").write_text(json.dumps({
        "engine": "studio", "bpm": 120, "meter": "4/4", "key": "C",
        "duration": 2.0, "bars": 2,
        "context": {"meter": "4/4", "tempo": 120, "q_num": 1, "q_den": 4,
                    "key": "C", "units_per_bar": 16,
                    "unit_seconds": 0.25, "bar_seconds": 2.0},
        "lanes": {
            "vocal": [], "piano_r": [], "piano_l": [], "electronic": [],
            "guitar": [{"pitch": 40, "start": 0.0, "end": 0.4,
                        "duration": 0.4, "velocity": 0.5,
                        "instrument": "guitar", "source": "generated-chords",
                        "string": 6, "fret": 0}],
            "bass": [{"pitch": 36, "start": 0.0, "end": 0.4,
                      "duration": 0.4, "velocity": 0.8,
                      "instrument": "bass", "source": "bass-stem"}],
        },
    }))
    (sess / "studio_staff.abc").write_text(
        "X:1\nT:Studio\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\n"
        "V: Guitar clef=treble name=\"Guitar\" snm=\"Gtr.\"\n"
        "V: Bass clef=bass name=\"Bass\" snm=\"Bass\"\n"
        "V: Guitar\nC4|\nV: Bass\nC,4|\n", encoding="utf-8")
    (sess / "studio_staff_events.json").write_text(json.dumps({
        "version": 7, "engine": "studio", "title": "Studio",
        "duration": 2.0, "tempo": 120, "meter": "4/4", "key": "C",
        "bars": 2, "bar_seconds": 1.0,
        "measures": [{"bar": 0, "start": 0.0, "end": 2.0}],
        "parts": [{"name": "Guitar", "events": []},
                  {"name": "Bass", "events": []}],
    }))
    stems = sess / "stems" / "htdemucs_6s"
    stems.mkdir(parents=True)
    (stems / "guitar.wav").write_bytes(b"RIFF0000WAVE")

    client = TestClient(app)
    data = client.get(
        "/piano-staff/data?session=abcdef123456&mode=studio&guitar=tab").json()
    assert data["lanes"]["guitar"] == []
    assert [p["name"] for p in data["parts"]] == ["Bass"]
    assert "V: Guitar" not in data["abc"]
    assert data["lanes"]["bass"][0]["source"] == "bass-stem"
