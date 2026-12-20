#!/usr/bin/env python3
"""VeloxStudio (VeloxVoice `studio` mode) guitar-lane benchmark on GuitarSet v1.1.0 (mono mic audio).

Protocol:
  * subset: 24 clips (4 per player, 2 comp + 2 solo) from
    subsets/guitarset_subset.json, using audio_mono-mic + JAMS annotations.
  * ground truth: all six string ``note_midi`` annotations merged; pitches
    rounded to MIDI ints, intervals (start, start+duration).
  * pipeline: production Studio API (engine=studio) on each mono mic clip.
    Two guitar-lane outputs are scored:
      - raw: recognized guitar notes before display thinning (Basic Pitch on
        the separated guitar stem, persisted as lanes.guitar_raw; fallback is
        RMS-validated SheetSage Ins + harmonic_comb guitar-stem notes)
      - final: studio_tracks.json lanes.guitar after clean_guitar_lane()
        (what the studio UI renders)
  * metrics: mir_eval onset+pitch F1 (50 ms onset, 50 cents pitch, offsets
    ignored), precision, recall, TP/FP/FN.
  * timing: upload / transcription wall / server studio elapsed / Demucs
    separation seconds / RTF; per clip and aggregate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests
import soundfile as sf

from .common import (DATA_DIR, RESULT_DIR, ROOT, SUBSET_DIR,  # noqa: E402
                     load_json, note_prf, write_json)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from veloxvoice.audio.music import studio_engine  # noqa: E402


def load_gt_notes(jams_path: Path):
    data = json.loads(jams_path.read_text(encoding="utf-8"))
    notes = []
    for annotation in data.get("annotations", []):
        if annotation.get("namespace") != "note_midi":
            continue
        for row in annotation.get("data", []):
            try:
                start = float(row["time"])
                dur = max(0.02, float(row.get("duration", 0.05)))
                pitch = int(round(float(row["value"])))
            except (KeyError, TypeError, ValueError):
                continue
            notes.append((start, start + dur, pitch))
    return notes


def compute_raw_guitar(session_dir: Path, tracks: dict):
    # New sessions persist the exact production raw recognition lane
    # (lanes.guitar_raw) before display thinning; prefer it so evaluation
    # matches production bit-for-bit.  Older sessions are recomputed through
    # the same production helper (Basic Pitch primary, comb fallback).
    stored = ((tracks.get("lanes") or {}).get("guitar_raw"))
    if stored:
        return [(float(n["start"]), float(n["end"]), int(n["pitch"])) for n in stored
                if isinstance(n, dict) and n.get("start") is not None]
    playback_path = session_dir / "playback.json"
    stems_dir = session_dir / "stems" / "htdemucs_6s"
    if not playback_path.is_file() or not (stems_dir / "guitar.wav").is_file():
        return []
    playback = json.loads(playback_path.read_text(encoding="utf-8"))
    ins = []
    for trk in playback.get("tracks") or []:
        if str(trk.get("name", "")).lower() == "ins":
            ins = trk.get("notes") or []
            break
    stems = {}
    for name in ("piano", "guitar", "bass", "drums", "other", "vocals"):
        p = stems_dir / f"{name}.wav"
        if p.is_file():
            stems[name] = p
    arrays = studio_engine._load_stem_arrays(stems)
    bpm = float(tracks.get("bpm") or 120.0)
    duration = float(tracks.get("duration") or 30.0)
    _, guitar_ins, _ = studio_engine.classify_melody_notes(ins, arrays)
    raw = studio_engine.recognize_guitar_raw_notes(
        arrays, guitar_ins, bpm=bpm, duration=duration, max_notes=4000)
    return [(float(n["start"]), float(n["end"]), int(n["pitch"])) for n in raw]


def studio_final_guitar(tracks: dict):
    rows = ((tracks.get("lanes") or {}).get("guitar")) or []
    out = []
    for row in rows:
        try:
            start = float(row.get("start"))
            end = float(row.get("end")) if row.get("end") is not None else start + 0.25
            pitch = int(round(float(row.get("pitch"))))
        except (TypeError, ValueError):
            continue
        out.append((start, max(start + 0.02, end), pitch))
    return out


def eval_one_session(session_dir: Path, gt_notes, raw_notes=None):
    tracks = json.loads((session_dir / "studio_tracks.json").read_text(encoding="utf-8"))
    final_notes = studio_final_guitar(tracks)
    if raw_notes is None:
        raw_notes = compute_raw_guitar(session_dir, tracks)
    return {
        "raw": note_prf(gt_notes, raw_notes, onset_tol=0.05,
                        pitch_tol_cents=50.0, offset_ratio=None),
        "final": note_prf(gt_notes, final_notes, onset_tol=0.05,
                          pitch_tol_cents=50.0, offset_ratio=None),
        "counts": {"gt": len(gt_notes), "raw": len(raw_notes),
                   "final": len(final_notes)},
    }, raw_notes, final_notes


def pool_counts(rows, key):
    tp = sum(r["scores"][key]["tp"] for r in rows if "scores" in r)
    fp = sum(r["scores"][key]["fp"] for r in rows if "scores" in r)
    fn = sum(r["scores"][key]["fn"] for r in rows if "scores" in r)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 5), "recall": round(r, 5),
            "f1": round(f1, 5), "tp": tp, "fp": fp, "fn": fn}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench_studio.py guitarset")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "guitarset")
    ap.add_argument("--subset", type=Path,
                    default=SUBSET_DIR / "guitarset_subset.json")
    ap.add_argument("--sessions-dir", type=Path,
                    default=ROOT / "output" / "music_sessions")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, default=RESULT_DIR / "guitarset.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clips", default="")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--audio-tag", default="_mic")
    ap.add_argument("--resume", action="store_true",
                    help="reuse evaluated clips from --out and retry failed/missing clips")
    args = ap.parse_args(argv)

    manifest = json.loads(args.subset.read_text(encoding="utf-8"))
    clips = manifest["clips"]
    if args.clips:
        wanted = {c.strip() for c in args.clips.split(",") if c.strip()}
        clips = [c for c in clips if c in wanted]
    if args.limit:
        clips = clips[: args.limit]
    previous = {}
    if args.resume and args.out.is_file():
        prev = load_json(args.out) or {}
        for row in prev.get("per_clip") or []:
            if row.get("scores"):
                previous[row["clip"]] = row
        clips = [c for c in clips if c not in previous]
        print(f"[guitarset] resuming: {len(previous)} cached, "
              f"{len(clips)} remaining", flush=True)
    rows = []
    t_all = time.perf_counter()
    for index, clip in enumerate(clips, 1):
        wav_path = args.data_dir / "audio" / f"{clip}{args.audio_tag}.wav"
        jams_path = args.data_dir / "annotations" / f"{clip}.jams"
        if not wav_path.is_file() or not jams_path.is_file():
            print(f"[skip] {clip}: missing files", flush=True)
            continue
        info = sf.info(str(wav_path))
        duration = float(info.frames) / float(info.samplerate)
        gt_notes = load_gt_notes(jams_path)
        record = {"clip": clip, "audio_seconds": round(duration, 3),
                  "gt_notes": len(gt_notes)}
        try:
            t0 = time.perf_counter()
            with wav_path.open("rb") as fh:
                up = requests.post(
                    args.api_base + "/v1/audio/music/upload",
                    files={"file": (wav_path.name, fh, "audio/wav")},
                    timeout=120,
                )
            up.raise_for_status()
            up_json = up.json()
            session = up_json.get("upload_id") or up_json.get("session")
            upload_seconds = time.perf_counter() - t0
            record["upload_seconds"] = round(upload_seconds, 3)
            record["session"] = session
            t1 = time.perf_counter()
            resp = requests.post(
                args.api_base + "/v1/audio/music/transcriptions",
                files={"upload_id": (None, session), "engine": (None, "studio")},
                timeout=args.timeout,
            )
            transcribe_seconds = time.perf_counter() - t1
            record["transcribe_wall_seconds"] = round(transcribe_seconds, 3)
            if resp.status_code != 200:
                record["error"] = f"HTTP {resp.status_code}: {resp.text[:400]}"
                rows.append(record)
                print(f"[guitarset {index}/{len(clips)}] {clip} ERROR {record['error']}", flush=True)
                continue
            session_dir = args.sessions_dir / str(session)
            if not (session_dir / "studio_tracks.json").is_file():
                record["error"] = f"studio_tracks.json missing for {session}"
                rows.append(record)
                continue
            tracks = json.loads((session_dir / "studio_tracks.json").read_text(encoding="utf-8"))
            record["studio_elapsed_seconds"] = tracks.get("elapsed_seconds")
            record["separation_seconds"] = (tracks.get("stems") or {}).get("separation_seconds")
            record["rtf"] = round(duration / max(1e-6, transcribe_seconds), 3)
            record["studio_rtf"] = round(
                duration / max(1e-6, float(record.get("studio_elapsed_seconds") or transcribe_seconds)), 3)
            t2 = time.perf_counter()
            scores, raw_notes, final_notes = eval_one_session(session_dir, gt_notes)
            record["raw_eval_seconds"] = round(time.perf_counter() - t2, 3)
            record["scores"] = scores
            record["counts"] = scores["counts"]
            rows.append(record)
            print(f"[guitarset {index}/{len(clips)}] {clip} {duration:.1f}s wall "
                  f"{transcribe_seconds:.1f}s raw F1={scores['raw']['f1']:.3f} "
                  f"final F1={scores['final']['f1']:.3f}", flush=True)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(record)
            print(f"[guitarset {index}/{len(clips)}] {clip} EXC {record['error']}", flush=True)
    wall = round(time.perf_counter() - t_all, 3)
    if previous:
        # Merge cached evaluated rows with newly evaluated rows; keep the
        # manifest order.
        merged = dict(previous)
        for r in rows:
            if "scores" in r or r["clip"] not in merged:
                merged[r["clip"]] = r
        order = {c: i for i, c in enumerate(manifest["clips"])}
        rows = sorted(merged.values(), key=lambda r: order.get(r["clip"], 10**9))
    evaluated = [r for r in rows if "scores" in r]
    summary = {
        "dataset": "GuitarSet v1.1.0 (audio_mono-mic, JAMS note_midi)",
        "subset": manifest,
        "clips_evaluated": len(evaluated),
        "clips_attempted": len(rows),
        "protocol": {
            "pipeline": "production HTTP API /v1/audio/music/transcriptions?engine=studio",
            "outputs": {
                "raw": "recognized guitar notes before clean_guitar_lane (Basic Pitch guitar stem primary; comb + RMS-validated Ins fallback)",
                "final": "studio_tracks.json lanes.guitar after clean_guitar_lane (UI output)",
            },
            "gt": "all six string note_midi JAMS annotations merged; MIDI pitch rounded to int",
            "metric": "mir_eval onset+pitch F1, onset tol 50 ms, pitch tol 50 cents, offsets ignored",
            "speed": "transcribe_wall_seconds includes SheetSage2 + htdemucs_6s + postprocess; RTF = audio seconds / wall seconds",
            "hardware": "NVIDIA GB10 (CUDA), 20 CPU cores",
        },
        "processing_time": {
            "total_wall_seconds": wall,
            "transcribe_wall_seconds_sum": round(
                sum(r.get("transcribe_wall_seconds", 0) for r in evaluated), 2),
            "transcribe_wall_seconds_mean": round(
                sum(r.get("transcribe_wall_seconds", 0) for r in evaluated) / max(1, len(evaluated)), 2),
            "studio_elapsed_seconds_sum": round(
                sum(float(r.get("studio_elapsed_seconds") or 0) for r in evaluated), 2),
            "separation_seconds_sum": round(
                sum(float(r.get("separation_seconds") or 0) for r in evaluated), 2),
            "audio_seconds_total": round(sum(r["audio_seconds"] for r in evaluated), 2),
            "overall_rtf": round(
                sum(r.get("transcribe_wall_seconds", 0) for r in evaluated) /
                max(1e-6, sum(r["audio_seconds"] for r in evaluated)), 4),
            "per_clip": [
                {k: r.get(k) for k in (
                    "clip", "audio_seconds", "upload_seconds", "transcribe_wall_seconds",
                    "studio_elapsed_seconds", "separation_seconds", "rtf", "studio_rtf", "session")}
                for r in rows
            ],
        },
        "overall": {
            "raw": pool_counts(evaluated, "raw"),
            "final": pool_counts(evaluated, "final"),
        },
        "per_clip": rows,
    }
    write_json(args.out, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_clip"},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
