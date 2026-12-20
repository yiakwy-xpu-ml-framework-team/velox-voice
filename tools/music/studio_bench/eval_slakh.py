#!/usr/bin/env python3
"""VeloxStudio (VeloxVoice `studio` mode) full-pipeline transcription benchmark on Slakh2100 test subset.

Protocol:
  * subset: deterministic 12-track sample of the official Slakh2100 test split
    (subsets/slakh2100_test_subset.json; mix.flac + all_src.mid + metadata.yaml).
  * pipeline: production HTTP API ``/v1/audio/music/upload`` +
    ``/v1/audio/music/transcriptions`` with engine=studio
    (SheetSage2 -> htdemucs_6s -> Basic Pitch guitar/bass/piano, harmonic-comb
    / ByteDance fallback -> TCN drums -> chord/harmony).
  * ground truth: per-source MIDI from all_src.mid + metadata.yaml
    (inst_class Bass/Guitar/Piano/Drums mapped to the studio lanes).
  * evaluated classes: Bass, Guitar, Piano, Drums.  Studio's generated
    accompaniment notes (source=generated-chords) are excluded from
    transcription accuracy; unsupported Slakh instrument classes (organ,
    strings, pads, ...) are not scored.  Drum GM pitches are mapped to the
    five studio lanes (kick 35/36, snare 38/40, closed_hat 42/44,
    open_hat 46, crash 49/57); other GM percussion notes are ignored.
  * metrics: mir_eval note onset+pitch F1 (50 ms onset, 50 cents pitch,
    offsets ignored) per lane, plus micro/macro F1.  Guitar is scored on raw
    recognized notes (lanes.guitar_raw, matching GuitarSet raw); drum
    onset+offset uses each event's stored duration (50 ms).
  * timing: upload seconds, transcription wall seconds, server studio
    elapsed_seconds, audio duration and RTF for every track.
"""
from __future__ import annotations

import argparse

import numpy as np
import json
import sys
import time
from pathlib import Path

import pretty_midi
import requests
import soundfile as sf
import yaml

from .common import (DATA_DIR, RESULT_DIR, ROOT, SUBSET_DIR,  # noqa: E402
                     aggregate_onset_counts, frame_f1, note_prf, write_json)

DRUM_PITCH_TO_LANE = {
    35: "kick", 36: "kick",
    38: "snare", 40: "snare",
    42: "closed_hat", 44: "closed_hat",
    46: "open_hat",
    49: "crash", 57: "crash",
}
LANES = ["piano", "guitar", "bass", "drums"]


def load_metadata(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def map_sources(midi_path: Path, meta_path: Path):
    """Return per-lane GT notes and per-lane info from Slakh metadata + MIDI."""
    meta = load_metadata(meta_path)
    stems = meta.get("stems") or {}
    stem_keys = sorted(stems.keys())
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    instruments = list(pm.instruments)
    assignments = []
    if len(instruments) == len(stem_keys):
        assignments = list(zip(instruments, [stems[k] for k in stem_keys]))
    else:
        # Fallback: match by program number & drum flag.
        used = set()
        for inst in instruments:
            best = None
            for key in stem_keys:
                if key in used:
                    continue
                sm = stems[key] or {}
                if bool(sm.get("is_drum")) == bool(inst.is_drum) and \
                        int(sm.get("program_num", -1)) == int(inst.program):
                    best = key
                    break
            if best is not None:
                used.add(best)
                assignments.append((inst, stems[best]))
            else:
                assignments.append((inst, {}))
    gt = {lane: [] for lane in LANES}
    gt_drums_by_lane = {lane: [] for lane in
                        ("kick", "snare", "closed_hat", "open_hat", "crash")}
    ignored = 0
    for inst, info in assignments:
        inst_class = str((info or {}).get("inst_class") or "").strip().lower()
        is_drum = bool((info or {}).get("is_drum")) or bool(inst.is_drum)
        lane = None
        if is_drum or inst_class in ("drums", "drum"):
            lane = "drums"
        elif "bass" in inst_class:
            lane = "bass"
        elif "guitar" in inst_class:
            lane = "guitar"
        elif "piano" in inst_class or inst_class in ("keyboard", "keys"):
            lane = "piano"
        if lane is None:
            ignored += len(inst.notes)
            continue
        if lane == "drums":
            for n in inst.notes:
                our_lane = DRUM_PITCH_TO_LANE.get(int(n.pitch))
                if our_lane is None:
                    ignored += 1
                    continue
                gt_drums_by_lane[our_lane].append((float(n.start), float(n.end), int(n.pitch)))
            continue
        for n in inst.notes:
            gt[lane].append((float(n.start), float(n.end), float(n.pitch)))
    return gt, gt_drums_by_lane, {
        "sources": len(instruments),
        "ignored_notes": ignored,
        "classes": sorted({
            str((info or {}).get("inst_class") or ("Drums" if (info or {}).get("is_drum") else "?"))
            for _, info in assignments
        }),
    }


def studio_estimate(tracks: dict):
    lanes = tracks.get("lanes") or {}
    out = {lane: [] for lane in ("piano", "guitar", "bass")}
    for lane in ("piano", "guitar", "bass"):
        if lane == "piano":
            rows = list(lanes.get("piano_r") or []) + list(lanes.get("piano_l") or [])
        elif lane == "guitar":
            # Score recognized raw guitar notes (before UI display thinning),
            # matching the GuitarSet raw protocol; fall back to the UI lane
            # for sessions produced before guitar_raw was persisted.
            rows = list(lanes.get("guitar_raw") or lanes.get("guitar") or [])
        else:
            rows = list(lanes.get(lane) or [])
        for r in rows:
            if not isinstance(r, dict):
                continue
            if str(r.get("source") or "").strip().lower() == "generated-chords":
                continue
            try:
                start = float(r.get("start"))
                end = float(r.get("end")) if r.get("end") is not None else start + 0.25
                pitch = float(r.get("pitch"))
            except (TypeError, ValueError):
                continue
            out[lane].append((start, max(start + 0.02, end), pitch))
    drums = {k: [] for k in ("kick", "snare", "closed_hat", "open_hat", "crash")}
    for ev in (tracks.get("drums") or {}).get("events") or []:
        lane = str(ev.get("lane") or "")
        if lane in drums:
            try:
                t = float(ev.get("time", ev.get("start", 0.0)))
                duration = float(ev.get("duration") or 0.05)
            except (TypeError, ValueError):
                continue
            drums[lane].append((t, max(0.02, duration)))
    return out, drums


def evaluate_track(session_dir: Path, midi_path: Path, meta_path: Path):
    tracks = json.loads((session_dir / "studio_tracks.json").read_text(encoding="utf-8"))
    gt, gt_drums, info = map_sources(midi_path, meta_path)
    est, est_drums = studio_estimate(tracks)
    scores = {}
    for lane in ("piano", "guitar", "bass"):
        scores[lane] = note_prf(gt[lane], est[lane], onset_tol=0.05,
                                pitch_tol_cents=50.0, offset_ratio=None)
        scores[lane]["onset_offset"] = note_prf(
            gt[lane], est[lane], onset_tol=0.05, pitch_tol_cents=50.0,
            offset_ratio=0.2)
        scores[lane]["frame"] = frame_f1(
            gt[lane], est[lane], hop=0.01, pitch_min=21, pitch_max=108)
    drum_scores = {}
    for lane in ("kick", "snare", "closed_hat", "open_hat", "crash"):
        ref = [(a, b, 0.0) for a, b, _ in gt_drums[lane]]
        est_notes = [(t, t + dur, 0.0) for t, dur in est_drums[lane]]
        drum_scores[lane] = note_prf(ref, est_notes, onset_tol=0.05,
                                     pitch_tol_cents=50.0, offset_ratio=None)
    # drums aggregate as a 5-class lane: pool TP/FP/FN via pitch=class id
    ref_all = []
    est_all = []
    for idx, lane in enumerate(("kick", "snare", "closed_hat", "open_hat", "crash")):
        ref_all.extend((a, b, float(idx)) for a, b, _ in gt_drums[lane])
        est_all.extend((t, t + dur, float(idx)) for t, dur in est_drums[lane])
    scores["drums"] = note_prf(ref_all, est_all, onset_tol=0.05,
                               pitch_tol_cents=50.0, offset_ratio=None)
    scores["drums"]["per_lane"] = drum_scores
    scores["drums"]["onset_offset"] = note_prf(
        ref_all, est_all, onset_tol=0.05, pitch_tol_cents=50.0,
        offset_ratio=0.2)
    scores["drums"]["frame"] = frame_f1(
        ref_all, est_all, hop=0.01, pitch_min=0, pitch_max=4)
    boundary_counts = {
        lane: {"tp": scores[lane]["tp"], "fp": scores[lane]["fp"],
               "fn": scores[lane]["fn"]}
        for lane in LANES
    }
    return scores, boundary_counts, info


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench_studio.py slakh")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "slakh")
    ap.add_argument("--subset", type=Path,
                    default=SUBSET_DIR / "slakh2100_test_subset.json")
    ap.add_argument("--sessions-dir", type=Path,
                    default=ROOT / "output" / "music_sessions")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, default=RESULT_DIR / "slakh2100.json")
    ap.add_argument("--tracks", default="")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args(argv)

    manifest = json.loads(args.subset.read_text(encoding="utf-8"))
    tracks = manifest["tracks"]
    if args.tracks:
        wanted = {t.strip() for t in args.tracks.split(",") if t.strip()}
        tracks = [t for t in tracks if t in wanted]

    rows = []
    all_counts = {lane: [] for lane in LANES}
    t_all = time.perf_counter()
    for index, tid in enumerate(tracks, 1):
        track_dir = args.data_dir / tid
        mix = track_dir / "mix.flac"
        midi = track_dir / "all_src.mid"
        meta = track_dir / "metadata.yaml"
        if not (mix.is_file() and midi.is_file() and meta.is_file()):
            print(f"[skip] {tid}: missing subset files", flush=True)
            continue
        info = sf.info(str(mix))
        duration = float(info.frames) / float(info.samplerate)
        record = {"track": tid, "audio_seconds": round(duration, 3)}
        try:
            t0 = time.perf_counter()
            with mix.open("rb") as fh:
                up = requests.post(
                    args.api_base + "/v1/audio/music/upload",
                    files={"file": (f"slakh_{tid}.flac", fh, "audio/flac")},
                    timeout=120,
                )
            up.raise_for_status()
            upload_payload = up.json()
            session = upload_payload.get("upload_id") or upload_payload.get("session")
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
                print(f"[slakh {index}/{len(tracks)}] {tid} ERROR {record['error']}", flush=True)
                continue
            payload = resp.json()
            record["api_processing"] = payload.get("processing")
            session_dir = args.sessions_dir / str(session)
            tracks_json = session_dir / "studio_tracks.json"
            if not tracks_json.is_file():
                record["error"] = f"studio_tracks.json missing for {session}"
                rows.append(record)
                print(f"[slakh {index}/{len(tracks)}] {tid} ERROR {record['error']} "
                      f"(check --sessions-dir)", flush=True)
                continue
            tracks_data = json.loads(tracks_json.read_text(encoding="utf-8"))
            record["studio_elapsed_seconds"] = tracks_data.get("elapsed_seconds")
            stems_meta = tracks_data.get("stems") or {}
            record["separation_seconds"] = stems_meta.get("separation_seconds")
            scores, counts, gt_info = evaluate_track(session_dir, midi, meta)
            record["gt"] = gt_info
            record["scores"] = scores
            record["rtf"] = round(duration / max(1e-6, transcribe_seconds), 3)
            record["studio_rtf"] = round(
                duration / max(1e-6, float(record.get("studio_elapsed_seconds") or transcribe_seconds)), 3)
            rows.append(record)
            for lane in LANES:
                all_counts[lane].append({
                    "tp": scores[lane]["tp"], "fp": scores[lane]["fp"],
                    "fn": scores[lane]["fn"],
                })
            print(f"[slakh {index}/{len(tracks)}] {tid} {duration:.1f}s audio "
                  f"wall {transcribe_seconds:.1f}s "
                  f"F1 " + " ".join(f"{lane}={scores[lane]['f1']:.3f}" for lane in LANES),
                  flush=True)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(record)
            print(f"[slakh {index}/{len(tracks)}] {tid} EXC {record['error']}", flush=True)
    total_wall = round(time.perf_counter() - t_all, 3)
    evaluated = [r for r in rows if "scores" in r]
    summary = {
        "dataset": "Slakh2100 test split (deterministic 12-track subset)",
        "subset": manifest,
        "tracks_evaluated": len(evaluated),
        "tracks_attempted": len(rows),
        "protocol": {
            "pipeline": "production HTTP API /v1/audio/music/transcriptions?engine=studio "
                        "(SheetSage2 + htdemucs_6s + Basic Pitch on guitar/bass/piano stems "
                        "(harmonic-comb/ByteDance fallback) + TCN drums + chord/harmony)",
            "outputs": "guitar scored on raw recognized notes (lanes.guitar_raw); piano/bass "
                       "recognized notes; drums onset+offset uses event duration (50 ms)",
            "supported_classes": LANES,
            "excluded": [
                "studio generated accompaniment (source=generated-chords)",
                "unsupported Slakh instrument classes outside Piano/Guitar/Bass/Drums",
                "unmapped GM percussion pitches outside kick/snare/closed_hat/open_hat/crash",
            ],
            "notes_metric": "mir_eval onset+pitch F1, onset tol 50 ms, pitch tol 50 cents, offsets ignored",
            "onset_offset_metric": "mir_eval onset+pitch+offset F1 (offset ratio 0.2)",
            "frame_metric": "10 ms frame-level multi-pitch F1 (MIDI 21..108 for pitched lanes, lane id 0..4 for drums)",
            "drums_metric": "same note F1 with drum lane as pitch class; per_lane scores also reported",
            "speed": "transcribe_wall_seconds includes upload->SheetSage2->Demucs->postprocess->response; "
                     "RTF = audio seconds / wall seconds; studio_elapsed_seconds is server studio bundle elapsed",
            "hardware": "NVIDIA GB10 (CUDA), 20 CPU cores",
        },
        "processing_time": {
            "total_wall_seconds": total_wall,
            "transcribe_wall_seconds_sum": round(sum(r.get("transcribe_wall_seconds", 0) for r in evaluated), 2),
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
            "per_track": [
                {k: r.get(k) for k in (
                    "track", "audio_seconds", "upload_seconds", "transcribe_wall_seconds",
                    "studio_elapsed_seconds", "separation_seconds", "rtf", "studio_rtf", "session")}
                for r in rows
            ],
        },
        "overall": aggregate_onset_counts(all_counts),
        "per_track": rows,
    }
    # pooled per-lane P/R/F1 from counts
    lane_pool = {}
    for lane in LANES:
        tp = sum(c["tp"] for c in all_counts[lane])
        fp = sum(c["fp"] for c in all_counts[lane])
        fn = sum(c["fn"] for c in all_counts[lane])
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        lane_pool[lane] = {"precision": round(p, 5), "recall": round(r, 5),
                           "f1": round(f1, 5), "tp": tp, "fp": fp, "fn": fn}
    summary["overall"]["by_lane"] = lane_pool
    summary["overall"]["macro_f1"] = round(
        float(sum(v["f1"] for v in lane_pool.values()) / len(lane_pool)), 5)
    # Additional Phase-0 metrics: onset+offset F1 (pooled) and frame F1 (mean).
    onset_offset_by_lane = {}
    frame_by_lane = {}
    for lane in LANES:
        tp = fp = fn = 0
        for r in evaluated:
            sc = ((r.get("scores") or {}).get(lane) or {}).get("onset_offset") or {}
            tp += int(sc.get("tp", 0)); fp += int(sc.get("fp", 0)); fn += int(sc.get("fn", 0))
        p = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
        onset_offset_by_lane[lane] = {
            "precision": round(p, 5), "recall": round(rec, 5),
            "f1": round(f1, 5), "tp": tp, "fp": fp, "fn": fn,
        }
        frame_vals = [
            ((r.get("scores") or {}).get(lane) or {}).get("frame", {}).get("frame_f1")
            for r in evaluated
        ]
        frame_vals = [float(v) for v in frame_vals if v is not None]
        frame_by_lane[lane] = {
            "mean_f1": round(float(np.mean(frame_vals)), 5) if frame_vals else None,
            "median_f1": round(float(np.median(frame_vals)), 5) if frame_vals else None,
        }
    summary["overall"]["onset_offset_by_lane"] = onset_offset_by_lane
    summary["overall"]["frame_by_lane"] = frame_by_lane
    summary["overall"]["onset_offset_macro_f1"] = round(
        float(np.mean([v["f1"] for v in onset_offset_by_lane.values()])), 5)
    _frame_means = [v["mean_f1"] for v in frame_by_lane.values()
                    if v.get("mean_f1") is not None]
    summary["overall"]["frame_macro_f1"] = (
        round(float(np.mean(_frame_means)), 5) if _frame_means else None)
    write_json(args.out, summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_track",)},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
