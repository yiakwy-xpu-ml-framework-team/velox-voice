#!/usr/bin/env python3
"""VeloxStudio (VeloxVoice `studio` mode) drum transcription benchmark on IDMT-SMT-Drums v2.

Protocol:
  * input: the 94 annotated MIX recordings in IDMT-SMT-DRUMS-V2/audio
    (RealDrum02_00_MIX.wav is missing from the archive and skipped).
  * algorithm: production drum transcription path
    ``studio_engine.transcribe_drum_stem(audio, out_dir=None, bpm=None)``
    (TCN onset model + postprocess bleed/dedupe/weak filter).
  * ground truth: XML annotation events (KD / SD / HH).
  * metric: onset F1 with 50 ms tolerance, greedy one-to-one per class.
    Our closed_hat + open_hat + crash lanes are merged into the single HH
    class because IDMT-SMT-Drums only annotates kick / snare / hi-hat.
  * timing: per-file transcription seconds, total wall, RTF.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .common import (DATA_DIR, RESULT_DIR, ROOT,  # noqa: E402
                     aggregate_onset_counts, bootstrap_micro_f1, onset_prf,
                     write_json)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from veloxvoice.audio.music import studio_engine  # noqa: E402

BASE = DATA_DIR / "idmt_drums" / "IDMT-SMT-DRUMS-V2"
CLASS_MAP = {"KD": "kick", "SD": "snare", "HH": "hh"}


def family_of(stem: str) -> str:
    for prefix in ("WaveDrum", "RealDrum", "TechnoDrum"):
        if stem.startswith(prefix):
            return prefix
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench_studio.py idmt")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, default=RESULT_DIR / "idmt_drums.json")
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args(argv)

    xml_files = sorted(glob.glob(str(args.base / "annotation_xml" / "*.xml")))
    rows = []
    counts_by_class = {"kick": [], "snare": [], "hh": []}
    family_counts = {fam: {"kick": [], "snare": [], "hh": []}
                     for fam in ("WaveDrum", "RealDrum", "TechnoDrum")}
    t_all = time.perf_counter()
    audio_seconds = 0.0
    for index, xml_path in enumerate(xml_files, 1):
        root = ET.parse(xml_path).getroot()
        audio_name = root.findtext(".//audioFileName")
        wav_path = args.base / "audio" / str(audio_name)
        stem = Path(xml_path).stem
        if not wav_path.is_file():
            print(f"[skip] {stem}: audio missing ({audio_name})", flush=True)
            continue
        ref = {"kick": [], "snare": [], "hh": []}
        for event in root.findall(".//transcription/event"):
            inst = (event.findtext("instrument") or "").strip()
            cls = CLASS_MAP.get(inst)
            if not cls:
                continue
            try:
                ref[cls].append(float(event.findtext("onsetSec")))
            except (TypeError, ValueError):
                continue
        try:
            import soundfile as sf
            info = sf.info(str(wav_path))
            dur = float(info.frames) / float(info.samplerate)
            audio_seconds += dur
        except Exception:
            dur = None
        t0 = time.perf_counter()
        try:
            res = studio_engine.transcribe_drum_stem(
                wav_path, out_dir=None, bpm=None, duration=dur)
            elapsed = round(time.perf_counter() - t0, 4)
            events = res.get("events") or []
            lanes = {k: [] for k in ("kick", "snare", "hh")}
            for ev in events:
                lane = str(ev.get("lane") or "")
                when = float(ev.get("time", 0.0))
                if lane == "kick":
                    lanes["kick"].append(when)
                elif lane == "snare":
                    lanes["snare"].append(when)
                elif lane in ("closed_hat", "open_hat", "crash"):
                    lanes["hh"].append(when)
            error = None
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            events = []
            lanes = {"kick": [], "snare": [], "hh": []}
            error = f"{type(exc).__name__}: {exc}"
        fam = family_of(stem)
        scores = {cls: onset_prf(ref[cls], lanes[cls], tol=args.tol)
                  for cls in ("kick", "snare", "hh")}
        for cls, score in scores.items():
            counts_by_class[cls].append(score)
            if fam in family_counts:
                family_counts[fam][cls].append(score)
        rows.append({
            "file": stem,
            "family": fam,
            "audio_seconds": round(dur, 3) if dur else None,
            "processing_seconds": elapsed,
            "events": len(events),
            "ref_counts": {cls: len(ref[cls]) for cls in ref},
            "est_counts": {cls: len(lanes[cls]) for cls in lanes},
            "scores": scores,
            "error": error,
        })
        if index % 10 == 0 or index == len(xml_files):
            print(f"[idmt {index}/{len(xml_files)}] {stem} "
                  f"{elapsed:.3f}s", flush=True)
    wall = round(time.perf_counter() - t_all, 3)
    summary = {
        "dataset": "IDMT-SMT-Drums v2 (annotated MIX tracks)",
        "protocol": {
            "algorithm": "studio_engine.transcribe_drum_stem (TCN onset model + postprocess; no bpm/duration prior)",
            "classes": "kick / snare / hi-hat (closed_hat + open_hat + crash merged to hh)",
            "tolerance_seconds": args.tol,
            "metric": "onset precision / recall / F1 (greedy one-to-one)",
        },
        "files_evaluated": len(rows),
        "processing_time": {
            "total_wall_seconds": wall,
            "processing_seconds_sum": round(sum(r["processing_seconds"] for r in rows), 3),
            "processing_seconds_mean": round(
                sum(r["processing_seconds"] for r in rows) / max(1, len(rows)), 4),
            "processing_seconds_median": round(float(
                sorted(r["processing_seconds"] for r in rows)[len(rows) // 2]), 4) if rows else None,
            "audio_seconds_total": round(audio_seconds, 2),
            "rtf_mean": round(
                sum(r["processing_seconds"] for r in rows) /
                max(1e-6, sum(r["audio_seconds"] or 0 for r in rows)), 5),
        },
        "overall": aggregate_onset_counts(counts_by_class),
        "by_family": {
            fam: aggregate_onset_counts(data)
            for fam, data in family_counts.items() if any(data.values())
        },
        "per_file": rows,
    }
    summary["overall"]["confidence_intervals"] = bootstrap_micro_f1(
        [r for r in rows if r.get("scores")], class_names=("kick", "snare", "hh"),
    )
    for fam in ("WaveDrum", "RealDrum", "TechnoDrum"):
        fam_rows = [r for r in rows if r.get("family") == fam and r.get("scores")]
        if fam_rows:
            summary["by_family"][fam]["confidence_intervals"] = bootstrap_micro_f1(
                fam_rows, class_names=("kick", "snare", "hh"),
            )
    write_json(args.out, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_file"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
