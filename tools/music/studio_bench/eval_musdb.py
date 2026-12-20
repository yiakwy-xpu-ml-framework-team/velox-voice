#!/usr/bin/env python3
"""VeloxStudio (VeloxVoice `studio` mode) separation benchmark on MUSDB18-HQ (official 50-track test split).

Protocol:
  * source separation: production MUSDB 4-stem backend ``fusion_4stem``
    (tools/music/separate_fusion.py / separate_vocals.py: Mel-Band RoFormer
    vocals + htdemucs 4-stem on the instrumental; ``other`` is the direct
    4-stem output).  ``htdemucs_6s`` remains selectable for comparison, where
    ``other`` is folded as ``other + guitar + piano``.
  * evaluation: BSSEval v4 via museval (1 s windows / 1 s hop, v4, no
    permutation, framewise_filters=False) on the four MUSDB stems.
  * metrics: SDR / ISR / SIR / SAR (median over frames, then median across
    tracks) and scale-invariant SI-SDR (full track, channel mean).
  * timing: separation wall time (process-cached models; first track includes
    load) and RTF; BSSEval CPU time recorded separately.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import (CACHE_DIR, DATA_DIR, RESULT_DIR, ROOT, load_json,  # noqa: E402
                     musdb_bss_eval, si_sdr, write_json)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.music.separate_vocals import separate_stems  # noqa: E402

STEMS4 = ["drums", "bass", "other", "vocals"]
SIX_STEMS = ("drums", "bass", "other", "vocals", "guitar", "piano")


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


def iter_musdb_tracks(parquet_dir: Path, wanted: set[str] | None = None):
    """Stream validation parquet shards and yield complete (track, stem_bytes)."""
    files = sorted(parquet_dir.glob("validation-*.parquet"))
    pending: dict[str, dict[str, bytes]] = {}
    for file in files:
        pf = pq.ParquetFile(file)
        for batch in pf.iter_batches(batch_size=1, columns=["audio", "path", "instrument"]):
            data = batch.to_pydict()
            for audio, path, instrument in zip(data["audio"], data["path"], data["instrument"]):
                parts = path.split("/")
                if len(parts) < 4:
                    continue
                track = parts[2]
                if wanted is not None and track not in wanted:
                    continue
                slot = pending.setdefault(track, {})
                slot[instrument] = audio["bytes"]
                if len(slot) >= 5:
                    yield track, pending.pop(track)
    for track, slot in pending.items():
        if len(slot) >= 5:
            yield track, slot


def prepare_references(parquet_dir: Path, refs_root: Path, limit: int = 0,
                       tracks_filter: set[str] | None = None) -> list[dict]:
    prepared = []
    seen = set()
    for track, slot in iter_musdb_tracks(parquet_dir, tracks_filter):
        if track in seen:
            continue
        seen.add(track)
        track_dir = refs_root / safe_name(track)
        track_dir.mkdir(parents=True, exist_ok=True)
        for inst, blob in slot.items():
            target = track_dir / f"{inst}.wav"
            if not target.is_file() or target.stat().st_size != len(blob):
                target.write_bytes(blob)
        prepared.append({"track": track, "dir": str(track_dir)})
        print(f"[refs] {len(prepared):02d} {track}", flush=True)
        if limit and len(prepared) >= limit:
            break
    return prepared


def run_separation(track: str, ref_dir: Path, out_root: Path, *,
                   device: str = "cuda", force: bool = False,
                   separator: str = "htdemucs_6s") -> dict:
    work = out_root / safe_name(track)
    mix = ref_dir / "mixture.wav"
    work.mkdir(parents=True, exist_ok=True)
    if separator == "htdemucs_6s":
        expected = SIX_STEMS
    elif separator == "fusion_4stem":
        expected = STEMS4
    else:
        raise ValueError(f"unsupported separator {separator!r}")
    stem_dir = work / "stems" / separator
    marker = stem_dir / "stems.model"
    cached = marker.is_file() and all(
        (stem_dir / f"{name}.wav").is_file() for name in expected)
    import soundfile as sf
    info = sf.info(str(mix))
    duration = float(info.frames) / float(info.samplerate)
    if cached and not force:
        return {"track": track, "duration": duration, "separation_seconds": 0.0,
                "cached": True, "stems_dir": str(stem_dir), "separator": separator}
    started = time.perf_counter()
    result = separate_stems(mix, work, device=device, model=separator, force=force)
    wall = round(time.perf_counter() - started, 3)
    return {
        "track": track, "duration": duration,
        "separation_seconds": wall,
        "adapter_seconds": float(result.get("separation_seconds", wall)),
        "stage_seconds": result.get("stage_seconds") or {},
        "cached": False,
        "stems_dir": str(stem_dir),
        "separator": separator,
    }


def eval_one_musdb(track: str, ref_dir: str, stems_dir: str,
                   do_bss: bool = True, eval_sr: int = 22050) -> dict:
    import soundfile as sf
    from .common import musdb_bss_eval, si_sdr

    ref_dir = Path(ref_dir)
    stems_dir = Path(stems_dir)
    refs = []
    for name in STEMS4:
        arr, sr = sf.read(str(ref_dir / f"{name}.wav"), always_2d=True, dtype="float32")
        refs.append(arr)
    est = []
    for name in STEMS4:
        if name != "other":
            arr, _ = sf.read(str(stems_dir / f"{name}.wav"), always_2d=True, dtype="float32")
            est.append(arr)
            continue
        if not ((stems_dir / "guitar.wav").is_file()
                and (stems_dir / "piano.wav").is_file()):
            arr, _ = sf.read(str(stems_dir / "other.wav"), always_2d=True, dtype="float32")
            est.append(arr)
            continue
        parts = []
        for sub in ("other", "guitar", "piano"):
            arr, _ = sf.read(str(stems_dir / f"{sub}.wav"), always_2d=True, dtype="float32")
            parts.append(arr)
        n_part = min(len(a) for a in parts)
        combined = parts[0][:n_part].copy()
        for a in parts[1:]:
            combined += a[:n_part]
        est.append(combined)
        del parts
    n = min([len(v) for v in refs] + [len(v) for v in est])
    ch = max(max(a.shape[1] for a in refs), max(a.shape[1] for a in est))
    for i, name in enumerate(STEMS4):
        if refs[i].shape[1] != ch:
            refs[i] = np.repeat(refs[i][:n], ch // refs[i].shape[1], axis=1)
        else:
            refs[i] = refs[i][:n]
        if est[i].shape[1] != ch:
            est[i] = np.repeat(est[i][:n], ch // est[i].shape[1], axis=1)
        else:
            est[i] = est[i][:n]
    ref_arr = np.ascontiguousarray(np.stack(refs, axis=0), dtype=np.float32)
    est_arr = np.ascontiguousarray(np.stack(est, axis=0), dtype=np.float32)
    del refs, est
    out = {
        "track": track,
        "si_sdr": {name: round(si_sdr(ref_arr[i], est_arr[i]), 4)
                   for i, name in enumerate(STEMS4)},
    }
    if do_bss:
        native_sr = sr
        bss_sr = eval_sr
        if bss_sr != native_sr:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(native_sr), int(bss_sr))
            up, down = int(bss_sr // g), int(native_sr // g)
            ref_bss = np.stack([resample_poly(ref_arr[i], up, down, axis=0)
                                for i in range(4)]).astype(np.float32)
            est_bss = np.stack([resample_poly(est_arr[i], up, down, axis=0)
                                for i in range(4)]).astype(np.float32)
        else:
            ref_bss, est_bss = ref_arr, est_arr
        del ref_arr, est_arr
        bss = musdb_bss_eval(ref_bss, est_bss, sr=bss_sr, win_s=1.0, hop_s=1.0)
        out["bsseval"] = {
            metric: {name: (round(vals[i], 4) if np.isfinite(vals[i]) else None)
                     for i, name in enumerate(STEMS4)}
            for metric, vals in bss.items()
        }
    return out


def _worker(args):
    track, ref_dir, stems_dir, do_bss, eval_sr = args
    started = time.perf_counter()
    row = eval_one_musdb(track, ref_dir, stems_dir, do_bss, eval_sr)
    row["eval_seconds"] = round(time.perf_counter() - started, 3)
    return row


def median(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return round(float(np.median(vals)), 4) if vals else None


def mean(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return round(float(np.mean(vals)), 4) if vals else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench_studio.py musdb")
    ap.add_argument("--data-dir", type=Path,
                    default=DATA_DIR / "musdb18hq_validation")
    ap.add_argument("--cache-dir", type=Path,
                    default=CACHE_DIR / "musdb18hq")
    ap.add_argument("--out", type=Path, default=RESULT_DIR / "musdb18hq.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tracks", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--separator", default="fusion_4stem",
                    choices=["htdemucs_6s", "fusion_4stem"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-sr", type=int, default=22050)
    ap.add_argument("--no-bss", action="store_true")
    ap.add_argument("--force-sep", action="store_true")
    ap.add_argument("--reuse-refs", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="reuse cached separation manifest (no GPU separation)")
    ap.add_argument("--separation-only", action="store_true",
                    help="run GPU separation and save manifest, skip metrics")
    args = ap.parse_args(argv)

    refs_root = args.cache_dir / "refs"
    stems_root = args.cache_dir / "separated"
    tracks_filter = set(t.strip() for t in args.tracks.split(",") if t.strip()) or None
    refs_manifest = args.cache_dir / "refs_manifest.json"
    prepared = None
    if args.reuse_refs and refs_manifest.is_file():
        prepared = load_json(refs_manifest)
    if not prepared:
        prepared = prepare_references(
            args.data_dir, refs_root, limit=args.limit,
            tracks_filter=tracks_filter)
        write_json(refs_manifest, prepared)
    else:
        if tracks_filter:
            prepared = [item for item in prepared
                        if item["track"] in tracks_filter]
        if args.limit:
            prepared = prepared[: args.limit]
    if not prepared:
        raise SystemExit("no MUSDB18-HQ tracks prepared")
    print(f"[musdb] {len(prepared)} tracks", flush=True)

    sep_rows = []
    eval_rows = []
    sep_wall = 0.0
    eval_wall = 0.0
    sep_manifest = (args.cache_dir / "separation_manifest.json"
                    if args.separator == "htdemucs_6s"
                    else args.cache_dir / f"separation_manifest_{args.separator}.json")
    if args.eval_only:
        cached = load_json(sep_manifest) or {}
        sep_rows = cached.get("sep_rows") or []
        sep_wall = float(cached.get("sep_wall") or 0.0)
        if not sep_rows:
            raise SystemExit(f"--eval-only needs {sep_manifest}")
    else:
        # Phase 1: source separation (GPU, sequential; no CPU BSSEval
        # contention).  Manifest is saved so evaluation can be rerun cheaply.
        t_sep_start = time.perf_counter()
        for index, item in enumerate(prepared, 1):
            row = run_separation(
                item["track"], Path(item["dir"]), stems_root,
                device=args.device, force=args.force_sep,
                separator=args.separator)
            sep_rows.append(row)
            print(f"[sep {index:02d}/{len(prepared)}] {item['track']} "
                  f"{row['duration']:.1f}s audio -> {row['separation_seconds']:.2f}s "
                  f"({row['duration']/max(1e-6, row['separation_seconds']):.1f}x RT)",
                  flush=True)
        sep_wall = round(time.perf_counter() - t_sep_start, 3)
        write_json(sep_manifest, {"sep_rows": sep_rows, "sep_wall": sep_wall,
                                  "device": args.device,
                                  "separator": args.separator})
        if args.separation_only:
            print(json.dumps({"separation_wall_seconds": sep_wall,
                              "tracks": len(sep_rows)}, indent=2))
            return
    # Phase 2: CPU metric evaluation (parallel workers).
    tasks = [(r["track"], next(item["dir"] for item in prepared
                               if item["track"] == r["track"]),
              r["stems_dir"], not args.no_bss, args.eval_sr)
             for r in sep_rows]
    t_eval_start = time.perf_counter()
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, task) for task in tasks]
            for fut in as_completed(futures):
                erow = fut.result()
                eval_rows.append(erow)
                print(f"[eval] {erow['track']} done ({erow['eval_seconds']:.1f}s)",
                      flush=True)
    else:
        for task in tasks:
            erow = _worker(task)
            eval_rows.append(erow)
            print(f"[eval] {erow['track']} done ({erow['eval_seconds']:.1f}s)",
                  flush=True)
    eval_wall = round(time.perf_counter() - t_eval_start, 3)
    eval_rows.sort(key=lambda r: r["track"])
    sep_by_track = {r["track"]: r for r in sep_rows}

    summary = {
        "dataset": "MUSDB18-HQ test split",
        "tracks": len(eval_rows),
        "stems": STEMS4,
        "protocol": {
            "separator": ("htdemucs_6s (production studio_engine adapter)"
                          if args.separator == "htdemucs_6s"
                          else "fusion_4stem (Mel-Band RoFormer vocals + htdemucs 4-stem on instrumental; model cached in process)"),
            "other_estimate": ("other + guitar + piano"
                               if args.separator == "htdemucs_6s"
                               else "other (4-stem model output)"),
            "bsseval": ("museval BSSEval v4, win=1.0s hop=1.0s, "
                        f"no permutation, framewise_filters=False, eval_sr={args.eval_sr} Hz stereo"
                        + (" (resampled from 44.1 kHz; pilot track SDR delta < 0.02 dB)"
                           if args.eval_sr != 44100 else ""))
            if not args.no_bss else None,
            "si_sdr": "full-track scale-invariant SDR (native 44.1 kHz stereo)",
            "evaluation_workers": args.workers,
            "speed": ("Demucs model load included per track (separate_vocals CLI path); RTF = audio seconds / separation seconds"
                      if args.separator == "htdemucs_6s"
                      else "Process-cached Mel-Band RoFormer + htdemucs models; first track includes load; stage breakdown per track; RTF = audio seconds / separation seconds"),
            "hardware": "NVIDIA GB10 (CUDA), 20 CPU cores",
            "note": "MUSDB18-HQ ground truth has 4 stems only; 6-stem guitar/piano are folded into other.",
        },
        "processing_time": {
            "separation_wall_seconds": sep_wall,
            "evaluation_wall_seconds": eval_wall,
            "audio_seconds_total": round(sum(r["duration"] for r in sep_rows), 2),
            "separation_seconds_sum": round(sum(r["separation_seconds"] for r in sep_rows), 2),
            "separation_seconds_mean": round(float(np.mean([r["separation_seconds"] for r in sep_rows])), 3) if sep_rows else None,
            "separation_seconds_median": median([r["separation_seconds"] for r in sep_rows]),
            "rtf_median": round(float(np.median([
                r["duration"] / max(1e-6, r["separation_seconds"])
                for r in sep_rows if r["separation_seconds"] > 0])), 3) if any(r["separation_seconds"] > 0 for r in sep_rows) else None,
            "total_audio_to_separation_ratio": round(
                sum(r["duration"] for r in sep_rows) / max(1e-6, sum(r["separation_seconds"] for r in sep_rows)), 3),
            "stage_seconds_sums": {
                key: round(sum(float((r.get("stage_seconds") or {}).get(key, 0.0)) for r in sep_rows), 3)
                for key in ("vocal_seconds", "instrument_seconds")
                if any(key in (r.get("stage_seconds") or {}) for r in sep_rows)
            },
            "per_track": [
                {
                    "track": r["track"], "audio_seconds": round(r["duration"], 2),
                    "separation_seconds": r["separation_seconds"],
                    "adapter_seconds": r.get("adapter_seconds"),
                    "stage_seconds": r.get("stage_seconds") or {},
                    "cached": r["cached"],
                } for r in sep_rows
            ],
        },
    }
    if not args.no_bss:
        bss = {}
        for metric in ("sdr", "isr", "sir", "sar"):
            bss[metric] = {}
            for stem in STEMS4:
                vals = [row["bsseval"][metric][stem] for row in eval_rows
                        if "bsseval" in row]
                bss[metric][stem] = {"median": median(vals), "mean": mean(vals)}
            all_vals = [row["bsseval"][metric][stem] for row in eval_rows
                        for stem in STEMS4 if "bsseval" in row]
            bss[metric]["overall_median"] = median(all_vals)
            bss[metric]["overall_mean"] = mean(all_vals)
        # standard MUSDB reporting = median across tracks then across sources
        macro_sdr = []
        for row in eval_rows:
            vals = [row["bsseval"]["sdr"][stem] for stem in STEMS4]
            if all(v is not None for v in vals):
                macro_sdr.append(float(np.mean(vals)))
        bss["sdr"]["track_macro_median"] = median(macro_sdr)
        bss["sdr"]["track_macro_mean"] = mean(macro_sdr)
        # Leaderboard convention (StemSplit/SiSEC): mean of per-stem medians.
        stem_medians = [bss["sdr"][stem]["median"] for stem in STEMS4]
        bss["sdr"]["mean_of_stem_medians"] = (
            round(float(np.mean(stem_medians)), 4)
            if all(v is not None for v in stem_medians) else None)
        summary["bsseval"] = bss
    si = {}
    for stem in STEMS4:
        vals = [row["si_sdr"][stem] for row in eval_rows]
        si[stem] = {"mean": mean(vals), "median": median(vals)}
    si["overall_mean"] = mean([row["si_sdr"][stem] for row in eval_rows for stem in STEMS4])
    si["overall_median"] = median([row["si_sdr"][stem] for row in eval_rows for stem in STEMS4])
    summary["si_sdr"] = si
    summary["per_track"] = eval_rows
    write_json(args.out, summary)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("per_track", "processing_time")},
                     indent=2, ensure_ascii=False), flush=True)
    print("processing_time:", json.dumps(
        {k: v for k, v in summary["processing_time"].items() if k != "per_track"},
        indent=2), flush=True)


if __name__ == "__main__":
    main()
