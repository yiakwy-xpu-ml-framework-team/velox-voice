"""Shared metrics and utilities for the VeloxVoice VeloxStudio benchmark suite."""
from __future__ import annotations

import json
import math
import os
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = ROOT / "benchmark" / "accuracy" / "studio"
DATA_DIR = BENCH_DIR / "data"
CACHE_DIR = BENCH_DIR / "cache"
SUBSET_DIR = BENCH_DIR / "subsets"
RESULT_DIR = BENCH_DIR / "results"
BASELINE_PATH = BENCH_DIR / "baseline_reference.json"
CHART_PATH = BENCH_DIR / "accuracy_benchmark.png"


@contextmanager
def timer():
    started = time.perf_counter()
    holder = {"seconds": 0.0}
    try:
        yield holder
    finally:
        holder["seconds"] = round(time.perf_counter() - started, 3)


def midi_to_hz(midi):
    return 440.0 * np.power(2.0, (np.asarray(midi, dtype=np.float64) - 69.0) / 12.0)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def note_prf(
    ref_notes: Iterable[tuple[float, float, float]],
    est_notes: Iterable[tuple[float, float, float]],
    *,
    onset_tol: float = 0.05,
    pitch_tol_cents: float = 50.0,
    offset_ratio: float | None = None,
) -> dict:
    """Note onset+pitch P/R/F1 via mir_eval (notes as (onset, offset, MIDI))."""
    from mir_eval import transcription as mt

    ref = [(float(a), max(float(a) + 0.02, float(b)), float(c))
           for a, b, c in ref_notes if math.isfinite(float(a)) and math.isfinite(float(c))]
    est = [(float(a), max(float(a) + 0.02, float(b)), float(c))
           for a, b, c in est_notes if math.isfinite(float(a)) and math.isfinite(float(c))]
    if not ref and not est:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "ref": 0, "est": 0, "tp": 0, "fp": 0, "fn": 0}
    if not ref or not est:
        p = 0.0 if est else 1.0
        r = 0.0 if ref else 1.0
        f1 = 0.0
        matched = 0
        return {"precision": p, "recall": r, "f1": f1,
                "ref": len(ref), "est": len(est), "tp": 0,
                "fp": len(est), "fn": len(ref)}
    ref_intervals = np.asarray([[a, b] for a, b, _ in ref], dtype=np.float64)
    est_intervals = np.asarray([[a, b] for a, b, _ in est], dtype=np.float64)
    ref_pitches = midi_to_hz([c for _, _, c in ref])
    est_pitches = midi_to_hz([c for _, _, c in est])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        precision, recall, f1, _ = mt.precision_recall_f1_overlap(
            ref_intervals, ref_pitches, est_intervals, est_pitches,
            onset_tolerance=onset_tol, pitch_tolerance=pitch_tol_cents,
            offset_ratio=offset_ratio,
        )
    # Maximum matching gives exact TP for report counts.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matches = mt.match_notes(
            ref_intervals, ref_pitches, est_intervals, est_pitches,
            onset_tolerance=onset_tol, pitch_tolerance=pitch_tol_cents,
            offset_ratio=offset_ratio,
        )
    tp = len(matches)
    return {
        "precision": round(float(precision), 5),
        "recall": round(float(recall), 5),
        "f1": round(float(f1), 5),
        "ref": len(ref), "est": len(est), "tp": tp,
        "fp": len(est) - tp, "fn": len(ref) - tp,
    }


def onset_prf(ref_times: Iterable[float], est_times: Iterable[float],
              tol: float = 0.05) -> dict:
    """Greedy one-to-one onset matching (used for drum hits)."""
    ref = sorted(float(t) for t in ref_times if math.isfinite(float(t)))
    est = sorted(float(t) for t in est_times if math.isfinite(float(t)))
    if not ref and not est:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "ref": 0, "est": 0, "tp": 0, "fp": 0, "fn": 0}
    if not ref or not est:
        return {"precision": 0.0 if est else 1.0,
                "recall": 0.0 if ref else 1.0, "f1": 0.0,
                "ref": len(ref), "est": len(est), "tp": 0,
                "fp": len(est), "fn": len(ref)}
    used = [False] * len(est)
    tp = 0
    j = 0
    for t in ref:
        while j < len(est) and est[j] < t - tol:
            j += 1
        best = None
        best_d = None
        k = j
        while k < len(est) and est[k] <= t + tol:
            if not used[k]:
                d = abs(est[k] - t)
                if best_d is None or d < best_d:
                    best_d, best = d, k
            k += 1
        if best is not None:
            used[best] = True
            tp += 1
    precision = tp / len(est) if est else 1.0
    recall = tp / len(ref) if ref else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 5), "recall": round(recall, 5),
        "f1": round(f1, 5), "ref": len(ref), "est": len(est), "tp": tp,
        "fp": len(est) - tp, "fn": len(ref) - tp,
    }


def aggregate_onset_counts(per_file: dict[str, dict], class_key: str = "f1") -> dict:
    """Micro P/R/F1 from per-class count dicts and macro F1 across classes."""
    out = {}
    pooled = {"tp": 0, "fp": 0, "fn": 0}
    f1s = []
    for cls, rows in per_file.items():
        if not rows:
            continue
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[cls] = {"precision": round(p, 5), "recall": round(r, 5),
                    "f1": round(f1, 5), "tp": tp, "fp": fp, "fn": fn}
        pooled["tp"] += tp
        pooled["fp"] += fp
        pooled["fn"] += fn
        f1s.append(f1)
    if pooled["tp"] + pooled["fp"] + pooled["fn"]:
        p = pooled["tp"] / max(1, pooled["tp"] + pooled["fp"])
        r = pooled["tp"] / max(1, pooled["tp"] + pooled["fn"])
        micro = 2 * p * r / (p + r) if p + r else 0.0
    else:
        micro = 0.0
    return {
        "classes": out,
        "micro_f1": round(micro, 5),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 5),
    }


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Scale-invariant SDR (dB), averaged across channels."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[:, None]
        est = est[:, None]
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    vals = []
    for ch in range(ref.shape[1]):
        r = ref[:, ch] - ref[:, ch].mean()
        e = est[:, ch] - est[:, ch].mean()
        denom = float(np.dot(r, r))
        if denom <= 1e-12:
            continue
        alpha = float(np.dot(e, r)) / denom
        target = alpha * r
        noise = e - target
        num = float(np.dot(target, target))
        den = float(np.dot(noise, noise))
        vals.append(10.0 * np.log10(max(num, 1e-12) / max(den, 1e-12) + 1e-12))
    return float(np.mean(vals)) if vals else float("nan")


def musdb_bss_eval(reference: np.ndarray, estimate: np.ndarray,
                   sr: int = 44100, win_s: float = 1.0,
                   hop_s: float = 1.0) -> dict:
    """Official-style BSSEval v4 SDR/ISR/SIR/SAR via museval.

    reference/estimate: (nsrc, nsamples, nchannels) float arrays.
    Returns per-source medians over time frames.
    """
    from museval.metrics import bss_eval

    win = int(round(win_s * sr))
    hop = int(round(hop_s * sr))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sdr, isr, sir, sar, _ = bss_eval(
            reference, estimate, window=win, hop=hop,
            compute_permutation=False, framewise_filters=False,
        )
    def _med(mat, i):
        vals = np.asarray(mat[i], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if vals.size else float("nan")
    names = ["sdr", "isr", "sir", "sar"]
    mats = [sdr, isr, sir, sar]
    return {name: [_med(mat, i) for i in range(mats[0].shape[0])]
            for name, mat in zip(names, mats)}

def frame_f1(ref_notes: Iterable[tuple[float, float, float]],
             est_notes: Iterable[tuple[float, float, float]],
             *, hop: float = 0.01, pitch_min: int = 21,
             pitch_max: int = 108) -> dict:
    """Frame-level multi-pitch precision/recall/F1 at ``hop`` seconds.

    Notes are (onset, offset, pitch) with integer-ish pitch values in
    [pitch_min, pitch_max] (use 0..4 for drum lane classes).  A frame is
    positive for a pitch when onset <= t < max(offset, onset + hop).
    """
    lo, hi = int(pitch_min), int(pitch_max)
    n_pitch = hi - lo + 1
    if n_pitch <= 0:
        raise ValueError("pitch_max must be >= pitch_min")

    def _matrix(notes):
        rows = []
        max_end = 0.0
        for a, b, c in notes:
            try:
                a, b, c = float(a), float(b), float(c)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
                continue
            b = max(a + hop, b)
            pi = int(round(c)) - lo
            if pi < 0 or pi >= n_pitch:
                continue
            rows.append((a, b, pi))
            max_end = max(max_end, b)
        n_frames = max(1, int(math.ceil(max_end / hop))) if max_end > 0 else 0
        mat = np.zeros((n_pitch, n_frames), dtype=bool)
        for a, b, pi in rows:
            i0 = max(0, int(math.floor(a / hop)))
            i1 = min(n_frames, max(i0 + 1, int(math.ceil(b / hop))))
            if i1 > i0:
                mat[pi, i0:i1] = True
        return mat

    ref = _matrix(ref_notes)
    est = _matrix(est_notes)
    n_frames = max(ref.shape[1], est.shape[1])
    if n_frames == 0:
        return {"frame_f1": 0.0, "precision": 0.0, "recall": 0.0,
                "tp": 0, "fp": 0, "fn": 0, "hop_seconds": hop}
    if ref.shape[1] < n_frames:
        ref = np.pad(ref, ((0, 0), (0, n_frames - ref.shape[1])))
    if est.shape[1] < n_frames:
        est = np.pad(est, ((0, 0), (0, n_frames - est.shape[1])))
    tp = int(np.logical_and(ref, est).sum())
    fp = int(np.logical_and(~ref, est).sum())
    fn = int(np.logical_and(ref, ~est).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "frame_f1": round(f1, 5), "precision": round(p, 5),
        "recall": round(r, 5), "tp": tp, "fp": fp, "fn": fn,
        "hop_seconds": hop, "pitch_range": [lo, hi],
    }


def bootstrap_micro_f1(rows, class_names=("kick", "snare", "hh"),
                       n_boot: int = 1000, seed: int = 20261218) -> dict:
    """Bootstrap 95% CI over files for micro and macro onset F1."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    if n == 0:
        return {}
    micro = []
    macro = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        tp = fp = fn = 0
        f1s = []
        for c in class_names:
            ctp = cfp = cfn = 0
            for i in idx:
                sc = ((rows[i].get("scores") or {}).get(c) or {})
                ctp += int(sc.get("tp", 0))
                cfp += int(sc.get("fp", 0))
                cfn += int(sc.get("fn", 0))
            tp += ctp; fp += cfp; fn += cfn
            p = ctp / (ctp + cfp) if ctp + cfp else 0.0
            r = ctp / (ctp + cfn) if ctp + cfn else 0.0
            f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        micro.append(2 * p * r / (p + r) if p + r else 0.0)
        macro.append(float(np.mean(f1s)))
    def _ci(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {"low": round(float(np.percentile(arr, 2.5)), 5),
                "high": round(float(np.percentile(arr, 97.5)), 5),
                "mean": round(float(arr.mean()), 5)}
    return {"micro_f1": _ci(micro), "macro_f1": _ci(macro),
            "n_bootstrap": int(n_boot), "seed": seed}
