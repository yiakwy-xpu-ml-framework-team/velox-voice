#!/usr/bin/env python3
"""Regression gate for the VeloxVoice VeloxStudio benchmark suite.

Compares the current results under ``benchmark/accuracy/studio/results`` against the
frozen pre-improvement baseline and checks both accuracy non-regression and the
speed guardrails from the SOTA roadmap:

  * MUSDB separation: BSSEval mean SDR >= baseline; overall RTF >= 10x.
  * Slakh full pipeline: macro note F1 >= baseline; overall RTF >= 5x.
  * GuitarSet: raw and final note F1 >= baseline; fresh median RTF >= 5x.
  * IDMT drums: micro/macro onset F1 >= baseline; overall RTF >= 200x.

Usage:
    python tools/bench_studio.py gate
    python tools/bench_studio.py gate --results-dir results --json-out gate.json
Exit code is 0 when all checks pass, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import BASELINE_PATH, RESULT_DIR


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bench_studio.py gate")
    ap.add_argument("--results-dir", type=Path, default=RESULT_DIR)
    ap.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    ap.add_argument("--tol-metric", type=float, default=0.002,
                    help="tolerated absolute F1 regression (tolerance for rounding/noise)")
    ap.add_argument("--min-musdb-rtf", type=float, default=10.0)
    ap.add_argument("--min-slakh-rtf", type=float, default=5.0)
    ap.add_argument("--min-guitar-rtf", type=float, default=5.0)
    ap.add_argument("--min-idmt-rtf", type=float, default=200.0)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    baseline = _load(args.baseline) or {}
    checks = []

    def check(name: str, ok: bool, detail: str):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # --- MUSDB -----------------------------------------------------------
    musdb = _load(args.results_dir / "musdb18hq.json")
    if musdb:
        sdr = (musdb.get("bsseval") or {}).get("sdr") or {}
        mean_med = sdr.get("mean_of_stem_medians")
        base = float((baseline.get("musdb18hq") or {}).get("mean_of_stem_medians_db", 0.0))
        if mean_med is not None:
            check("musdb.sdr_no_regression", float(mean_med) >= base - 0.05,
                  f"mean_of_stem_medians={mean_med} dB vs baseline {base:.3f} dB")
        pt = musdb.get("processing_time") or {}
        ratio = pt.get("total_audio_to_separation_ratio")
        if ratio is not None:
            check("musdb.speed_guardrail", float(ratio) >= args.min_musdb_rtf,
                  f"audio/separation={ratio}x realtime vs guardrail >= {args.min_musdb_rtf}x")
        # Always check at least one MUSDB metric.
        if mean_med is None and ratio is None:
            check("musdb.present", False, "no MUSDB metrics found")

    # --- Slakh -----------------------------------------------------------
    slakh = _load(args.results_dir / "slakh2100.json")
    if slakh:
        ov = slakh.get("overall") or {}
        macro = ov.get("macro_f1")
        base_macro = float((baseline.get("slakh2100") or {}).get("macro_f1", 0.0))
        if macro is not None:
            check("slakh.macro_f1_no_regression", float(macro) >= base_macro - args.tol_metric,
                  f"macro_f1={macro} vs baseline {base_macro:.5f}")
        pt = slakh.get("processing_time") or {}
        rtf = pt.get("overall_rtf")
        if rtf is not None and float(rtf) > 0:
            realtime = 1.0 / float(rtf)
            check("slakh.speed_guardrail", realtime >= args.min_slakh_rtf,
                  f"overall_rtf={realtime:.2f}x realtime vs guardrail >= {args.min_slakh_rtf}x")

    # --- GuitarSet -------------------------------------------------------
    gs = _load(args.results_dir / "guitarset.json")
    if gs:
        ov = gs.get("overall") or {}
        base = baseline.get("guitarset") or {}
        for key, bkey in (("raw", "raw_f1"), ("final", "final_f1")):
            f1 = (ov.get(key) or {}).get("f1")
            if f1 is not None:
                base_val = float(base.get(bkey, 0.0))
                check(f"guitarset.{key}_f1_no_regression",
                      float(f1) >= base_val - args.tol_metric,
                      f"{key}_f1={f1} vs baseline {base_val:.5f}")
        pt = gs.get("processing_time") or {}
        rtf = pt.get("fresh_rtf_median")
        if rtf is not None:
            val = float(rtf)
        else:
            _rtfs = sorted(float(r.get("rtf") or 0)
                           for r in (gs.get("per_clip") or [])
                           if "scores" in r and float(r.get("rtf") or 0) > 0)
            if _rtfs:
                _m = len(_rtfs)
                val = float(_rtfs[_m // 2] if _m % 2 else
                            0.5 * (_rtfs[_m // 2 - 1] + _rtfs[_m // 2]))
            elif pt.get("overall_rtf"):
                val = 1.0 / max(1e-9, float(pt["overall_rtf"]))
            else:
                val = None
        if val is not None:
            check("guitarset.speed_guardrail", val >= args.min_guitar_rtf,
                  f"median clip RTF={val:.2f}x realtime vs guardrail >= {args.min_guitar_rtf}x")

    # --- IDMT ------------------------------------------------------------
    idmt = _load(args.results_dir / "idmt_drums.json")
    if idmt:
        ov = idmt.get("overall") or {}
        base = baseline.get("idmt_drums") or {}
        for key, bkey in (("micro_f1", "micro_f1"), ("macro_f1", "macro_f1")):
            val = ov.get(key)
            if val is not None:
                base_val = float(base.get(bkey, 0.0))
                check(f"idmt.{key}_no_regression",
                      float(val) >= base_val - args.tol_metric,
                      f"{key}={val} vs baseline {base_val:.5f}")
        pt = idmt.get("processing_time") or {}
        audio_s = pt.get("audio_seconds_total")
        proc_s = pt.get("processing_seconds_sum")
        if audio_s and proc_s:
            realtime = float(audio_s) / max(1e-9, float(proc_s))
            check("idmt.speed_guardrail", realtime >= args.min_idmt_rtf,
                  f"audio/processing={realtime:.1f}x realtime vs guardrail >= {args.min_idmt_rtf}x")

    failed = [c for c in checks if not c["ok"]]
    report = {"passed": not failed, "checks": checks,
              "failed": len(failed), "total": len(checks)}
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
    for c in checks:
        print(("PASS" if c["ok"] else "FAIL"), c["name"], "-", c["detail"])
    print(f"[gate] {len(checks) - len(failed)}/{len(checks)} checks passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
