#!/usr/bin/env python3
"""Render benchmark/studio/results/*.json into a compact RESULTS.md (VeloxVoice / VeloxStudio)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, (int,)):
        return str(v)
    return f"{float(v):.{nd}f}"


def main():
    lines = ["# VeloxVoice — VeloxStudio benchmark results", ""]
    musdb = load("musdb18hq.json")
    if musdb:
        lines += ["## MUSDB18-HQ test split (50 tracks, 4-stem separation)", ""]
        proto = musdb.get("protocol") or {}
        sep_label = proto.get("separator") or "htdemucs_6s"
        other_label = proto.get("other_estimate") or "other + guitar + piano"
        lines += [
            f"`{sep_label}` (VeloxStudio production separation path; "
            f"other = {other_label}).",
            "",
            "| Stem | BSSEval SDR median (dB) | SIR median | SAR median | SI-SDR mean (dB) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        if "bsseval" in musdb:
            for stem in musdb["stems"]:
                lines.append(
                    f"| {stem} | {fmt(musdb['bsseval']['sdr'][stem]['median'], 2)} | "
                    f"{fmt(musdb['bsseval']['sir'][stem]['median'], 2)} | "
                    f"{fmt(musdb['bsseval']['sar'][stem]['median'], 2)} | "
                    f"{fmt(musdb['si_sdr'][stem]['mean'], 2)} |")
            sdr = musdb["bsseval"]["sdr"]
            mean_med = sdr.get("mean_of_stem_medians")
            if mean_med is None:
                mean_med = sum(sdr[s]["median"] for s in musdb["stems"]) / len(musdb["stems"])
            lines += [
                "",
                f"- Mean of per-stem SDR medians (leaderboard convention): **{fmt(mean_med, 2)} dB** "
                f"(StemSplit 2026 reference: htdemucs_6s 8.26, htdemucs_ft 9.01, mdx_extra_q 9.91 dB)",
                f"- BSSEval SDR track-macro mean: {fmt(sdr['track_macro_mean'], 2)} dB "
                f"(median {fmt(sdr['track_macro_median'], 2)} dB; outlier-sensitive, not the leaderboard convention)",
                f"- SI-SDR overall mean: {fmt(musdb['si_sdr']['overall_mean'], 2)} dB",
            ]
        pt = musdb.get("processing_time", {})
        lines += [
            f"- Separation wall: {pt.get('separation_wall_seconds')} s total; "
            f"mean {pt.get('separation_seconds_mean')} s / track; "
            f"median {pt.get('separation_seconds_median')} s / track; "
            f"RTF median {pt.get('rtf_median')}x realtime; "
            f"overall audio/separation {pt.get('total_audio_to_separation_ratio')}x; "
            f"total audio {pt.get('audio_seconds_total')} s.",
            f"- BSSEval evaluation wall: {pt.get('evaluation_wall_seconds')} s (CPU workers).",
        ]
        stage_sums = pt.get("stage_seconds_sums") or {}
        if stage_sums:
            lines.append("- Stage sums: " + ", ".join(
                f"{k}={v}s" for k, v in stage_sums.items()))
        lines.append("")
    slakh = load("slakh2100.json")
    if slakh:
        lines += ["## Slakh2100 test subset (12 tracks, full Studio pipeline)", ""]
        lines += [
            "| Lane | Precision | Recall | F1 | TP / FP / FN |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        by_lane = (slakh.get("overall") or {}).get("by_lane") or {}
        for lane in ("piano", "guitar", "bass", "drums"):
            row = by_lane.get(lane) or {}
            lines.append(
                f"| {lane} | {fmt(row.get('precision'))} | {fmt(row.get('recall'))} | "
                f"**{fmt(row.get('f1'))}** | {row.get('tp')} / {row.get('fp')} / {row.get('fn')} |")
        ov = slakh.get("overall") or {}
        lines += [
            "",
            f"- Macro F1: **{fmt(ov.get('macro_f1'))}**, micro F1: {fmt(ov.get('micro_f1'))} "
            f"({slakh.get('tracks_evaluated')} tracks, supported classes Piano/Guitar/Bass/Drums).",
        ]
        oo = ov.get("onset_offset_by_lane") or {}
        if oo:
            lines.append("- Onset+pitch+offset F1 (offset ratio 0.2): " + ", ".join(
                f"{lane}={fmt((oo.get(lane) or {}).get('f1'))}" for lane in ("piano", "guitar", "bass", "drums"))
                + f"; macro {fmt(ov.get('onset_offset_macro_f1'))}.")
        fb = ov.get("frame_by_lane") or {}
        if fb:
            lines.append("- Frame F1 (10 ms multi-pitch, mean over tracks): " + ", ".join(
                f"{lane}={fmt((fb.get(lane) or {}).get('mean_f1'))}" for lane in ("piano", "guitar", "bass", "drums"))
                + f"; macro {fmt(ov.get('frame_macro_f1'))}.")
        pt = slakh.get("processing_time", {})
        lines += [
            f"- Full pipeline wall: {pt.get('total_wall_seconds')} s for "
            f"{pt.get('audio_seconds_total')} s audio (mean {pt.get('transcribe_wall_seconds_mean')} s/track, "
            f"overall RTF {pt.get('overall_rtf')} = {1/max(1e-9, float(pt.get('overall_rtf') or 1)):.1f}x realtime).",
            "",
        ]
    gs = load("guitarset.json")
    if gs:
        lines += ["## GuitarSet v1.1.0 (24-clip subset, mono mic)", ""]
        lines += [
            "| Output | Precision | Recall | F1 | TP / FP / FN |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for key, label in (("raw", "Raw recognized guitar notes"),
                           ("final", "Final Studio guitar lane (UI)")):
            r = (gs.get("overall") or {}).get(key) or {}
            lines.append(
                f"| {label} | {fmt(r.get('precision'))} | {fmt(r.get('recall'))} | "
                f"**{fmt(r.get('f1'))}** | {r.get('tp')} / {r.get('fp')} / {r.get('fn')} |")
        pt = gs.get("processing_time", {})
        n_clips = int(gs.get("clips_evaluated") or 0)
        fresh_n = pt.get("fresh_clips")
        if fresh_n is None:
            fresh_n = n_clips
        fresh_mean = pt.get("fresh_transcribe_wall_seconds_mean")
        if fresh_mean is None:
            fresh_mean = pt.get("transcribe_wall_seconds_mean")
        fresh_med = pt.get("fresh_transcribe_wall_seconds_median")
        if fresh_med is None:
            _vals = sorted(float(r.get("transcribe_wall_seconds") or 0)
                           for r in (gs.get("per_clip") or [])
                           if "scores" in r)
            if _vals:
                _m = len(_vals)
                fresh_med = round(
                    (_vals[_m // 2] if _m % 2 else
                     0.5 * (_vals[_m // 2 - 1] + _vals[_m // 2])), 3)
            else:
                fresh_med = None
        fresh_rtf = pt.get("fresh_rtf_median")
        if fresh_rtf is None:
            _rtfs = sorted(float(r.get("rtf") or 0)
                           for r in (gs.get("per_clip") or [])
                           if "scores" in r and float(r.get("rtf") or 0) > 0)
            if _rtfs:
                _m = len(_rtfs)
                fresh_rtf = round(_rtfs[_m // 2] if _m % 2 else
                                  0.5 * (_rtfs[_m // 2 - 1] + _rtfs[_m // 2]), 3)
            else:
                o = pt.get("overall_rtf")
                fresh_rtf = round(1.0 / max(1e-9, float(o)), 3) if o else None
        fresh_sep = pt.get("fresh_separation_seconds_mean")
        if fresh_sep is None and n_clips:
            fresh_sep = round(float(pt.get("separation_seconds_sum") or 0) / n_clips, 3)
        lines += [
            "",
            f"- Clips evaluated: {n_clips}/24; total audio {pt.get('audio_seconds_total')} s; "
            f"transcribe-wall sum {pt.get('transcribe_wall_seconds_sum')} s.",
            f"- Fresh clips: {fresh_n}; mean {fresh_mean} s, median {fresh_med if fresh_med is not None else '—'} s, "
            f"median clip RTF {fresh_rtf}x realtime, overall RTF {round(1.0 / max(1e-9, float(pt.get('overall_rtf') or 1)), 2)}x; "
            f"fresh separation mean {fresh_sep} s.",
            "",
        ]
    idmt = load("idmt_drums.json")
    if idmt:
        lines += ["## IDMT-SMT-Drums v2 (94 annotated MIX tracks)", ""]
        lines += [
            "| Class | Precision | Recall | F1 | TP / FP / FN |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        classes = (idmt.get("overall") or {}).get("classes") or {}
        for cls in ("kick", "snare", "hh"):
            r = classes.get(cls) or {}
            lines.append(
                f"| {cls} | {fmt(r.get('precision'))} | {fmt(r.get('recall'))} | "
                f"**{fmt(r.get('f1'))}** | {r.get('tp')} / {r.get('fp')} / {r.get('fn')} |")
        ov = idmt.get("overall") or {}
        lines += [
            "",
            f"- Micro F1: **{fmt(ov.get('micro_f1'))}**, macro F1: {fmt(ov.get('macro_f1'))}.",
        ]
        ci = (ov.get("confidence_intervals") or {})
        if ci:
            mic = ci.get("micro_f1") or {}
            mac = ci.get("macro_f1") or {}
            lines.append(
                f"- Bootstrap 95% CI over files: micro [{fmt(mic.get('low'))}, {fmt(mic.get('high'))}], "
                f"macro [{fmt(mac.get('low'))}, {fmt(mac.get('high'))}].")
        pt = idmt.get("processing_time", {})
        lines += [
            f"- Total wall {pt.get('total_wall_seconds')} s for {pt.get('audio_seconds_total')} s audio "
            f"(mean {pt.get('processing_seconds_mean')} s/file, RTF {pt.get('rtf_mean')}).",
            "",
        ]
    out = RES / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
