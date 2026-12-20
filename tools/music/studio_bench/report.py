#!/usr/bin/env python3
"""Regenerate the VeloxStudio accuracy chart and per-item test-data exports.

Reads the current result JSONs under ``benchmark/accuracy/studio/results`` and writes:

  * ``benchmark/accuracy/studio/accuracy_benchmark.png``  accuracy-vs-SOTA + RTF-speed bar chart
  * ``benchmark/accuracy/studio/results/TEST_DATA_EN.md`` headline + full test-data tables
    + CSV column dictionary
  * ``benchmark/accuracy/studio/results/tables/*.csv``     machine-readable exports

No benchmark numbers are recomputed here; the report only renders the existing
result JSONs so the chart and tables stay in sync.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from .common import CHART_PATH, RESULT_DIR, ROOT

TABLES_DIR = RESULT_DIR / "tables"

# Frozen external references from reference.md (verified 2026-12-19).
SOTA = {
    "musdb_sdr": 9.91,          # mdx_extra_q (mean of 4 stem median SDR, dB)
    "slakh_frame_f1": 0.790,    # MT3 frame F1 (supervised, original 225-track test split)
    "guitarset_f1": 0.912,      # GAPS+GS supervised test-split onset F1
    "idmt_micro_f1": 0.949,     # N2N 10-step 3-class onset F1 (50 ms)
}

OUR_COLOR = "#2563eb"
OUR_COLOR_2 = "#60a5fa"
OUR_COLOR_3 = "#93c5fd"
SOTA_EDGE = "#64748b"
TEXT_COLOR = "#0f172a"
GRID_COLOR = "#e2e8f0"


# ---------------------------------------------------------------------------
# Accuracy chart
# ---------------------------------------------------------------------------

def _style_axis(ax, title: str, ylabel: str, ylim: tuple[float, float]) -> None:
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#94a3b8")


def _draw_bar(ax, x: float, height: float, *, ours: bool = True,
              color: str = OUR_COLOR, width: float = 0.56,
              fmt: str = "{:.2f}%") -> None:
    if ours:
        ax.bar(x, height, width=width, color=color, edgecolor=color,
               linewidth=1.0, zorder=3)
    else:
        ax.bar(x, height, width=width, facecolor="none",
               edgecolor=SOTA_EDGE, linewidth=2.0, linestyle="--", zorder=3)
    ax.annotate(
        fmt.format(height),
        (x, height), xytext=(0, 4), textcoords="offset points",
        ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        color=TEXT_COLOR,
    )


def render_chart() -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    musdb = load("musdb18hq")
    slakh = load("slakh2100")
    gs = load("guitarset")
    idmt = load("idmt_drums")
    if not all((musdb, slakh, gs, idmt)):
        raise SystemExit("report: all four result JSONs are required for the chart")

    m_sdr = musdb["bsseval"]["sdr"]["mean_of_stem_medians"]
    s_ov = slakh["overall"]
    g_ov = gs["overall"]
    i_ov = idmt["overall"]

    fig = plt.figure(figsize=(13.2, 12.2), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle("VeloxStudio accuracy vs SOTA + realtime speed", fontsize=16,
                 fontweight="bold", color=TEXT_COLOR, y=0.985)
    fig.text(0.5, 0.952,
             "Current production pipeline; accuracy SOTA references are dashed "
             "unfilled bars; bottom panel shows measured RTF speedup over realtime "
             "and the guardrail minimum.",
             ha="center", fontsize=9.5, color="#475569")

    # --- MUSDB18-HQ -------------------------------------------------------
    ax = fig.add_subplot(3, 2, 1)
    xs = [0.0, 1.0]
    _draw_bar(ax, xs[0], m_sdr, ours=True, fmt="{:.2f}")
    _draw_bar(ax, xs[1], SOTA["musdb_sdr"], ours=False, fmt="{:.2f}")
    ax.set_xticks(xs, ["Ours\nfusion_4stem", "SOTA\nmdx_extra_q"])
    _style_axis(ax, "MUSDB18-HQ  (4-stem separation, 50/50 tracks)",
                "mean of stem median SDR (dB)", (0, 12))
    ax.text(0.5, -0.22, "BSSEval v4; SOTA mdx_extra_q uses extra training data incl. test set",
            transform=ax.transAxes, ha="center", fontsize=8, color="#64748b")

    # --- Slakh2100 --------------------------------------------------------
    ax = fig.add_subplot(3, 2, 2)
    ours_metrics = [
        ("Note F1\n(ours)", s_ov["macro_f1"] * 100, OUR_COLOR),
        ("Frame F1\n(ours)", s_ov["frame_macro_f1"] * 100, OUR_COLOR_2),
        ("Onset+offset\n(ours)", s_ov["onset_offset_macro_f1"] * 100, OUR_COLOR_3),
    ]
    xs = [0.0, 1.0, 2.0, 3.0]
    for x, (_label, value, color) in zip(xs, ours_metrics):
        _draw_bar(ax, x, value, ours=True, color=color)
    _draw_bar(ax, xs[3], SOTA["slakh_frame_f1"] * 100, ours=False)
    ax.set_xticks(xs, [m[0] for m in ours_metrics] + ["Frame F1\nSOTA (MT3)"])
    _style_axis(ax, "Slakh2100  (12/151 tracks, 4 lanes, zero-shot)",
                "F1 (%)", (0, 100))
    ax.text(0.5, -0.22,
            "MT3: supervised, all instruments, original test split; protocol differs (not directly comparable)",
            transform=ax.transAxes, ha="center", fontsize=8, color="#64748b")

    # --- GuitarSet --------------------------------------------------------
    ax = fig.add_subplot(3, 2, 3)
    gs_bars = [
        ("Raw F1\n(ours)", g_ov["raw"]["f1"] * 100, OUR_COLOR),
        ("UI lane F1\n(ours)", g_ov["final"]["f1"] * 100, OUR_COLOR_2),
    ]
    xs = [0.0, 1.0, 2.0]
    for x, (_label, value, color) in zip(xs, gs_bars):
        _draw_bar(ax, x, value, ours=True, color=color)
    _draw_bar(ax, xs[2], SOTA["guitarset_f1"] * 100, ours=False)
    ax.set_xticks(xs, [b[0] for b in gs_bars] + ["SOTA\n(GAPS+GS)"])
    _style_axis(ax, "GuitarSet v1.1.0  (24/360 clips, zero-shot)",
                "note onset+pitch F1 (%)", (0, 100))
    ax.text(0.5, -0.22,
            "Best zero-shot reference 88.1%; SOTA 91.2% is supervised test-split result",
            transform=ax.transAxes, ha="center", fontsize=8, color="#64748b")

    # --- IDMT-SMT-Drums ---------------------------------------------------
    ax = fig.add_subplot(3, 2, 4)
    idmt_bars = [
        ("Micro F1\n(ours)", i_ov["micro_f1"] * 100, OUR_COLOR),
        ("Macro F1\n(ours)", i_ov["macro_f1"] * 100, OUR_COLOR_2),
    ]
    xs = [0.0, 1.0, 2.0]
    for x, (_label, value, color) in zip(xs, idmt_bars):
        _draw_bar(ax, x, value, ours=True, color=color)
    _draw_bar(ax, xs[2], SOTA["idmt_micro_f1"] * 100, ours=False)
    ax.set_xticks(xs, [b[0] for b in idmt_bars] + ["SOTA\n(N2N)"])
    _style_axis(ax, "IDMT-SMT-Drums v2  (94/95 MIX files)",
                "3-class onset F1 (%)", (0, 100))
    ax.text(0.5, -0.22,
            "Ours: in-domain supervised on IDMT train one-shots; N2N trained on E-GMD",
            transform=ax.transAxes, ha="center", fontsize=8, color="#64748b")

    # --- Realtime speed / RTF advantage ----------------------------------
    ax = fig.add_subplot(3, 1, 3)
    m_pt = musdb.get("processing_time") or {}
    s_pt = slakh.get("processing_time") or {}
    g_pt = gs.get("processing_time") or {}
    i_pt = idmt.get("processing_time") or {}
    m_rtf = float(m_pt.get("total_audio_to_separation_ratio") or 0.0)
    s_rtf = 1.0 / max(1e-9, float(s_pt.get("overall_rtf") or 1.0))
    g_rtf = 1.0 / max(1e-9, float(g_pt.get("overall_rtf") or 1.0))
    i_rtf = (float(i_pt.get("audio_seconds_total") or 0.0) /
             max(1e-9, float(i_pt.get("processing_seconds_sum") or 1.0)))
    speed_rows = [
        ("MUSDB18-HQ\n(50 tracks)", m_rtf, 10.0,
         float(m_pt.get("separation_seconds_mean") or 0.0), "s/track"),
        ("Slakh2100\n(12 tracks)", s_rtf, 5.0,
         float(s_pt.get("transcribe_wall_seconds_mean") or 0.0), "s/track"),
        ("GuitarSet v1.1.0\n(24 clips)", g_rtf, 5.0,
         float(g_pt.get("transcribe_wall_seconds_mean") or 0.0), "s/clip"),
        ("IDMT-SMT-Drums v2\n(94 files)", i_rtf, 200.0,
         float(i_pt.get("processing_seconds_mean") or 0.0), "s/file"),
    ]
    xs = list(range(len(speed_rows)))
    width = 0.34
    for x, (_label, value, guard, wall, unit) in zip(xs, speed_rows):
        ax.bar(x - width / 2, value, width=width, color=OUR_COLOR,
               edgecolor=OUR_COLOR, linewidth=1.0, zorder=3)
        ax.bar(x + width / 2, guard, width=width, facecolor="none",
               edgecolor=SOTA_EDGE, linewidth=1.8, linestyle="--", zorder=3)
        value_label = (f"{value:.2f}×".replace(".00×", "×")
                       if value < 100 else f"{value:.0f}×")
        wall_label = f"{wall:.4g} {unit}"
        if value >= 100:
            ax.annotate(value_label, (x - width / 2, value),
                        xytext=(0, -4), textcoords="offset points",
                        ha="center", va="top", fontsize=8.5,
                        fontweight="bold", color="white")
            ax.annotate(wall_label, (x - width / 2, value),
                        xytext=(0, -16), textcoords="offset points",
                        ha="center", va="top", fontsize=7.5, color="white")
        else:
            ax.annotate(value_label, (x - width / 2, value),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5,
                        fontweight="bold", color=TEXT_COLOR)
            ax.annotate(wall_label, (x - width / 2, value),
                        xytext=(0, 16), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax.annotate(f"≥{guard:g}×", (x + width / 2, guard),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color="#475569")
    max_speed = max(max(row[1], row[2]) for row in speed_rows)
    ax.set_ylim(0.0, max_speed * 1.18)
    ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(len(speed_rows) - 0.48, max(1.05, max_speed * 0.015), "1× realtime",
            ha="right", va="bottom", fontsize=8, color="#64748b")
    ax.set_xticks(xs, [row[0] for row in speed_rows])
    ax.set_title("RTF speed advantage  (audio seconds / wall seconds)",
                 fontsize=11.5, fontweight="bold", pad=12, color=TEXT_COLOR)
    ax.set_ylabel("speedup over realtime (×)", fontsize=9.5, color="#334155")
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#94a3b8")
    speed_legend = [
        Patch(facecolor=OUR_COLOR, edgecolor=OUR_COLOR, label="Ours measured RTF"),
        Patch(facecolor="none", edgecolor=SOTA_EDGE, linewidth=1.8,
              linestyle="--", label="Guardrail minimum"),
    ]
    ax.legend(handles=speed_legend, loc="upper left", frameon=False,
              fontsize=8, ncol=2)
    ax.text(0.5, -0.30,
            "SOTA accuracy references do not publish hardware-comparable RTF "
            "(n/r in accuracy.md); bars show measured × realtime vs guardrail.",
            transform=ax.transAxes, ha="center", fontsize=8, color="#64748b")

    legend = [
        Patch(facecolor=OUR_COLOR, edgecolor=OUR_COLOR, label="Ours (current)"),
        Patch(facecolor="none", edgecolor=SOTA_EDGE, linewidth=2.0,
              linestyle="--", label="SOTA reference"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               frameon=True, facecolor="white", edgecolor="#e2e8f0",
               fontsize=9, ncol=2)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.075,
                        hspace=0.62, wspace=0.20)
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=160, facecolor="white")
    plt.close(fig)
    return CHART_PATH


# ---------------------------------------------------------------------------
# Test-data export
# ---------------------------------------------------------------------------

def load(name: str) -> dict:
    path = RESULT_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / name
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fmt(value, nd=4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return str(value)


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def per_track_mean_sdr(row: dict) -> float | None:
    vals = []
    for stem in ("drums", "bass", "other", "vocals"):
        val = (((row.get("bsseval") or {}).get("sdr") or {}).get(stem))
        if val is not None:
            vals.append(float(val))
    return sum(vals) / len(vals) if vals else None


def per_track_mean_si(row: dict) -> float | None:
    vals = [float(v) for v in (row.get("si_sdr") or {}).values()
            if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def export_musdb(data: dict) -> dict:
    proc = (data.get("processing_time") or {}).get("per_track") or []
    timing = {r.get("track"): r for r in proc}
    rows = []
    for row in data.get("per_track") or []:
        track = row.get("track")
        tm = timing.get(track) or {}
        bss = row.get("bsseval") or {}
        si = row.get("si_sdr") or {}
        entry = {
            "track": track,
            "audio_seconds": tm.get("audio_seconds"),
            "separation_seconds": tm.get("separation_seconds"),
            "cached": tm.get("cached"),
            "vocal_seconds": (tm.get("stage_seconds") or {}).get("vocal_seconds"),
            "instrument_seconds": (tm.get("stage_seconds") or {}).get("instrument_seconds"),
            "sdr_drums": (bss.get("sdr") or {}).get("drums"),
            "sdr_bass": (bss.get("sdr") or {}).get("bass"),
            "sdr_other": (bss.get("sdr") or {}).get("other"),
            "sdr_vocals": (bss.get("sdr") or {}).get("vocals"),
            "sdr_track_mean": per_track_mean_sdr(row),
            "sir_drums": (bss.get("sir") or {}).get("drums"),
            "sir_bass": (bss.get("sir") or {}).get("bass"),
            "sir_other": (bss.get("sir") or {}).get("other"),
            "sir_vocals": (bss.get("sir") or {}).get("vocals"),
            "sar_drums": (bss.get("sar") or {}).get("drums"),
            "sar_bass": (bss.get("sar") or {}).get("bass"),
            "sar_other": (bss.get("sar") or {}).get("other"),
            "sar_vocals": (bss.get("sar") or {}).get("vocals"),
            "isr_drums": (bss.get("isr") or {}).get("drums"),
            "isr_bass": (bss.get("isr") or {}).get("bass"),
            "isr_other": (bss.get("isr") or {}).get("other"),
            "isr_vocals": (bss.get("isr") or {}).get("vocals"),
            "si_sdr_drums": si.get("drums"),
            "si_sdr_bass": si.get("bass"),
            "si_sdr_other": si.get("other"),
            "si_sdr_vocals": si.get("vocals"),
            "si_sdr_mean": per_track_mean_si(row),
            "eval_seconds": row.get("eval_seconds"),
        }
        rows.append(entry)
    fields = [
        "track", "audio_seconds", "separation_seconds", "cached",
        "vocal_seconds", "instrument_seconds",
        "sdr_drums", "sdr_bass", "sdr_other", "sdr_vocals", "sdr_track_mean",
        "sir_drums", "sir_bass", "sir_other", "sir_vocals",
        "sar_drums", "sar_bass", "sar_other", "sar_vocals",
        "isr_drums", "isr_bass", "isr_other", "isr_vocals",
        "si_sdr_drums", "si_sdr_bass", "si_sdr_other", "si_sdr_vocals",
        "si_sdr_mean", "eval_seconds",
    ]
    write_csv("musdb18hq_per_track.csv", fields, rows)
    return {"rows": rows}


def export_slakh(data: dict) -> dict:
    rows = []
    per_lane_rows = []
    drum_lane_totals = {lane: {"tp": 0, "fp": 0, "fn": 0}
                        for lane in ("kick", "snare", "closed_hat",
                                     "open_hat", "crash")}
    for row in data.get("per_track") or []:
        scores = row.get("scores") or {}
        entry = {
            "track": row.get("track"),
            "audio_seconds": row.get("audio_seconds"),
            "transcribe_wall_seconds": row.get("transcribe_wall_seconds"),
            "studio_elapsed_seconds": row.get("studio_elapsed_seconds"),
            "separation_seconds": row.get("separation_seconds"),
            "rtf": row.get("rtf"),
            "gt_sources": (row.get("gt") or {}).get("sources"),
            "gt_ignored_notes": (row.get("gt") or {}).get("ignored_notes"),
        }
        frame_vals, oo_vals = [], []
        for lane in ("piano", "guitar", "bass", "drums"):
            sc = scores.get(lane) or {}
            prefix = lane
            entry[f"{prefix}_precision"] = sc.get("precision")
            entry[f"{prefix}_recall"] = sc.get("recall")
            entry[f"{prefix}_f1"] = sc.get("f1")
            entry[f"{prefix}_ref"] = sc.get("ref")
            entry[f"{prefix}_est"] = sc.get("est")
            entry[f"{prefix}_tp"] = sc.get("tp")
            entry[f"{prefix}_fp"] = sc.get("fp")
            entry[f"{prefix}_fn"] = sc.get("fn")
            fr = (sc.get("frame") or {}).get("frame_f1")
            oo = (sc.get("onset_offset") or {}).get("f1")
            entry[f"{lane}_frame_f1"] = fr
            entry[f"{lane}_onset_offset_f1"] = oo
            if fr is not None:
                frame_vals.append(float(fr))
            if oo is not None:
                oo_vals.append(float(oo))
            if lane == "drums":
                for dlane in ("kick", "snare", "closed_hat", "open_hat", "crash"):
                    dsc = ((sc.get("per_lane") or {}).get(dlane) or {})
                    entry[f"drumlane_{dlane}_f1"] = dsc.get("f1")
                    for key in ("tp", "fp", "fn"):
                        drum_lane_totals[dlane][key] += int(dsc.get(key, 0) or 0)
        entry["frame_macro_track"] = (sum(frame_vals) / len(frame_vals)
                                      if frame_vals else None)
        entry["onset_offset_macro_track"] = (sum(oo_vals) / len(oo_vals)
                                             if oo_vals else None)
        rows.append(entry)
    fields = [
        "track", "audio_seconds", "transcribe_wall_seconds",
        "studio_elapsed_seconds", "separation_seconds", "rtf",
        "gt_sources", "gt_ignored_notes",
    ]
    for lane in ("piano", "guitar", "bass", "drums"):
        fields += [f"{lane}_{s}" for s in
                   ("precision", "recall", "f1", "ref", "est", "tp", "fp", "fn")]
    for lane in ("piano", "guitar", "bass", "drums"):
        fields += [f"{lane}_frame_f1", f"{lane}_onset_offset_f1"]
    fields += ["frame_macro_track", "onset_offset_macro_track"]
    for dlane in ("kick", "snare", "closed_hat", "open_hat", "crash"):
        fields.append(f"drumlane_{dlane}_f1")
    write_csv("slakh2100_per_track.csv", fields, rows)

    overall = data.get("overall") or {}
    by_lane = overall.get("by_lane") or {}
    oo_by = overall.get("onset_offset_by_lane") or {}
    fr_by = overall.get("frame_by_lane") or {}
    for lane in ("piano", "guitar", "bass", "drums"):
        sc = by_lane.get(lane) or {}
        oo = oo_by.get(lane) or {}
        fr = fr_by.get(lane) or {}
        per_lane_rows.append({
            "lane": lane,
            "precision": sc.get("precision"),
            "recall": sc.get("recall"),
            "f1": sc.get("f1"),
            "tp": sc.get("tp"),
            "fp": sc.get("fp"),
            "fn": sc.get("fn"),
            "frame_mean_f1": fr.get("mean_f1"),
            "frame_median_f1": fr.get("median_f1"),
            "onset_offset_precision": oo.get("precision"),
            "onset_offset_recall": oo.get("recall"),
            "onset_offset_f1": oo.get("f1"),
            "onset_offset_tp": oo.get("tp"),
            "onset_offset_fp": oo.get("fp"),
            "onset_offset_fn": oo.get("fn"),
        })
    write_csv("slakh2100_per_lane.csv", [
        "lane", "precision", "recall", "f1", "tp", "fp", "fn",
        "frame_mean_f1", "frame_median_f1",
        "onset_offset_precision", "onset_offset_recall", "onset_offset_f1",
        "onset_offset_tp", "onset_offset_fp", "onset_offset_fn",
    ], per_lane_rows)
    drum_rows = []
    for dlane, counts in drum_lane_totals.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        drum_rows.append({"drum_lane": dlane, "precision": round(p, 5),
                          "recall": round(r, 5), "f1": round(f1, 5),
                          "tp": tp, "fp": fp, "fn": fn})
    write_csv("slakh2100_by_drum_lane.csv",
              ["drum_lane", "precision", "recall", "f1", "tp", "fp", "fn"],
              drum_rows)
    return {"rows": rows, "per_lane": per_lane_rows, "drum_lanes": drum_rows}


def export_guitarset(data: dict) -> dict:
    rows = []
    for row in data.get("per_clip") or []:
        clip = str(row.get("clip") or "")
        scores = row.get("scores") or {}
        raw = scores.get("raw") or {}
        final = scores.get("final") or {}
        rows.append({
            "clip": clip,
            "player": clip.split("_")[0] if "_" in clip else "",
            "style": "comp" if clip.endswith("_comp") else (
                "solo" if clip.endswith("_solo") else ""),
            "audio_seconds": row.get("audio_seconds"),
            "gt_notes": row.get("gt_notes"),
            "transcribe_wall_seconds": row.get("transcribe_wall_seconds"),
            "studio_elapsed_seconds": row.get("studio_elapsed_seconds"),
            "separation_seconds": row.get("separation_seconds"),
            "rtf": row.get("rtf"),
            "raw_precision": raw.get("precision"),
            "raw_recall": raw.get("recall"),
            "raw_f1": raw.get("f1"),
            "raw_ref": raw.get("ref"),
            "raw_est": raw.get("est"),
            "raw_tp": raw.get("tp"),
            "raw_fp": raw.get("fp"),
            "raw_fn": raw.get("fn"),
            "final_precision": final.get("precision"),
            "final_recall": final.get("recall"),
            "final_f1": final.get("f1"),
            "final_ref": final.get("ref"),
            "final_est": final.get("est"),
            "final_tp": final.get("tp"),
            "final_fp": final.get("fp"),
            "final_fn": final.get("fn"),
        })
    fields = [
        "clip", "player", "style", "audio_seconds", "gt_notes",
        "transcribe_wall_seconds", "studio_elapsed_seconds",
        "separation_seconds", "rtf",
    ]
    for key in ("raw", "final"):
        fields += [f"{key}_{s}" for s in
                   ("precision", "recall", "f1", "ref", "est", "tp", "fp", "fn")]
    write_csv("guitarset_per_clip.csv", fields, rows)

    style_rows = []
    for style in ("comp", "solo"):
        subset = [r for r in rows if r["style"] == style]
        item = {"style": style, "clips": len(subset)}
        for key in ("raw", "final"):
            tp = sum(int(r.get(f"{key}_tp") or 0) for r in subset)
            fp = sum(int(r.get(f"{key}_fp") or 0) for r in subset)
            fn = sum(int(r.get(f"{key}_fn") or 0) for r in subset)
            p = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
            item[f"{key}_precision"] = round(p, 5)
            item[f"{key}_recall"] = round(rec, 5)
            item[f"{key}_f1"] = round(f1, 5)
            item[f"{key}_mean_clip_f1"] = round(
                sum(float(r.get(f"{key}_f1") or 0) for r in subset) / max(1, len(subset)), 5)
        style_rows.append(item)
    write_csv("guitarset_by_style.csv", [
        "style", "clips", "raw_precision", "raw_recall", "raw_f1",
        "raw_mean_clip_f1", "final_precision", "final_recall", "final_f1",
        "final_mean_clip_f1",
    ], style_rows)
    return {"rows": rows, "styles": style_rows}


def export_idmt(data: dict) -> dict:
    rows = []
    for row in data.get("per_file") or []:
        scores = row.get("scores") or {}
        ref = row.get("ref_counts") or {}
        est = row.get("est_counts") or {}
        entry = {
            "file": row.get("file"),
            "family": row.get("family"),
            "audio_seconds": row.get("audio_seconds"),
            "processing_seconds": row.get("processing_seconds"),
            "events": row.get("events"),
            "ref_kick": ref.get("kick"), "ref_snare": ref.get("snare"),
            "ref_hh": ref.get("hh"),
            "est_kick": est.get("kick"), "est_snare": est.get("snare"),
            "est_hh": est.get("hh"),
            "error": row.get("error"),
        }
        for cls in ("kick", "snare", "hh"):
            sc = scores.get(cls) or {}
            for key in ("precision", "recall", "f1", "tp", "fp", "fn"):
                entry[f"{cls}_{key}"] = sc.get(key)
        rows.append(entry)
    fields = [
        "file", "family", "audio_seconds", "processing_seconds", "events",
        "ref_kick", "ref_snare", "ref_hh",
        "est_kick", "est_snare", "est_hh",
    ]
    for cls in ("kick", "snare", "hh"):
        fields += [f"{cls}_{k}" for k in
                   ("precision", "recall", "f1", "tp", "fp", "fn")]
    fields.append("error")
    write_csv("idmt_drums_per_file.csv", fields, rows)

    fam_rows = []
    for family, payload in (data.get("by_family") or {}).items():
        item = {
            "family": family,
            "files": sum(1 for r in rows if r.get("family") == family),
            "micro_f1": payload.get("micro_f1"),
            "macro_f1": payload.get("macro_f1"),
        }
        for cls in ("kick", "snare", "hh"):
            sc = ((payload.get("classes") or {}).get(cls) or {})
            item[f"{cls}_precision"] = sc.get("precision")
            item[f"{cls}_recall"] = sc.get("recall")
            item[f"{cls}_f1"] = sc.get("f1")
            item[f"{cls}_tp"] = sc.get("tp")
            item[f"{cls}_fp"] = sc.get("fp")
            item[f"{cls}_fn"] = sc.get("fn")
        fam_rows.append(item)
    write_csv("idmt_drums_by_family.csv", [
        "family", "files", "micro_f1", "macro_f1",
        "kick_precision", "kick_recall", "kick_f1", "kick_tp", "kick_fp", "kick_fn",
        "snare_precision", "snare_recall", "snare_f1", "snare_tp", "snare_fp", "snare_fn",
        "hh_precision", "hh_recall", "hh_f1", "hh_tp", "hh_fp", "hh_fn",
    ], fam_rows)
    return {"rows": rows, "families": fam_rows}


def _fresh_guitarset_stats(gs_data: dict) -> dict:
    pt = gs_data.get("processing_time") or {}
    n_clips = int(gs_data.get("clips_evaluated") or 0)
    fresh_n = pt.get("fresh_clips", n_clips)
    fresh_mean = pt.get("fresh_transcribe_wall_seconds_mean",
                        pt.get("transcribe_wall_seconds_mean"))
    fresh_med = pt.get("fresh_transcribe_wall_seconds_median")
    if fresh_med is None:
        vals = sorted(float(r.get("transcribe_wall_seconds") or 0)
                      for r in (gs_data.get("per_clip") or []) if "scores" in r)
        if vals:
            n = len(vals)
            fresh_med = round(vals[n // 2] if n % 2 else
                              0.5 * (vals[n // 2 - 1] + vals[n // 2]), 3)
    fresh_rtf = pt.get("fresh_rtf_median")
    if fresh_rtf is None:
        rtfs = sorted(float(r.get("rtf") or 0)
                      for r in (gs_data.get("per_clip") or [])
                      if "scores" in r and float(r.get("rtf") or 0) > 0)
        if rtfs:
            n = len(rtfs)
            fresh_rtf = round(rtfs[n // 2] if n % 2 else
                              0.5 * (rtfs[n // 2 - 1] + rtfs[n // 2]), 3)
        elif pt.get("overall_rtf"):
            fresh_rtf = round(1.0 / max(1e-9, float(pt["overall_rtf"])), 3)
    fresh_sep = pt.get("fresh_separation_seconds_mean")
    if fresh_sep is None and n_clips:
        fresh_sep = round(float(pt.get("separation_seconds_sum") or 0) / n_clips, 3)
    return {"clips": n_clips, "fresh_n": fresh_n, "fresh_mean": fresh_mean,
            "fresh_med": fresh_med, "fresh_rtf": fresh_rtf, "fresh_sep": fresh_sep}


def _summary_bullets(musdb_data, slakh_data, gs_data, idmt_data) -> list[str]:
    """Compact per-dataset summary bullets for the headline section."""
    lines: list[str] = []
    if musdb_data:
        bss = musdb_data.get("bsseval") or {}
        sdr = bss.get("sdr") or {}
        si = musdb_data.get("si_sdr") or {}
        pt = musdb_data.get("processing_time") or {}
        mean_med = sdr.get("mean_of_stem_medians")
        if mean_med is None and sdr:
            vals = [sdr[s]["median"] for s in musdb_data.get("stems", [])
                    if s in sdr and sdr[s].get("median") is not None]
            mean_med = sum(vals) / len(vals) if vals else None
        lines += [
            "**MUSDB18-HQ**",
            "",
            f"- Mean of per-stem SDR medians (leaderboard convention): **{fmt(mean_med, 2)} dB**; "
            f"track-macro mean {fmt(sdr.get('track_macro_mean'), 2)} dB "
            f"(median {fmt(sdr.get('track_macro_median'), 2)} dB); "
            f"SI-SDR overall mean {fmt(si.get('overall_mean'), 2)} dB.",
            f"- Separation wall {pt.get('separation_wall_seconds')} s total; "
            f"mean {pt.get('separation_seconds_mean')} s/track, "
            f"median {pt.get('separation_seconds_median')} s/track; "
            f"RTF median {pt.get('rtf_median')}x; overall "
            f"{pt.get('total_audio_to_separation_ratio')}x; "
            f"total audio {pt.get('audio_seconds_total')} s; "
            f"BSSEval evaluation wall {pt.get('evaluation_wall_seconds')} s.",
        ]
        stage_sums = pt.get("stage_seconds_sums") or {}
        if stage_sums:
            lines.append("- Stage sums: " + ", ".join(
                f"{k}={v}s" for k, v in stage_sums.items()) + ".")
        lines.append("")
    if slakh_data:
        ov = slakh_data.get("overall") or {}
        pt = slakh_data.get("processing_time") or {}
        oo = ov.get("onset_offset_by_lane") or {}
        fb = ov.get("frame_by_lane") or {}
        rtf = pt.get("overall_rtf")
        lines += [
            "**Slakh2100**",
            "",
            f"- Macro note F1 **{fmt(ov.get('macro_f1'))}**, micro F1 "
            f"{fmt(ov.get('micro_f1'))} ({slakh_data.get('tracks_evaluated')} tracks, "
            "Piano/Guitar/Bass/Drums).",
            "- Onset+offset F1 (offset ratio 0.2): " + ", ".join(
                f"{lane}={fmt((oo.get(lane) or {}).get('f1'))}"
                for lane in ("piano", "guitar", "bass", "drums"))
            + f"; macro {fmt(ov.get('onset_offset_macro_f1'))}.",
            "- Frame F1 (10 ms, mean over tracks): " + ", ".join(
                f"{lane}={fmt((fb.get(lane) or {}).get('mean_f1'))}"
                for lane in ("piano", "guitar", "bass", "drums"))
            + f"; macro {fmt(ov.get('frame_macro_f1'))}.",
            f"- Full-pipeline wall {pt.get('total_wall_seconds')} s for "
            f"{pt.get('audio_seconds_total')} s audio (mean "
            f"{pt.get('transcribe_wall_seconds_mean')} s/track; overall RTF "
            f"{rtf} = {round(1.0 / max(1e-9, float(rtf or 1)), 2)}x realtime).",
            "",
        ]
    if gs_data:
        ov = gs_data.get("overall") or {}
        pt = gs_data.get("processing_time") or {}
        st = _fresh_guitarset_stats(gs_data)
        lines += [
            "**GuitarSet v1.1.0**",
            "",
            f"- Clips evaluated {st['clips']}/24; total audio "
            f"{pt.get('audio_seconds_total')} s; transcribe-wall sum "
            f"{pt.get('transcribe_wall_seconds_sum')} s.",
            f"- Raw engine F1 **{fmt((ov.get('raw') or {}).get('f1'))}**; "
            f"UI lane F1 **{fmt((ov.get('final') or {}).get('f1'))}**.",
            f"- Fresh clips {st['fresh_n']}; mean {st['fresh_mean']} s, "
            f"median {fmt(st['fresh_med'], 3)} s; median clip RTF "
            f"{st['fresh_rtf']}x realtime; overall RTF "
            f"{round(1.0 / max(1e-9, float(pt.get('overall_rtf') or 1)), 2)}x; "
            f"fresh separation mean {st['fresh_sep']} s.",
            "",
        ]
    if idmt_data:
        ov = idmt_data.get("overall") or {}
        pt = idmt_data.get("processing_time") or {}
        ci = ov.get("confidence_intervals") or {}
        mic = ci.get("micro_f1") or {}
        mac = ci.get("macro_f1") or {}
        lines += [
            "**IDMT-SMT-Drums v2**",
            "",
            f"- Micro onset F1 **{fmt(ov.get('micro_f1'))}**, macro F1 "
            f"**{fmt(ov.get('macro_f1'))}**; bootstrap 95% CI micro "
            f"[{fmt(mic.get('low'))}, {fmt(mic.get('high'))}], macro "
            f"[{fmt(mac.get('low'))}, {fmt(mac.get('high'))}].",
            f"- Total wall {pt.get('total_wall_seconds')} s for "
            f"{pt.get('audio_seconds_total')} s audio (mean "
            f"{pt.get('processing_seconds_mean')} s/file; RTF "
            f"{pt.get('rtf_mean')} = "
            f"{round(float(pt.get('audio_seconds_total') or 0) / max(1e-9, float(pt.get('processing_seconds_sum') or 1)))}x realtime).",
            "",
        ]
    return lines


def build_markdown(musdb, slakh, gs, idmt,
                   musdb_data, slakh_data, gs_data, idmt_data) -> str:
    lines = [
        "# VeloxVoice — VeloxStudio Test Data (English)",
        "",
        f"Generated from `benchmark/accuracy/studio/results/*.json` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by "
        "`python tools/bench_studio.py report`.",
        "",
        "This is the single per-item test-data digest: headline summary, all "
        "per-track/clip/file tables, and the CSV column dictionary. "
        "Machine-readable CSVs live in `benchmark/accuracy/studio/results/tables/`. "
        "Narrative analysis and methodology live in "
        "`benchmark/accuracy/studio/accuracy.md` and `benchmark/accuracy/studio/README.md`; "
        "frozen external references live in "
        "`benchmark/accuracy/studio/reference.md`.",
        "",
        "## 1. Headline test data",
        "",
    ]
    m_sdr = ((musdb_data.get("bsseval") or {}).get("sdr") or {})
    m_pt = musdb_data.get("processing_time") or {}
    s_ov = slakh_data.get("overall") or {}
    s_pt = slakh_data.get("processing_time") or {}
    g_ov = gs_data.get("overall") or {}
    g_pt = gs_data.get("processing_time") or {}
    i_ov = idmt_data.get("overall") or {}
    i_pt = idmt_data.get("processing_time") or {}

    lines.append(md_table(
        ["Dataset", "Evaluation items", "Headline metric", "Value",
         "Second metric", "Speed"],
        [
            ["MUSDB18-HQ (official test)", "50 tracks (50/50, 0 errors)",
             "BSSEval v4 SDR mean of 4 stem medians",
             f"{fmt(m_sdr.get('mean_of_stem_medians'), 3)} dB",
             f"SI-SDR overall mean {fmt((musdb_data.get('si_sdr') or {}).get('overall_mean'), 3)} dB",
             f"{fmt(m_pt.get('total_audio_to_separation_ratio'), 2)}x realtime"],
            ["Slakh2100 (test subset)", f"{slakh_data.get('tracks_evaluated')} tracks (0 errors)",
             "Macro note F1 (Piano/Guitar/Bass/Drums)",
             fmt(s_ov.get("macro_f1"), 4),
             f"Frame macro F1 {fmt(s_ov.get('frame_macro_f1'), 4)}; "
             f"onset+offset macro {fmt(s_ov.get('onset_offset_macro_f1'), 4)}",
             f"{round(1.0 / max(1e-9, float(s_pt.get('overall_rtf') or 1)), 2)}x realtime"],
            ["GuitarSet v1.1.0 (subset)", f"{gs_data.get('clips_evaluated')} clips (0 errors)",
             "Raw guitar note F1",
             fmt((g_ov.get("raw") or {}).get("f1"), 4),
             f"Final UI guitar F1 {fmt((g_ov.get('final') or {}).get('f1'), 4)} "
             f"(recall {fmt((g_ov.get('final') or {}).get('recall'), 4)})",
             f"{round(1.0 / max(1e-9, float(g_pt.get('overall_rtf') or 1)), 2)}x realtime"],
            ["IDMT-SMT-Drums v2 (94 MIX)", f"{idmt_data.get('files_evaluated')} files (0 errors)",
             "Micro onset F1 (50 ms)",
             fmt(i_ov.get("micro_f1"), 4),
             f"Macro onset F1 {fmt(i_ov.get('macro_f1'), 4)}",
             f"~{round(float(i_pt.get('audio_seconds_total') or 0) / max(1e-9, float(i_pt.get('processing_seconds_sum') or 1)))}x realtime"],
        ]))
    bullets = _summary_bullets(musdb_data, slakh_data, gs_data, idmt_data)
    if bullets:
        lines += ["", "### 1.1 Summary by dataset", ""] + bullets

    lines += ["", "## 2. MUSDB18-HQ — 50 official test tracks", ""]
    lines.append(
        "Protocol: `fusion_4stem` = Mel-Band RoFormer vocals/instrumental + "
        "htdemucs 4-stem on instrumental; BSSEval v4 (`museval`, 1 s windows/hop, "
        "no permutation, `framewise_filters=False`, evaluated at 22.05 kHz stereo); "
        "SI-SDR native 44.1 kHz. SDR track mean is the mean of the four stem "
        "SDRs for that track. Full columns (SIR/SAR/ISR/SI-SDR/eval time) are in "
        "`results/tables/musdb18hq_per_track.csv`."
    )
    lines.append("")
    m_rows = []
    for r in musdb["rows"]:
        m_rows.append([
            r["track"], fmt(r["audio_seconds"], 1), fmt(r["separation_seconds"], 2),
            fmt(r["sdr_drums"], 2), fmt(r["sdr_bass"], 2), fmt(r["sdr_other"], 2),
            fmt(r["sdr_vocals"], 2), fmt(r["sdr_track_mean"], 2),
            fmt(r["si_sdr_mean"], 2),
        ])
    lines.append(md_table([
        "Track", "Audio (s)", "Sep (s)", "SDR drums", "SDR bass",
        "SDR other", "SDR vocals", "SDR track mean", "SI-SDR mean",
    ], m_rows))

    lines += ["", "## 3. Slakh2100 — 12-track test subset (full Studio pipeline)", ""]
    lines.append(
        "Metrics: note onset+pitch F1 (50 ms / 50 cents, offsets ignored), "
        "10 ms frame F1, and onset+pitch+offset F1 (offset ratio 0.2). "
        "Generated accompaniment, unsupported instrument classes, and unmapped "
        "GM percussion are excluded. All 12 tracks were fresh sessions."
    )
    lines.append("")
    lines.append("### 3.1 Overall lane metrics")
    lines.append("")
    lane_rows = []
    for r in slakh["per_lane"]:
        lane_rows.append([
            r["lane"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"]),
            f"{r['tp']} / {r['fp']} / {r['fn']}",
            fmt(r["frame_mean_f1"]), fmt(r["onset_offset_f1"]),
        ])
    lines.append(md_table([
        "Lane", "Precision", "Recall", "Note F1", "TP / FP / FN",
        "Frame F1 (mean)", "Onset+offset F1",
    ], lane_rows))
    lines.append("")
    lines.append("### 3.2 Drum 5-lane pooled metrics")
    lines.append("")
    lines.append(md_table(
        ["Drum lane", "Precision", "Recall", "F1", "TP", "FP", "FN"],
        [[r["drum_lane"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"]),
          r["tp"], r["fp"], r["fn"]] for r in slakh["drum_lanes"]]))
    lines.append("")
    lines.append("### 3.3 Per-track results and timing")
    lines.append("")
    s_rows = []
    for r in slakh["rows"]:
        s_rows.append([
            r["track"], fmt(r["audio_seconds"], 1),
            fmt(r["transcribe_wall_seconds"], 2),
            fmt(r["studio_elapsed_seconds"], 2),
            fmt(r["separation_seconds"], 2),
            fmt(r["piano_f1"]), fmt(r["guitar_f1"]),
            fmt(r["bass_f1"]), fmt(r["drums_f1"]),
            fmt(r["frame_macro_track"]), fmt(r["onset_offset_macro_track"]),
        ])
    lines.append(md_table([
        "Track", "Audio (s)", "Wall (s)", "Studio (s)", "Sep (s)",
        "Piano F1", "Guitar F1", "Bass F1", "Drums F1",
        "Frame macro", "Onset+offset macro",
    ], s_rows))

    lines += ["", "## 4. GuitarSet v1.1.0 — 24-clip subset (mono mic)", ""]
    lines.append(
        "Raw = recognized guitar notes before display thinning (Basic Pitch on "
        "the separated guitar stem, persisted as `lanes.guitar_raw`; fallback "
        "is harmonic-comb + RMS-validated SheetSage Ins); final = sparse UI lane "
        "(`clean_guitar_lane`, max 7 notes/bar, <=2 notes/onset). Metrics: "
        "mir_eval onset+pitch F1 (50 ms / 50 cents). All 24 clips were fresh "
        "sessions."
    )
    lines.append("")
    lines.append("### 4.1 Style breakdown")
    lines.append("")
    lines.append(md_table(
        ["Style", "Clips", "Raw precision", "Raw recall", "Raw F1",
         "Final precision", "Final recall", "Final F1"],
        [[r["style"], r["clips"], fmt(r["raw_precision"]), fmt(r["raw_recall"]),
          fmt(r["raw_f1"]), fmt(r["final_precision"]), fmt(r["final_recall"]),
          fmt(r["final_f1"])] for r in gs["styles"]]))
    lines.append("")
    lines.append("### 4.2 Per-clip results and timing")
    lines.append("")
    g_rows = []
    for r in gs["rows"]:
        g_rows.append([
            r["clip"], r["style"], fmt(r["audio_seconds"], 1),
            fmt(r["transcribe_wall_seconds"], 3),
            fmt(r["separation_seconds"], 3),
            fmt(r["raw_precision"]), fmt(r["raw_recall"]), fmt(r["raw_f1"]),
            fmt(r["final_precision"]), fmt(r["final_recall"]), fmt(r["final_f1"]),
        ])
    lines.append(md_table([
        "Clip", "Style", "Audio (s)", "Wall (s)", "Sep (s)",
        "Raw P", "Raw R", "Raw F1", "Final P", "Final R", "Final F1",
    ], g_rows))

    lines += ["", "## 5. IDMT-SMT-Drums v2 — 94 annotated MIX tracks", ""]
    i_ci = (idmt_data.get("overall") or {}).get("confidence_intervals") or {}
    i_mic = i_ci.get("micro_f1") or {}
    i_mac = i_ci.get("macro_f1") or {}
    lines.append(
        "Metric: greedy one-to-one onset matching, 50 ms tolerance; "
        "closed/open/crash merged into hi-hat. Bootstrap 95% CI over files "
        f"(1000 resamples, seed 20261218): micro [{fmt(i_mic.get('low'))}, "
        f"{fmt(i_mic.get('high'))}], macro [{fmt(i_mac.get('low'))}, "
        f"{fmt(i_mac.get('high'))}]."
    )
    lines.append("")
    lines.append("### 5.1 Family breakdown")
    lines.append("")
    lines.append(md_table(
        ["Family", "Files", "Kick P", "Kick R", "Kick F1",
         "Snare P", "Snare R", "Snare F1", "HH P", "HH R", "HH F1",
         "Micro F1", "Macro F1"],
        [[r["family"], r["files"],
          fmt(r["kick_precision"]), fmt(r["kick_recall"]), fmt(r["kick_f1"]),
          fmt(r["snare_precision"]), fmt(r["snare_recall"]), fmt(r["snare_f1"]),
          fmt(r["hh_precision"]), fmt(r["hh_recall"]), fmt(r["hh_f1"]),
          fmt(r["micro_f1"]), fmt(r["macro_f1"])] for r in idmt["families"]]))
    lines.append("")
    lines.append("### 5.2 Per-file results and timing")
    lines.append("")
    i_rows = []
    for r in idmt["rows"]:
        i_rows.append([
            r["file"], r["family"], fmt(r["audio_seconds"], 2),
            fmt(r["processing_seconds"], 4),
            f"{r['ref_kick']}/{r['ref_snare']}/{r['ref_hh']}",
            f"{r['est_kick']}/{r['est_snare']}/{r['est_hh']}",
            fmt(r["kick_f1"]), fmt(r["snare_f1"]), fmt(r["hh_f1"]),
            r["error"] or "",
        ])
    lines.append(md_table([
        "File", "Family", "Audio (s)", "Proc (s)", "Ref K/S/H",
        "Est K/S/H", "Kick F1", "Snare F1", "HH F1", "Error",
    ], i_rows))
    lines += [
        "",
        "## 6. CSV exports and column dictionary",
        "",
        "| File | Contents |",
        "| --- | --- |",
        "| `results/tables/musdb18hq_per_track.csv` | 50 MUSDB tracks: timings, SDR/SIR/SAR/ISR/SI-SDR per stem |",
        "| `results/tables/slakh2100_per_track.csv` | 12 Slakh tracks: timings, lane P/R/F1, frame/onset+offset, drum lanes |",
        "| `results/tables/slakh2100_per_lane.csv` | Slakh overall per-lane metrics |",
        "| `results/tables/slakh2100_by_drum_lane.csv` | Slakh pooled drum 5-lane metrics |",
        "| `results/tables/guitarset_per_clip.csv` | 24 GuitarSet clips: raw/final P/R/F1/TP/FP/FN and timings |",
        "| `results/tables/guitarset_by_style.csv` | GuitarSet comp/solo pooled metrics |",
        "| `results/tables/idmt_drums_per_file.csv` | 94 IDMT MIX files: timings, counts, per-class P/R/F1/TP/FP/FN |",
        "| `results/tables/idmt_drums_by_family.csv` | IDMT WaveDrum/RealDrum/TechnoDrum metrics |",
        "",
        TABLE_DICTIONARY_MD.strip(),
        "",
    ]
    return "\n".join(lines)


TABLE_DICTIONARY_MD = """\
All CSV files are generated by `python tools/bench_studio.py report` from the
raw benchmark JSONs in `benchmark/accuracy/studio/results/`. Values are copied verbatim
(except pooled aggregates computed from stored TP/FP/FN counts).

### `musdb18hq_per_track.csv` (50 rows)

- `track` — MUSDB18-HQ test track name.
- `audio_seconds` — mixture duration.
- `separation_seconds` — wall-clock separation time for the track (first track
  includes model load; models are cached afterwards).
- `cached` — whether separation was a cache hit (all 50 are fresh in the final run).
- `vocal_seconds` / `instrument_seconds` — fusion stage wall times (Mel-Band
  RoFormer vocal stage / htdemucs instrument stage).
- `sdr_*`, `sir_*`, `sar_*`, `isr_*` — BSSEval v4 median-over-frames per stem
  (drums/bass/other/vocals) at 22.05 kHz evaluation sample rate.
- `sdr_track_mean` — mean of the four stem SDR medians for the track.
- `si_sdr_*` — full-track scale-invariant SDR per stem at native 44.1 kHz stereo.
- `si_sdr_mean` — mean of the four stem SI-SDR values.
- `eval_seconds` — CPU BSSEval wall time for the track.

### `slakh2100_per_track.csv` (12 rows)

- `track` — Slakh2100 test track ID; `audio_seconds`, `transcribe_wall_seconds`
  (upload -> API response), `studio_elapsed_seconds` (server studio bundle),
  `separation_seconds` (htdemucs_6s), `rtf`.
- `gt_sources`, `gt_ignored_notes` — ground-truth source count and unsupported
  note count excluded by the protocol.
- `<lane>_precision|recall|f1|ref|est|tp|fp|fn` — mir_eval onset+pitch note
  metrics for lanes `piano`, `guitar`, `bass`, and `drums` (`drums_*` is the
  joint 5-class drum lane).
- `<lane>_frame_f1` — 10 ms frame-level multi-pitch F1 per lane.
- `<lane>_onset_offset_f1` — onset+pitch+offset F1 (offset ratio 0.2) per lane.
- `frame_macro_track` / `onset_offset_macro_track` — mean across the four lanes
  for the track.
- `drumlane_kick|snare|closed_hat|open_hat|crash_f1` — per-drum-lane F1.

### `slakh2100_per_lane.csv` (4 rows)

Pooled per-lane Precision/Recall/F1/TP/FP/FN, mean/median track frame F1, and
pooled onset+offset Precision/Recall/F1/TP/FP/FN.

### `slakh2100_by_drum_lane.csv` (5 rows)

Pooled Precision/Recall/F1/TP/FP/FN computed from aggregated per-track
per-drum-lane counts (`kick`, `snare`, `closed_hat`, `open_hat`, `crash`).

### `guitarset_per_clip.csv` (24 rows)

- `clip`, `player`, `style` (`comp` / `solo`), `audio_seconds`, `gt_notes`.
- `transcribe_wall_seconds` — upload -> API response; `studio_elapsed_seconds`
  — server studio bundle; `separation_seconds` — htdemucs_6s; `rtf` —
  audio_seconds / transcribe_wall_seconds.
- `raw_precision|recall|f1|ref|est|tp|fp|fn` — pre-display-thinning guitar notes.
- `final_precision|recall|f1|ref|est|tp|fp|fn` — sparse UI guitar lane
  (`clean_guitar_lane`, max 7 notes/bar, <=2 notes/onset).

### `guitarset_by_style.csv` (2 rows)

Pooled raw/final P/R/F1 and mean per-clip F1 for `comp` and `solo` clips.

### `idmt_drums_per_file.csv` (94 rows)

- `file` — IDMT MIX track stem; `family` — `WaveDrum` / `RealDrum` / `TechnoDrum`.
- `audio_seconds`, `processing_seconds` — duration and transcription wall time.
- `events` — number of emitted studio drum events.
- `ref_kick|ref_snare|ref_hh` — reference event counts.
- `est_kick|est_snare|est_hh` — estimated event counts (closed/open/crash merged
  into `hh` for this benchmark).
- `kick|snare|hh_precision|recall|f1|tp|fp|fn` — greedy 50 ms onset scores.
- `error` — empty unless the file failed (all 94 succeeded).

### `idmt_drums_by_family.csv` (3 rows)

Per-family class P/R/F1/counts, micro F1, macro F1, and file count."""


def export_test_data() -> list[Path]:
    musdb_data = load("musdb18hq")
    slakh_data = load("slakh2100")
    gs_data = load("guitarset")
    idmt_data = load("idmt_drums")
    musdb = export_musdb(musdb_data)
    slakh = export_slakh(slakh_data)
    gs = export_guitarset(gs_data)
    idmt = export_idmt(idmt_data)
    md = build_markdown(musdb, slakh, gs, idmt,
                        musdb_data, slakh_data, gs_data, idmt_data)
    out_md = RESULT_DIR / "TEST_DATA_EN.md"
    out_md.write_text(md, encoding="utf-8")
    return sorted(TABLES_DIR.glob("*.csv")) + [out_md]


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="bench_studio.py report")
    ap.add_argument("--no-chart", action="store_true",
                    help="skip regenerating accuracy_benchmark.png")
    ap.add_argument("--no-tables", action="store_true",
                    help="skip regenerating results/TEST_DATA_EN.md and tables/*.csv")
    args = ap.parse_args(argv)
    written: list[Path] = []
    if not args.no_chart:
        written.append(render_chart())
    if not args.no_tables:
        written.extend(export_test_data())
    for path in written:
        try:
            rel = path.relative_to(ROOT)
        except ValueError:
            rel = path
        print(f"wrote {rel}")


if __name__ == "__main__":
    main()
