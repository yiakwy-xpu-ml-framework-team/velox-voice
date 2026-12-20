#!/usr/bin/env python3
"""Train the lightweight TCN drum onset model used by VeloxStudio (VeloxVoice `studio` mode).

Training setup (IDMT-SMT-Drums v2, CC-BY-NC-ND 4.0, research use):
  * Extract isolated kick / snare / hi-hat one-shots from the ``*_train.wav``
    files bundled with the dataset (the dataset's official training signals).
  * Render synthetic mixtures (4–12 s, random tempo-density patterns, random
    gains, optional noise) from the one-shots of each drum kit.
  * Train a small dilated TCN to predict frame-level onset probabilities at
    100 fps over a 64-band log-mel spectrogram.
  * Evaluate on the 94 annotated MIX tracks with the benchmark protocol
    (``python tools/bench_studio.py idmt``).

Usage:
    python tools/music/train_drum_tcn.py \\
        --data-dir benchmark/accuracy/studio/data/idmt_drums/IDMT-SMT-DRUMS-V2 \\
        --out data/model/music/drum_onset_tcn.pt \\
        --epochs 80 --n-train 1500

The default ``--out`` is ``tools/music/drum_model.py::MODEL_PATH``, i.e.
``<repo>/data/model/music/drum_onset_tcn.pt`` unless
``VELOX_MUSIC_MODEL_ROOT`` / ``VELOX_DRUM_TCN_CHECKPOINT`` overrides it.
Training/download details: ``data/model/music/README.md``.
"""
from __future__ import annotations

import argparse
import glob
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly

ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = Path(__file__).resolve().parent
for _p in (str(TOOL_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import drum_model as dm  # noqa: E402  (same directory)

SR = dm.SR
HOP = dm.HOP
FPS = dm.FPS
N_MELS = dm.N_MELS
CLASSES = dm.CLASSES
CLS_MAP = {"KD": "kick", "SD": "snare", "HH": "hh"}


def build_oneshots(base: Path, limit_prefixes=None):
    lib = {}
    for wav in sorted(glob.glob(str(base / "audio" / "*_train.wav"))):
        stem = Path(wav).stem
        m = re.match(r"(.+)_(KD|SD|HH)_train$", stem)
        if not m:
            continue
        prefix, code = m.groups()
        if limit_prefixes is not None and prefix not in limit_prefixes:
            continue
        cls = CLS_MAP[code]
        x, sr = sf.read(wav, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 44100:
            continue
        hop = int(0.01 * sr)
        n = len(x) // hop
        env = np.abs(x[: n * hop]).reshape(n, hop).max(axis=1)
        env = np.convolve(env, np.ones(3) / 3.0, mode="same")
        peaks, _ = find_peaks(
            env, height=max(1e-4, float(env.max()) * 0.08), distance=10,
        )
        onset_s = [p * 0.01 for p in peaks]
        length_s = {"kick": 0.60, "snare": 0.45, "hh": 0.30}[cls]
        lead = int(0.006 * sr)
        hits = []
        for i, t in enumerate(onset_s):
            next_t = onset_s[i + 1] if i + 1 < len(onset_s) else None
            gap = (next_t - t) if next_t is not None else 99.0
            if next_t is not None and gap < 0.14:
                continue  # skip rapid rolls so each clip is a clean one-shot
            seg_len = min(length_s, max(0.06, gap * 0.96))
            nsamp = int(seg_len * sr)
            start = max(0, int(round(t * sr)) - lead)
            seg = x[start:start + nsamp]
            if len(seg) < int(0.04 * sr):
                continue
            if len(seg) < nsamp:
                seg = np.pad(seg, (0, nsamp - len(seg)))
            seg = seg.copy()
            fade = min(len(seg) // 4, int(0.015 * sr))
            if fade > 0:
                seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            if float(np.sqrt(np.mean(seg ** 2))) < 1e-3:
                continue
            hits.append(seg)
        if hits:
            lib.setdefault(prefix, {})[cls] = hits
    out = {}
    for prefix, d in lib.items():
        out[prefix] = {
            cls: [resample_poly(h, 1, 2).astype(np.float32) for h in hits]
            for cls, hits in d.items()
        }
    return out


def _poisson(rng, lam):
    if lam <= 0:
        return 0
    limit = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def make_mix(lib, prefix, rng, duration=8.0, noise_snr=None):
    dur = int(duration * SR)
    mix = np.zeros(dur, dtype=np.float32)
    targets = []
    fam = prefix.split("Drum")[0]
    if fam == "Wave":
        rates = {"kick": 1.7, "snare": 1.4, "hh": 3.0}
    elif fam == "Techno":
        rates = {"kick": 2.0, "snare": 1.0, "hh": 3.5}
    else:
        rates = {"kick": 1.4, "snare": 1.2, "hh": 3.2}
    for cls in CLASSES:
        hits = lib[prefix].get(cls)
        if not hits:
            continue
        n_ev = _poisson(rng, rates[cls] * duration)
        times = sorted(rng.uniform(0.05, duration - 0.7) for _ in range(n_ev))
        kept = []
        for t in times:
            if not kept or t - kept[-1] >= 0.055:
                kept.append(t)
        for t in kept:
            h = hits[rng.randrange(len(hits))]
            gain = float(rng.uniform(0.45, 1.15))
            if rng.random() < 0.12:
                gain *= 0.5
            start = int(t * SR)
            end = min(dur, start + len(h))
            if end <= start + 10:
                continue
            mix[start:end] += h[: end - start] * gain
            targets.append((t, CLASSES.index(cls)))
    if noise_snr is not None:
        sig_rms = float(np.sqrt(np.mean(mix ** 2))) + 1e-9
        noise = np.random.default_rng(rng.getrandbits(32)).standard_normal(dur)
        noise_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-9
        mix = mix + noise.astype(np.float32) * (
            sig_rms / (10 ** (noise_snr / 20.0)) / noise_rms
        )
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix = mix * (0.92 / peak)
    return mix, targets


def make_targets(targets, n_frames, sigma=1.0):
    import torch

    y = torch.zeros(3, n_frames)
    offs = range(-3, 4)
    weights = [math.exp(-0.5 * (o / sigma) ** 2) for o in offs]
    for t, c in targets:
        idx = int(round(t * FPS))
        for o, w in zip(offs, weights):
            j = idx + o
            if 0 <= j < n_frames:
                y[c, j] = max(float(y[c, j]), float(w))
    return y


def evaluate_mix_items(model, mel_ext, device, items):
    import torch

    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    for stem, wav_path, ref, _pref in items:
        arr = dm_decode(wav_path)
        with torch.no_grad():
            feats = mel_ext(torch.from_numpy(arr).unsqueeze(0).to(device))[0]
            probs = torch.sigmoid(model(feats.T.unsqueeze(0).to(device))[0]).cpu().numpy()
        est = dm._decode_probs(probs)
        for cls in CLASSES:
            score = onset_prf(ref[cls], [t for t, _ in est[cls]])
            for key in ("tp", "fp", "fn"):
                counts[cls][key] += score[key]
    tp = sum(counts[c]["tp"] for c in CLASSES)
    fp = sum(counts[c]["fp"] for c in CLASSES)
    fn = sum(counts[c]["fn"] for c in CLASSES)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    per = {}
    for cls in CLASSES:
        cc = counts[cls]
        pp = cc["tp"] / max(1, cc["tp"] + cc["fp"])
        rr = cc["tp"] / max(1, cc["tp"] + cc["fn"])
        per[cls] = round(2 * pp * rr / max(1e-9, pp + rr), 3)
    return round(2 * p * r / max(1e-9, p + r), 4), per


def dm_decode(wav_path):
    import xml.etree.ElementTree as ET

    from veloxvoice.audio.music import harmonic_comb as hc
    return hc.decode_audio(wav_path, SR)


def load_mix_items(base: Path):
    import xml.etree.ElementTree as ET

    items = []
    for xml in sorted(glob.glob(str(base / "annotation_xml" / "*.xml"))):
        root = ET.parse(xml).getroot()
        audio_name = root.findtext(".//audioFileName")
        wav = base / "audio" / str(audio_name)
        if not wav.is_file():
            continue
        stem = Path(xml).stem
        ref = {c: [] for c in CLASSES}
        for ev in root.findall(".//transcription/event"):
            cls = CLS_MAP.get((ev.findtext("instrument") or "").strip())
            if cls:
                try:
                    ref[cls].append(float(ev.findtext("onsetSec")))
                except (TypeError, ValueError):
                    pass
        items.append((stem, wav, ref, stem.replace("_MIX", "")))
    return items


def onset_prf(ref, est, tol=0.05):
    ref = sorted(ref)
    est = sorted(est)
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
    p = tp / len(est) if est else 1.0
    r = tp / len(ref) if ref else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp,
            "fp": len(est) - tp, "fn": len(ref) - tp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=ROOT / "benchmark/accuracy/studio/data/idmt_drums/IDMT-SMT-DRUMS-V2")
    ap.add_argument("--out", type=Path, default=dm.MODEL_PATH)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    STFTMel, DrumOnsetTCN = dm._build_classes(torch)
    print(f"device={device} data={args.data_dir}")
    lib = build_oneshots(args.data_dir)
    prefixes = sorted(lib)
    print("kits:", len(prefixes),
          "hits:", {c: sum(len(d.get(c, [])) for d in lib.values()) for c in CLASSES})

    rng = random.Random(args.seed)
    mel_ext = STFTMel().to(device)
    feats, tgts = [], []
    t0 = time.time()
    bs = 32
    for b0 in range(0, args.n_train, bs):
        waves, tlist = [], []
        for _ in range(min(bs, args.n_train - b0)):
            pref = prefixes[rng.randrange(len(prefixes))]
            dur = 8.0 if rng.random() < 0.85 else rng.choice([4.0, 12.0])
            snr = rng.choice([None, None, 40, 30, 25])
            wav, targets = make_mix(lib, pref, rng, duration=dur, noise_snr=snr)
            waves.append(wav)
            tlist.append(targets)
        maxlen = max(len(w) for w in waves)
        w = torch.zeros(len(waves), maxlen)
        for i, wav in enumerate(waves):
            w[i, :len(wav)] = torch.from_numpy(wav)
        with torch.no_grad():
            mel = mel_ext(w.to(device)).cpu()
        for i in range(len(waves)):
            feats.append(mel[i])
            tgts.append(tlist[i])
    print(f"precomputed {len(feats)} mixtures in {time.time() - t0:.1f}s")

    model = DrumOnsetTCN(ch=128, n_mels=N_MELS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pos_weight = torch.tensor([10.0, 15.0, 8.0], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight[:, None])

    eval_items = load_mix_items(args.data_dir)[::8][:12]
    rng2 = random.Random(args.seed + 1)
    bsz = 16
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(feats)))
        rng2.shuffle(order)
        total = 0.0
        nb = 0
        for i0 in range(0, len(order), bsz):
            idxs = order[i0:i0 + bsz]
            T = max(feats[i].shape[0] for i in idxs)
            x = torch.zeros(len(idxs), T, N_MELS)
            y = torch.zeros(len(idxs), 3, T)
            for j, idx in enumerate(idxs):
                f = feats[idx]
                x[j, :f.shape[0]] = f
                y[j, :, :f.shape[0]] = make_targets(tgts[idx], f.shape[0])
            logits = model(x.to(device).transpose(1, 2))
            loss = loss_fn(logits, y.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += float(loss.item())
            nb += 1
        sched.step()
        msg = f"ep {ep}/{args.epochs} loss {total / max(1, nb):.4f}"
        if ep == args.epochs or ep % 8 == 0:
            model.eval()
            micro, per = evaluate_mix_items(model, mel_ext, device, eval_items)
            msg += f" | probe microF1={micro:.4f} {per}"
        print(msg, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"n_mels": N_MELS, "ch": 128}}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
