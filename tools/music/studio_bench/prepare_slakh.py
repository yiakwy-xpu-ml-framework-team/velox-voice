#!/usr/bin/env python3
"""Download the deterministic Slakh2100 test subset (mix.flac + all_src.mid + metadata.yaml)."""
from __future__ import annotations
import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import DATA_DIR, SUBSET_DIR

OUT = DATA_DIR / "slakh"
SUBSET = SUBSET_DIR / "slakh2100_test_subset.json"
MIRROR = "https://hf-mirror.com/datasets"
AUDIO_REPO = "DreamyWanderer/Slakh2100-FLAC-Redux-Reduced"
META_REPO = "aashishbishow/slakh2100_midi_only_redux"


def fetch(url: str, dest: Path):
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 velox-bench/1.0",
                "Accept": "*/*",
            })
            with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            print("retry", url, exc, flush=True)
            time.sleep(2)
    raise RuntimeError(f"download failed: {url}")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="bench_studio.py prepare-slakh")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    out_dir = args.out_dir
    manifest = json.loads(SUBSET.read_text(encoding="utf-8"))
    tracks = manifest["tracks"]
    jobs = []
    for tid in tracks:
        d = out_dir / tid
        jobs.append((f"{MIRROR}/{AUDIO_REPO}/resolve/main/data/test/{tid}/mix.flac", d / "mix.flac"))
        jobs.append((f"{MIRROR}/{AUDIO_REPO}/resolve/main/data/test/{tid}/all_src.mid", d / "all_src.mid"))
        jobs.append((f"{MIRROR}/{META_REPO}/resolve/main/test/{tid}/metadata.yaml", d / "metadata.yaml"))

    def run(job):
        url, dest = job
        try:
            fetch(url, dest)
            return dest, True, None
        except Exception as exc:
            return dest, False, str(exc)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for dest, ok, err in ex.map(run, jobs):
            print("OK" if ok else "ERR", dest, err or "", flush=True)


if __name__ == "__main__":
    main()
