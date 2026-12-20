#!/usr/bin/env python3
"""Unified CLI for the VeloxVoice VeloxStudio benchmark suite.

Examples:
    python tools/bench_studio.py idmt
    python tools/bench_studio.py slakh --sessions-dir "$FRESH_DIR"
    python tools/bench_studio.py guitarset --resume
    python tools/bench_studio.py musdb --separator fusion_4stem --separation-only
    python tools/bench_studio.py report    # chart + TEST_DATA_EN.md + tables/*.csv
    python tools/bench_studio.py gate      # accuracy + speed guardrails

Each subcommand forwards all remaining arguments to its implementation under
``tools/music/studio_bench``; run ``python tools/bench_studio.py <command> --help``
for command-specific options.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMMANDS = {
    "idmt": ("IDMT-SMT-Drums v2 onset transcription benchmark",
             "tools.music.studio_bench.eval_idmt_drums"),
    "slakh": ("Slakh2100 full-pipeline transcription benchmark",
              "tools.music.studio_bench.eval_slakh"),
    "guitarset": ("GuitarSet v1.1.0 guitar transcription benchmark",
                  "tools.music.studio_bench.eval_guitarset"),
    "musdb": ("MUSDB18-HQ 4-stem separation benchmark",
              "tools.music.studio_bench.eval_musdb"),
    "report": ("Regenerate accuracy_benchmark.png, results/TEST_DATA_EN.md, tables/*.csv",
               "tools.music.studio_bench.report"),
    "gate": ("Check accuracy non-regression and speed guardrails",
             "tools.music.studio_bench.gate"),
    "prepare-slakh": ("Download the deterministic Slakh2100 test subset",
                      "tools.music.studio_bench.prepare_slakh"),
}


def usage() -> str:
    width = max(len(name) for name in COMMANDS)
    lines = ["usage: bench_studio.py <command> [options]", "", "commands:"]
    for name, (help_text, _module) in COMMANDS.items():
        lines.append(f"  {name:<{width}}  {help_text}")
    lines += [
        "",
        "Run 'bench_studio.py <command> --help' for command-specific options.",
        "End-to-end suite: PYTHON=/path/to/venv/bin/python bash benchmark/accuracy/studio/run_benchmarks.sh",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    command, rest = argv[0], argv[1:]
    entry = COMMANDS.get(command)
    if entry is None:
        print(f"bench_studio.py: unknown command {command!r}\n", file=sys.stderr)
        print(usage(), file=sys.stderr)
        return 2
    module = importlib.import_module(entry[1])
    result = module.main(rest)
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
