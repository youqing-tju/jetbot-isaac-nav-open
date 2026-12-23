#!/usr/bin/env python3
"""Compose three matched Office runs into one A/B/C comparison video."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.visualization.office_abc_video import build_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    parser.add_argument("--c", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    subprocess.run(build_command(args.a, args.b, args.c, args.out), check=True)


if __name__ == "__main__":
    main()
