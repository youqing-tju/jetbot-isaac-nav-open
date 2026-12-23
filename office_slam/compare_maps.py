#!/usr/bin/env python3
"""Compare Office SLAM maps on a common occupancy grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compare_occupancy(reference, candidate):
    reference = np.asarray(reference, dtype=bool)
    candidate = np.asarray(candidate, dtype=bool)
    if reference.shape != candidate.shape:
        raise ValueError("Occupancy grids must have the same shape")
    extra = candidate & ~reference
    missing = reference & ~candidate
    return {
        "cells": int(reference.size),
        "extra_occupied": int(extra.sum()),
        "missing_occupied": int(missing.sum()),
        "changed_cells": int((extra | missing).sum()),
        "reference_occupied": int(reference.sum()),
        "candidate_occupied": int(candidate.sum()),
    }


def _read_pgm(path):
    raw = Path(path).read_bytes()
    header, data = raw.split(b"\n255\n", 1)
    magic, width, height = header.split()
    if magic != b"P5":
        raise ValueError("Expected a binary P5 PGM")
    array = np.frombuffer(data, dtype=np.uint8).reshape(int(height), int(width))
    return array < 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    metrics = compare_occupancy(_read_pgm(args.reference), _read_pgm(args.candidate))
    text = json.dumps(metrics, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
