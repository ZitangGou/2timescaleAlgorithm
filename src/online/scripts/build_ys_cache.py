#!/usr/bin/env python
"""Build a Ys cache for one traction CSV / horizon without running OPF."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Funcs.controlParams import Params  # noqa: E402
from MyProcess import Process  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon-hours", type=float, required=True)
    ap.add_argument("--traction-csv", required=True)
    ap.add_argument("--cache-dir", default="Data/Ys_cache")
    args = ap.parse_args()

    horizon = int(round(args.horizon_hours * 3600))
    p = Params()
    p.offline_horizon = horizon
    p.address_DF = str(Path(args.traction_csv).expanduser().resolve())

    prcs = Process(p)
    prcs.compute_DFs()
    prcs.compute_Ys_cached(args.cache_dir)
    print(f"done horizon={horizon} n={len(prcs.Ys)}")


if __name__ == "__main__":
    main()
