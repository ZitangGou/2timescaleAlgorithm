"""CLI for self-contained traction dispatch examples."""

import argparse
from pathlib import Path

from .inputs import generate
from .study import run, verify


def commands():
    parser = argparse.ArgumentParser(
        prog="python -m rail_dispatch", description=__doc__
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    check = sub.add_parser("verify", help="verify a completed output directory")
    check.add_argument("folder", type=Path)
    gen = sub.add_parser("generate", help="generate a synthetic CSV case")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--stations", type=int, default=3)
    gen.add_argument("--seconds", type=int, default=180)
    gen.add_argument("--headway", type=int, default=294)
    gen.add_argument(
        "--jitter", type=int, default=0, help="day-ahead headway half-width in seconds"
    )
    gen.add_argument(
        "--pv-scale", type=float, default=1, help="multiply day-ahead PV only"
    )
    gen.add_argument(
        "--ar1", action="store_true", help="add correlated errors to day-ahead PV"
    )
    gen.add_argument("--seed", type=int, default=101)

    for name, description in [
        ("demo", "generate and dispatch a 180-second example"),
        ("run", "simulate rolling control on CSV inputs"),
        ("compare", "compare coupled, station-level and binary controllers"),
        ("ablation", "test tracking on and off with shared binary SOC nodes"),
        ("offline", "solve a full-horizon NLP with IPOPT"),
    ]:
        p = sub.add_parser(name, help=description)
        p.add_argument("--out", type=Path, required=True, help="new run directory")
        if name != "demo":
            p.add_argument("case", type=Path)
        p.add_argument("--capacity", type=float, default=500, help="kWh per battery")
        if name == "offline":
            p.add_argument(
                "--warm", type=Path, help="completed single-controller run directory"
            )
            p.add_argument("--iterations", type=int, default=900)
            p.set_defaults(steps=None)
            continue
        p.add_argument(
            "--horizon",
            type=int,
            default=4 if name == "demo" else 15,
            help="prediction steps",
        )
        p.add_argument(
            "--interval", type=int, default=60, help="day-ahead interval in seconds"
        )
        p.add_argument(
            "--dwell",
            choices=("demand", "legacy"),
            default="demand",
            help="sign of stopped-train loads in the preliminary day-ahead power flow",
        )
        p.add_argument(
            "--steps",
            type=int,
            help="stop after this many controls, keeping the full day-ahead plan",
        )
        p.add_argument(
            "--interpolation", choices=("linear", "hold", "quadratic"), default="linear"
        )
        if name == "run":
            p.add_argument(
                "--soc-nodes",
                type=Path,
                help="reuse a saved SOC node file, bypassing the planner",
            )
        if name in ("demo", "run"):
            p.add_argument(
                "--scheme", choices=("coupled", "station", "binary"), default="coupled"
            )
            p.add_argument(
                "--planner",
                choices=("continuous", "binary"),
                help="override default day-ahead formulation",
            )
            p.add_argument(
                "--tracking", type=float, default=1, help="squared SOC error weight"
            )
            p.add_argument(
                "--bound",
                type=float,
                help="nonlinear SOC error bound in percentage points",
            )
            p.add_argument("--budget", type=float, help="controller budget in seconds")
            p.add_argument(
                "--one-way",
                action="store_true",
                help="map nonlinear net powers to one direction",
            )
    return parser


def main():
    args = commands().parse_args()
    if args.mode == "verify":
        print(f"Verified {verify(args.folder)} files and completion status")
        return
    if args.mode == "generate":
        generate(
            args.out,
            stations=args.stations,
            seconds=args.seconds,
            headway=args.headway,
            jitter=args.jitter,
            pv_scale=args.pv_scale,
            ar1=args.ar1,
            seed=args.seed,
        )
        print(f"Synthetic inputs written to {args.out}")
        return
    summaries = run(args)
    for name, row in summaries.items():
        print(
            f"{name:14s} {row['steps']}/{row['total_seconds']} steps    "
            f"purchase {row['purchase_cost']:.5f}    equivalent {row['equivalent_cost']:.5f}    "
            f"linear fallback {row['stages'].get('linear', 0)}"
        )
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as e:
        raise SystemExit(f"Output exists. Choose a new directory. {e.filename}")
    except (
        FileNotFoundError,
        ModuleNotFoundError,
        ValueError,
        ArithmeticError,
        RuntimeError,
    ) as e:
        raise SystemExit(str(e))
