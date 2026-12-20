#!/usr/bin/env python
"""Generate day-ahead load-average forecasts from traction jitter scenarios."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)

REPO_ROOT = Path(__file__).resolve().parents[2]  # 副本位于 scaling_22_station/scripts/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_TRACTION_ROOT = REPO_ROOT / "Data" / "Traction" / "headway_jitter_294s_seed15"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "Data" / "load_avg" / "headway_jitter_294s_seed15"
DEFAULT_JITTERS = [0, 3, 5, 10, 15, 20, 30]
TSS_NUM = 11  # 由 --tss-num 覆盖；扩展性副本专用


@dataclass(frozen=True)
class LoadAvgScenario:
    jitter_seconds: int
    traction_csv: Path
    output_csv: Path


def parse_jitters(value: str | None) -> list[int]:
    if not value:
        return list(DEFAULT_JITTERS)
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def build_scenarios(
    traction_root: Path, output_root: Path, jitters: list[int], seed: int
) -> list[LoadAvgScenario]:
    scenarios = []
    for jitter in jitters:
        scenarios.append(
            LoadAvgScenario(
                jitter_seconds=jitter,
                traction_csv=(
                    traction_root
                    / f"jitter_{jitter:03d}"
                    / f"traction_headway_jitter_{jitter:03d}_seed{seed}.csv"
                ),
                output_csv=(
                    output_root
                    / f"jitter_{jitter:03d}"
                    / f"load_avg_headway_jitter_{jitter:03d}_seed{seed}.csv"
                ),
            )
        )
    return scenarios


def generate_one(scenario: LoadAvgScenario, horizon_hours: int, sec_interval: int) -> dict:
    from Funcs.LD.loadDistribuePowerFlowOrgComplete import (
        loadDistributePowerFlowOrgComplete,
    )
    from Funcs.controlParams import Params
    from MyProcess import Process

    if not scenario.traction_csv.is_file():
        raise FileNotFoundError(f"traction CSV not found: {scenario.traction_csv}")

    params = Params()
    params.nums_Tss = int(TSS_NUM)
    params.offline_horizon = int(horizon_hours * 60 * 60)
    params.v_train_max = 2
    params.v_train_min = 1
    params.v_tss_max = 2
    params.v_tss_min = 1
    params.p_in_max = 20
    params.p_in_min = -20
    params.j_in_max = 20
    params.j_in_min = -20
    params.address_DF = str(scenario.traction_csv)

    process = Process(params)
    process.compute_DFs()
    process.compute_Ys()
    _, load_avg = loadDistributePowerFlowOrgComplete(
        LD_start=0,
        LD_horizon=params.offline_horizon,
        DFs=process.DFs,
        DFs_noStop=process.DFs_noStop,
        PV_Price=None,
        Ys=process.Ys,
        Ycs=process.Ycs,
        Yrs=process.Yrs,
        params=params,
        sec_interval=sec_interval,
        in_PV=False,
    )

    scenario.output_csv.parent.mkdir(parents=True, exist_ok=True)
    load_avg.to_csv(scenario.output_csv, index=False)
    metadata = {
        **asdict(scenario),
        "traction_csv": str(scenario.traction_csv),
        "output_csv": str(scenario.output_csv),
        "horizon_hours": horizon_hours,
        "offline_horizon": params.offline_horizon,
        "sec_interval": sec_interval,
        "rows": int(len(load_avg)),
        "columns": list(load_avg.columns),
    }
    scenario.output_csv.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    return metadata


def csv_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return max(0, sum(1 for _ in f) - 1)


def existing_covers_horizon(path: Path, expected_rows: int) -> bool:
    if not path.is_file():
        return False
    metadata_path = path.with_suffix(".metadata.json")
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text())
            if int(metadata.get("rows", -1)) >= expected_rows:
                return True
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return csv_data_rows(path) >= expected_rows


def worker_log_path(
    worker_log_dir: Path, jitter_seconds: int, seed: int, horizon_hours: int
) -> Path:
    return worker_log_dir / (
        f"generate_load_avg_jitter_{jitter_seconds:03d}_seed{seed}_{horizon_hours}h.log"
    )


def run_scenario(
    scenario: LoadAvgScenario,
    horizon_hours: int,
    sec_interval: int,
    seed: int,
    worker_log_dir: Path | None,
) -> dict:
    if worker_log_dir is None:
        return generate_one(
            scenario,
            horizon_hours=horizon_hours,
            sec_interval=sec_interval,
        )

    worker_log = worker_log_path(
        worker_log_dir,
        jitter_seconds=scenario.jitter_seconds,
        seed=seed,
        horizon_hours=horizon_hours,
    )
    with worker_log.open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            return generate_one(
                scenario,
                horizon_hours=horizon_hours,
                sec_interval=sec_interval,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate day-ahead load_avg CSVs from traction jitter scenarios."
    )
    parser.add_argument("--traction-root", default=str(DEFAULT_TRACTION_ROOT.relative_to(REPO_ROOT)))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT.relative_to(REPO_ROOT)))
    parser.add_argument("--jitters", default=None)
    parser.add_argument("--only-jitters", default=None)
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--tss-num", type=int, default=11)
    parser.add_argument("--horizon-hours", type=int, default=2)
    parser.add_argument("--sec-interval", type=int, default=1)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of independent jitter scenarios to generate in parallel.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--worker-log-dir",
        default=None,
        help=(
            "Optional directory for verbose per-scenario generation logs. "
            "Useful for long 18h batches because the legacy load-distribution "
            "solver prints every second."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    global TSS_NUM
    args = parse_args()
    TSS_NUM = int(args.tss_num)
    traction_root = Path(args.traction_root).expanduser()
    if not traction_root.is_absolute():
        traction_root = REPO_ROOT / traction_root
    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root

    jitters = parse_jitters(args.only_jitters or args.jitters)
    scenarios = build_scenarios(traction_root, output_root, jitters, args.seed)
    expected_rows = int(args.horizon_hours * 60 * 60 / args.sec_interval)
    jobs = max(1, int(args.jobs))
    runnable: list[LoadAvgScenario] = []
    worker_log_dir = None
    if args.worker_log_dir:
        worker_log_dir = Path(args.worker_log_dir).expanduser()
        if not worker_log_dir.is_absolute():
            worker_log_dir = REPO_ROOT / worker_log_dir
        worker_log_dir.mkdir(parents=True, exist_ok=True)
    for scenario in scenarios:
        print(
            f"jitter={scenario.jitter_seconds:03d}: "
            f"{scenario.traction_csv} -> {scenario.output_csv}",
            flush=True,
        )
        if args.dry_run:
            continue
        if args.skip_existing and existing_covers_horizon(scenario.output_csv, expected_rows):
            print(
                f"SKIP existing with >= {expected_rows} rows: {scenario.output_csv}",
                flush=True,
            )
            continue
        runnable.append(scenario)

    if args.dry_run or not runnable:
        return

    if jobs == 1:
        for scenario in runnable:
            if worker_log_dir is not None:
                print(
                    "verbose worker log: "
                    f"{worker_log_path(worker_log_dir, scenario.jitter_seconds, args.seed, args.horizon_hours)}",
                    flush=True,
                )
            metadata = run_scenario(
                scenario,
                horizon_hours=args.horizon_hours,
                sec_interval=args.sec_interval,
                seed=args.seed,
                worker_log_dir=worker_log_dir,
            )
            print(
                f"WROTE {metadata['output_csv']} rows={metadata['rows']} "
                f"sec_interval={metadata['sec_interval']}",
                flush=True,
            )
        return

    print(f"Generating {len(runnable)} scenarios with jobs={jobs}", flush=True)
    with ProcessPoolExecutor(max_workers=min(jobs, len(runnable))) as executor:
        futures = {}
        for scenario in runnable:
            if worker_log_dir is not None:
                print(
                    "verbose worker log: "
                    f"{worker_log_path(worker_log_dir, scenario.jitter_seconds, args.seed, args.horizon_hours)}",
                    flush=True,
                )
            future = executor.submit(
                run_scenario,
                scenario,
                args.horizon_hours,
                args.sec_interval,
                args.seed,
                worker_log_dir,
            )
            futures[future] = scenario
        for future in as_completed(futures):
            scenario = futures[future]
            metadata = future.result()
            print(
                f"WROTE {metadata['output_csv']} rows={metadata['rows']} "
                f"sec_interval={metadata['sec_interval']} "
                f"jitter={scenario.jitter_seconds:03d}",
                flush=True,
            )


if __name__ == "__main__":
    main()
