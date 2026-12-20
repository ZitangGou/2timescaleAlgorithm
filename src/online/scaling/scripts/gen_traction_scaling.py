#!/usr/bin/env python
"""Generate traction-operation CSV scenarios for sensitivity studies.

The active simulation path consumes a long per-second traction topology CSV and
then builds ``DFs`` with ``Process.compute_DFs()``.  This script creates several
such CSVs with controlled departure-headway jitter.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]  # 副本位于 scaling_22_station/scripts/
TRACTION_ROOT = REPO_ROOT / "Funcs" / "TractionDataCreate"
TRACTION_FUNCS = TRACTION_ROOT / "Funcs"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TRACTION_FUNCS) not in sys.path:
    sys.path.insert(0, str(TRACTION_FUNCS))

from Funcs.utils.repo_paths import repo_path


@dataclass(frozen=True)
class TractionScenarioConfig:
    output_csv: Path
    output_drop_location_csv: Path
    horizon_seconds: int = 24 * 60 * 60
    base_headway_seconds: int = 294
    jitter_seconds: int = 0
    seed: int = 15
    tss_num: int = 11
    stop_time: int = 35


def build_departure_times(
    horizon_seconds: int,
    base_headway_seconds: int = 294,
    jitter_seconds: int = 0,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Return departure seconds using bounded uniform ``base_headway +/- jitter``.

    ``jitter_seconds=0`` gives the strict no-disturbance timetable.
    """

    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be positive")
    if base_headway_seconds <= 0:
        raise ValueError("base_headway_seconds must be positive")
    if jitter_seconds < 0:
        raise ValueError("jitter_seconds must be non-negative")
    if jitter_seconds >= base_headway_seconds:
        raise ValueError("jitter_seconds must be smaller than base_headway_seconds")

    rng = rng or np.random.default_rng()
    departure_times = []
    next_departure = 0
    while next_departure < horizon_seconds:
        departure_times.append(int(next_departure))
        if jitter_seconds == 0:
            interval = base_headway_seconds
        else:
            interval = base_headway_seconds + int(
                rng.integers(-jitter_seconds, jitter_seconds + 1)
            )
        next_departure += interval
    return departure_times


def _load_traction_system(tss_num: int):
    import pandas as pd

    from Funcs.TractionDataCreate.Funcs.tractionSystem import TractionSystem

    info_dir = Path(TSS_INFO_DIR) if TSS_INFO_DIR else repo_path("Funcs", "TractionDataCreate", "dataset", "tss_information")
    tss_locations = (
        pd.read_csv(info_dir / "tss_information.csv")["location"].to_list()[:tss_num]
    )
    stopping_times_up = (
        pd.read_csv(info_dir / "stopping_second_up.csv")
        .astype(int)["stopping_second_up"]
        .to_list()[:tss_num]
    )
    stopping_times_down = (
        pd.read_csv(info_dir / "stopping_second_down.csv")
        .astype(int)["stopping_second_down"]
        .to_list()[:tss_num]
    )
    return TractionSystem(
        tss_locations,
        stopping_times_up=stopping_times_up,
        stopping_times_down=stopping_times_down,
    )


def _next_train_name(up_train_list: list[Train], down_train_list: list[Train], tss_num: int) -> int:
    active_trains = up_train_list + down_train_list
    next_name = max(x.name for x in active_trains) + 1 if active_trains else tss_num + 1
    for name in range(tss_num + 1, next_name):
        if name not in [x.name for x in active_trains]:
            return name
    return next_name


def _insert_departures(
    current_second: int,
    departure_set: set[int],
    up_train_list: list[Train],
    down_train_list: list[Train],
    tss_list,
    tss_locations: list[float],
    tss_num: int,
    stop_time: int,
) -> None:
    from Funcs.TractionDataCreate.Funcs.train import Train

    if current_second not in departure_set:
        return

    up_name = _next_train_name(up_train_list, down_train_list, tss_num)
    up_train = Train(
        up_name,
        min(tss_locations),
        direction=1,
        stop_time=stop_time,
        initial_wait_time=0,
        traction_system=tss_list,
    )
    up_train_list.insert(0, up_train)

    down_name = _next_train_name(up_train_list, down_train_list, tss_num)
    down_train = Train(
        down_name,
        max(tss_locations),
        direction=-1,
        stop_time=stop_time,
        initial_wait_time=0,
        traction_system=tss_list,
    )
    # Match the legacy generated CSV timing for down-direction terminal trains.
    # The existing baseline keeps the initial stopped state one recorded second
    # longer at the max-location terminal.
    down_train.initial_wait_time += 1
    down_train_list.insert(0, down_train)


def _remove_finished_trains(up_train_list, down_train_list, tss_locations) -> None:
    if up_train_list and up_train_list[-1].location >= max(tss_locations):
        if up_train_list[-1].timer == up_train_list[-1].stop_time:
            up_train_list.pop(-1)
    if down_train_list and down_train_list[-1].location <= min(tss_locations):
        if down_train_list[-1].timer == down_train_list[-1].stop_time:
            down_train_list.pop(-1)


def _finalize_traction_dataframe(df: pd.DataFrame, include_location: bool) -> pd.DataFrame:
    import pandas as pd

    df = df.copy()
    df.loc[df["P"] == 0, "P"] = 0.4
    df.loc[(df["class"] == 0) & (df["stopping"] > 0), "P"] = 0.4
    df.loc[df["class"] == 1, "P"] = 0
    df["E"] = 0.0
    df.loc[df["class"] == 1, "E"] = 1593
    df["Rs"] = 0.0
    df.loc[df["class"] == 1, "Rs"] = 0.02
    df["V"] = 1500.0

    distance_cols = [
        "distance_preTss",
        "distance_postTss",
        "distance_upPre",
        "distance_upPost",
        "distance_downPre",
        "distance_downPost",
    ]
    for col in distance_cols:
        df.loc[df[col] != -1, col] = df.loc[df[col] != -1, col] / 1000
    df["E"] = df["E"] / 1000
    if not include_location:
        df = df.drop(columns=["location"])
    return df


def generate_traction_scenario(config: TractionScenarioConfig) -> dict:
    import pandas as pd

    from Funcs.TractionDataCreate.Funcs.topology import topology
    from Funcs.TractionDataCreate.Funcs.trainSystem import TrainSystem

    rng = np.random.default_rng(config.seed)
    departure_times = build_departure_times(
        horizon_seconds=config.horizon_seconds,
        base_headway_seconds=config.base_headway_seconds,
        jitter_seconds=config.jitter_seconds,
        rng=rng,
    )
    departure_set = set(departure_times)

    tss_list = _load_traction_system(config.tss_num)
    tss_locations = [tss.location for tss in tss_list]
    up_train_list, down_train_list = TrainSystem(
        [],
        [],
        num_tss=len(tss_list),
        stop_time=config.stop_time,
        rdm_wait=False,
        max_wait_time=60,
        initial_wait_time=[],
        traction_system=tss_list,
    )

    with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Setting an item of incompatible dtype",
                category=FutureWarning,
            )
            initial_df = topology(tss_list, up_train_list, down_train_list)

    iter_dfs = [initial_df]
    for second in range(config.horizon_seconds):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Setting an item of incompatible dtype",
                category=FutureWarning,
            )
            iter_df = topology(tss_list, up_train_list, down_train_list)
        iter_dfs.append(iter_df)

        _remove_finished_trains(up_train_list, down_train_list, tss_locations)
        for train in up_train_list:
            train.train_update(iter_df)
            train.simulation(
                duration=1,
                min_tss_location=min(tss_locations),
                max_tss_location=max(tss_locations),
            )

        _insert_departures(
            second,
            departure_set,
            up_train_list,
            down_train_list,
            tss_list,
            tss_locations,
            config.tss_num,
            config.stop_time,
        )
        for train in down_train_list:
            train.train_update(iter_df)
            train.simulation(
                duration=1,
                min_tss_location=min(tss_locations),
                max_tss_location=max(tss_locations),
            )

    df_raw = pd.concat(iter_dfs, axis=0, ignore_index=True)
    df_with_location = _finalize_traction_dataframe(df_raw, include_location=True)
    df_without_location = df_with_location.copy()

    config.output_drop_location_csv.parent.mkdir(parents=True, exist_ok=True)
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_with_location.to_csv(config.output_drop_location_csv, index=False)
    df_without_location.to_csv(config.output_csv, index=False)

    metadata = {
        **asdict(config),
        "output_csv": str(config.output_csv),
        "output_drop_location_csv": str(config.output_drop_location_csv),
        "jitter_mode": "bounded_uniform_seconds",
        "departure_count_each_direction": len(departure_times),
        "first_departures": departure_times[:10],
        "last_departure": departure_times[-1] if departure_times else None,
        "rows": int(len(df_without_location)),
    }
    metadata_path = config.output_csv.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return metadata


def _parse_jitters(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def generate_scenario_batch(
    output_dir: Path,
    jitters: Iterable[int],
    horizon_seconds: int,
    base_headway_seconds: int,
    seed: int,
    tss_num: int,
) -> pd.DataFrame:
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for jitter in jitters:
        stem = f"traction_headway_jitter_{jitter:03d}_seed{seed}"
        metadata = generate_traction_scenario(
            TractionScenarioConfig(
                output_csv=output_dir / f"{stem}.csv",
                output_drop_location_csv=output_dir / f"{stem}_dropLocation.csv",
                horizon_seconds=horizon_seconds,
                base_headway_seconds=base_headway_seconds,
                jitter_seconds=jitter,
                seed=seed,
                tss_num=tss_num,
            )
        )
        records.append(metadata)

    index_df = pd.DataFrame(records)
    index_df.to_csv(output_dir / "scenario_index.csv", index=False)
    return index_df


TSS_INFO_DIR = None  # 由 --tss-info-dir 覆盖；扩展性副本专用


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate traction-operation CSVs with bounded headway jitter."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/sensitivity/headway_jitter/inputs/traction"),
    )
    parser.add_argument("--jitters", default="0,5,10,20,30")
    parser.add_argument("--horizon-seconds", type=int, default=24 * 60 * 60)
    parser.add_argument("--base-headway-seconds", type=int, default=294)
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--tss-num", type=int, default=11)
    parser.add_argument("--tss-info-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    global TSS_INFO_DIR
    args = parse_args()
    TSS_INFO_DIR = args.tss_info_dir
    index_df = generate_scenario_batch(
        output_dir=args.output_dir,
        jitters=_parse_jitters(args.jitters),
        horizon_seconds=args.horizon_seconds,
        base_headway_seconds=args.base_headway_seconds,
        seed=args.seed,
        tss_num=args.tss_num,
    )
    print(index_df[["jitter_seconds", "departure_count_each_direction", "rows", "output_csv"]])


if __name__ == "__main__":
    main()
