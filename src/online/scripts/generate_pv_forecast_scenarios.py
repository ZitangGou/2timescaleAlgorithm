#!/usr/bin/env python
"""Generate smoothed day-ahead PV forecast candidates from real PV data."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    REPO_ROOT
    / "Data"
    / "PVs"
    / "pv_input.xlsx"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "Data" / "PV" / "forecast_smoothing_B1_seed15_simday_1min"
DEFAULT_WINDOWS = [3, 5, 10, 15, 30, 60]
DEFAULT_SEED = 15


@dataclass(frozen=True)
class PVScenario:
    window_minutes: int
    output_csv: Path


def parse_windows(value: str | None) -> list[int]:
    if not value:
        return list(DEFAULT_WINDOWS)
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def resolve_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def load_source(
    source: Path,
    seed: int,
    selected_date: str | None = None,
) -> tuple[pd.DataFrame, str, str, float]:
    df = pd.read_excel(source, parse_dates=["time"])
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "time" not in df.columns:
        raise ValueError(f"source is missing a time column: {source}")
    value_cols = [col for col in df.columns if col != "time"]
    if len(value_cols) != 1:
        raise ValueError(f"expected exactly one PV column, found {value_cols}")

    original_col = value_cols[0]
    df = df[["time", original_col]].rename(columns={original_col: "PV"})
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time", keep="first")
    if selected_date is None:
        unique_dates = df["time"].dt.date.unique()
        daily_frames = [df[df["time"].dt.date == day] for day in unique_dates]
        random.seed(seed)
        df = random.choices(daily_frames, k=1)[0].copy()
    else:
        date_value = pd.to_datetime(selected_date).date()
        df = df[df["time"].dt.date == date_value].copy()
        if df.empty:
            raise ValueError(f"selected date has no PV rows: {selected_date}")
    selected_day = str(df["time"].dt.date.iloc[0])
    df = df.set_index("time")
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="1min")
    df = df.reindex(full_index).interpolate("time").ffill().bfill()
    unit_scale_factor = 1.0
    if df["PV"].max() > 50:
        df["PV"] = df["PV"] / 1000
        unit_scale_factor = 1000.0
    df.index.name = "time"
    return df.reset_index(), str(original_col), selected_day, unit_scale_factor


def smooth_to_1min(original: pd.DataFrame, window_minutes: int) -> pd.DataFrame:
    indexed = original.set_index("time")[["PV"]]
    target_index = indexed.index
    coarse = indexed.resample(f"{window_minutes}min").mean()
    smooth = coarse.reindex(target_index).interpolate("time").ffill().bfill()
    smooth.index.name = "time"
    return smooth.reset_index()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(path, index=False)


def metadata_for(
    *,
    source: Path,
    output_csv: Path,
    original_col: str,
    seed: int,
    selected_day: str,
    unit_scale_factor: float,
    df: pd.DataFrame,
    scenario: PVScenario | None,
) -> dict:
    meta = {
        "source_excel": str(source),
        "output_csv": str(output_csv),
        "original_pv_column": original_col,
        "selection_seed": seed,
        "selected_day": selected_day,
        "unit_scale_factor": unit_scale_factor,
        "unit_scale_note": (
            "PV divided by 1000 to match MyProcess.load_PV_same/load_PV_different"
            if unit_scale_factor != 1.0
            else "PV kept in source units"
        ),
        "output_columns": list(df.columns),
        "rows": int(len(df)),
        "time_start": pd.to_datetime(df["time"]).min().strftime("%Y-%m-%d %H:%M:%S"),
        "time_end": pd.to_datetime(df["time"]).max().strftime("%Y-%m-%d %H:%M:%S"),
        "output_resolution": "1min",
    }
    if scenario is None:
        meta.update({"scenario": "original", "window_minutes": None, "method": "none"})
    else:
        meta.update(
            {
                **asdict(scenario),
                "output_csv": str(output_csv),
                "scenario": f"smooth_{scenario.window_minutes:03d}min",
                "window_minutes": int(scenario.window_minutes),
                "method": "resample_mean_then_time_interpolate_to_1min",
            }
        )
    return meta


def write_metadata(metadata: dict, csv_path: Path) -> None:
    csv_path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_scenarios(output_root: Path, windows: list[int]) -> list[PVScenario]:
    return [
        PVScenario(
            window_minutes=window,
            output_csv=(
                output_root
                / f"smooth_{window:03d}min"
                / f"pv_forecast_B1_seed15_simday_smooth_{window:03d}min_1min.csv"
            ),
        )
        for window in windows
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate smoothed 1min day-ahead PV forecast candidates."
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE.relative_to(REPO_ROOT)))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT.relative_to(REPO_ROOT)))
    parser.add_argument("--windows", default=",".join(str(w) for w in DEFAULT_WINDOWS))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--selected-date",
        default=None,
        help="Optional YYYY-MM-DD override. Defaults to the day selected by load_PV_same(seed).",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = resolve_path(args.source)
    output_root = resolve_path(args.output_root)
    windows = parse_windows(args.windows)

    original_csv = output_root / "original_B1_seed15_simday_1min.csv"
    scenarios = build_scenarios(output_root, windows)

    print(f"source: {source}", flush=True)
    print(f"output_root: {output_root}", flush=True)
    print(f"windows: {windows}", flush=True)
    print(f"seed: {args.seed}", flush=True)
    if args.dry_run:
        print(f"original -> {original_csv}", flush=True)
        for scenario in scenarios:
            print(f"smooth_{scenario.window_minutes:03d}min -> {scenario.output_csv}", flush=True)
        return

    original, original_col, selected_day, unit_scale_factor = load_source(
        source,
        seed=args.seed,
        selected_date=args.selected_date,
    )
    print(f"selected_day: {selected_day}", flush=True)
    print(f"unit_scale_factor: {unit_scale_factor:g}", flush=True)
    if not (args.skip_existing and original_csv.is_file()):
        write_csv(original, original_csv)
        write_metadata(
            metadata_for(
                source=source,
                output_csv=original_csv,
                original_col=original_col,
                seed=args.seed,
                selected_day=selected_day,
                unit_scale_factor=unit_scale_factor,
                df=original,
                scenario=None,
            ),
            original_csv,
        )
        print(f"WROTE {original_csv} rows={len(original)}", flush=True)
    else:
        print(f"SKIP existing: {original_csv}", flush=True)

    index_rows = []
    for scenario in scenarios:
        smooth = smooth_to_1min(original, scenario.window_minutes)
        if args.skip_existing and scenario.output_csv.is_file():
            print(f"SKIP existing: {scenario.output_csv}", flush=True)
        else:
            write_csv(smooth, scenario.output_csv)
            write_metadata(
                metadata_for(
                    source=source,
                    output_csv=scenario.output_csv,
                    original_col=original_col,
                    seed=args.seed,
                    selected_day=selected_day,
                    unit_scale_factor=unit_scale_factor,
                    df=smooth,
                    scenario=scenario,
                ),
                scenario.output_csv,
            )
            print(
                f"WROTE {scenario.output_csv} rows={len(smooth)} "
                f"window={scenario.window_minutes}min",
                flush=True,
            )
        index_rows.append(
            {
                "scenario": f"smooth_{scenario.window_minutes:03d}min",
                "window_minutes": scenario.window_minutes,
                "csv": str(scenario.output_csv),
            }
        )

    pd.DataFrame(index_rows).to_csv(output_root / "scenario_index.csv", index=False)
    summary = {
        "source_excel": str(source),
        "output_root": str(output_root),
        "original_csv": str(original_csv),
        "selection_seed": args.seed,
        "selected_day": selected_day,
        "unit_scale_factor": unit_scale_factor,
        "windows_minutes": windows,
        "rows": int(len(original)),
        "time_start": pd.to_datetime(original["time"]).min().strftime("%Y-%m-%d %H:%M:%S"),
        "time_end": pd.to_datetime(original["time"]).max().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (output_root / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
