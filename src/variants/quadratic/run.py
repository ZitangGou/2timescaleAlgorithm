"""Run the quadratic comparison on the saved linear/ZOH day-ahead schedule."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
LINEAR = HERE.parent / "linear_sec60_w040_actualpv"
ZOH = HERE.parent / "full_18h"
REPO = HERE.parents[3]
INTERVAL = 60
FULL_STEPS = 64_800
STATIONS = 11


def read_frame(path):
    return pd.read_csv(path, index_col=0, float_precision="round_trip")


def calculate_metrics(result, steps):
    pf = result / "realtime_cplx" / "powerflow"
    source_columns = [f"P_from_Source_N{i}" for i in range(1, STATIONS + 1)]
    powers = pd.read_csv(pf / "p_ins.csv", usecols=source_columns).to_numpy()
    soc = read_frame(pf / "SOCs.csv").to_numpy()
    braking = read_frame(pf / "p_bras.csv")
    prices = read_frame(result / "PV_Price_Noised.csv")["PRICE"].to_numpy()[:steps]
    reference = read_frame(result / "dayahead" / "filled" / "SOCs.csv").to_numpy()
    if len(braking) != steps or len(reference) != steps + 1:
        raise ValueError("Incomplete braking or SOC reference history")
    if any(len(values) != steps or not np.isfinite(values).all() for values in (powers, soc, prices)):
        raise ValueError("Incomplete or invalid replay history")

    purchase = float(np.maximum(powers, 0).sum(axis=1) @ prices / 3.6)
    equivalent = purchase + float((50 - soc[-1]).sum() * 5 * prices[-1])
    return {
        "steps": steps,
        "purchase_cost": purchase,
        "equivalent_cost": equivalent,
        "soc_tracking_rmse_pp": float(np.sqrt(np.mean((soc - reference[1:]) ** 2))),
        "braking_dissipation_mwh": float(braking.sum().sum() / 3600),
        "terminal_mean_soc_pct": float(soc[-1].mean()),
        "reference_min_pct": float(reference.min()),
        "reference_max_pct": float(reference.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("smoke", "full"))
    case = parser.parse_args().case
    steps = FULL_STEPS if case == "full" else 180
    case_dir = HERE / case
    result = case_dir / "result"
    case_dir.mkdir(exist_ok=True)
    result.mkdir(exist_ok=False)
    start = datetime.now().astimezone()

    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import log_mixed_quadratic as runner
    from Funcs.OPF.efficiencyOPF import realTimeEfficiencyOPF

    model_dir = case_dir / "solver_models"
    model_dir.mkdir()
    realTimeEfficiencyOPF._CPLX_GRB_DIR = model_dir

    linear_result = LINEAR / "result"
    baseline = read_frame(linear_result / "PV_Price_Noised.csv")
    if case == "smoke":
        class ShortRunProcess(runner.Process):
            def load_PV_Price_different(self, *args, **kwargs):
                # The standard short-run entry point downsamples the entire day.
                profile = baseline.iloc[: steps + 1].copy()
                profile.index = pd.to_datetime(profile.index)
                profile.columns = [int(column) if column.isdigit() else column for column in profile.columns]
                return profile.reset_index()

        runner.Process = ShortRunProcess

    fixed_plan = {}
    for csv in sorted((linear_result / "dayahead").glob("*.csv")):
        if csv.read_bytes() != (ZOH / "result" / "dayahead" / csv.name).read_bytes():
            raise ValueError(f"The linear and ZOH day-ahead plans differ in {csv.name}")
        fixed_plan[csv.stem] = read_frame(csv)

    interpolate = runner.SOCInterpolate
    full_reference = interpolate(fixed_plan["SOCs"].copy(), INTERVAL, FULL_STEPS, STATIONS, "quadratic")
    np.testing.assert_array_equal(full_reference.to_numpy()[::INTERVAL], fixed_plan["SOCs"].to_numpy())
    if not np.isfinite(full_reference.to_numpy()).all():
        raise ValueError("Nonfinite quadratic SOC reference")

    def saved_day_ahead_plan(**kwargs):
        if kwargs["delta_t"] != INTERVAL or kwargs["schedule_horizon"] != steps // INTERVAL:
            raise ValueError("Unexpected day-ahead horizon or interval")
        actual = read_frame(result / "PV_Price_Noised.csv")
        pd.testing.assert_frame_equal(actual, baseline.iloc[: steps + 1], check_exact=True)
        print(f"Verified the operating inputs and reused the shared day-ahead plan from {linear_result / 'dayahead'}", flush=True)
        return {
            name: frame.iloc[: steps // INTERVAL + (name == "SOCs")].copy()
            for name, frame in fixed_plan.items()
        }

    def interpolate_soc_only(frame, interval, horizon, stations, method="linear"):
        if frame is not None and frame.columns[0].startswith("SOC_"):
            return full_reference.iloc[: horizon + 1].copy()
        return interpolate(frame, interval, horizon, stations, "linear")

    runner.dayAhead_OPF_efficiency_avg = saved_day_ahead_plan
    runner.SOCInterpolate = interpolate_soc_only
    original = shlex.split((LINEAR / "command.txt").read_text())
    arguments = original[original.index("log_mixed_ipopt.py") + 1 :]
    arguments[arguments.index("--result-dir") + 1] = str(result)
    arguments[arguments.index("--horizon-hours") + 1] = str(steps / 3600)
    arguments[arguments.index("--soc-interp") + 1] = "quadratic"
    sys.argv = ["log_mixed_quadratic.py", *arguments]
    (case_dir / "runner_arguments.txt").write_text(shlex.join(sys.argv) + "\n")
    runner.main()

    stage = json.loads((result / "realtime_cplx" / "cplx_stage.json").read_text())
    if (stage["status"], stage["offline_horizon"], stage["online_horizon"], stage["cplx_weight_track"]) != (
        "cplx_complete", steps, 15, 40
    ):
        raise ValueError("Unexpected realtime settings or incomplete run")
    nodes = read_frame(result / "dayahead" / "SOCs.csv").to_numpy()
    np.testing.assert_array_equal(nodes, fixed_plan["SOCs"].to_numpy()[: len(nodes)])
    metrics = calculate_metrics(result, steps)
    if case == "full":
        linear = calculate_metrics(linear_result, steps)
        comparisons = {
            "Zero-order hold": calculate_metrics(ZOH / "result", steps),
            "Linear": linear,
            "Quadratic": metrics,
        }
        pd.DataFrame.from_dict(comparisons, orient="index").to_csv(case_dir / "comparison.csv", index_label="method")
        for metric in ("purchase_cost", "equivalent_cost"):
            metrics[f"{metric}_change_vs_linear_pct"] = (metrics[metric] / linear[metric] - 1) * 100
    end = datetime.now().astimezone()
    metrics.update(started_at=start.isoformat(), completed_at=end.isoformat(),
                   wall_hours=(end - start).total_seconds() / 3600)
    (case_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
