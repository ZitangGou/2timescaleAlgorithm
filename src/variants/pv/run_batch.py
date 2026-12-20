"""Run the eight additional PV forecasts under the saved weight-40 protocol."""

import argparse
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parent
EXPERIMENTS = CAMPAIGN.parent
REPO = EXPERIMENTS.parents[1]
ROBUSTNESS_RUNS = EXPERIMENTS / "r3_4_robustness" / "runs"
BASELINE = ROBUSTNESS_RUNS / "R34-BASELINE"
SOURCE_RUNS = EXPERIMENTS / "pv_real_day_ablation" / "runs"
CASES = (
    ("shape", "Shape1"),
    ("shape", "Shape2"),
    ("shape", "Shape3"),
    ("shape", "Shape4"),
    ("bias", "PV-BIAS-070"),
    ("bias", "PV-BIAS-080"),
    ("bias", "PV-BIAS-120"),
    ("bias", "PV-BIAS-130"),
)
STEPS = 64_800
STATIONS = 11


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def read_option(command, flag):
    return command[command.index(flag) + 1]


def metrics(result, group, name, steps, baseline_actual=None):
    import numpy as np
    import pandas as pd

    stage = json.loads((result / "realtime_cplx/cplx_stage.json").read_text())
    if (stage["status"], stage["offline_horizon"], stage["online_horizon"], stage["cplx_weight_track"]) != (
        "cplx_complete", steps, 15, 40
    ):
        raise ValueError(f"Unexpected stage metadata for {name}")
    actual = result / "PV_Price_Noised.csv"
    if baseline_actual is not None and digest(actual) != baseline_actual:
        raise ValueError(f"Actual PV or tariff differs from the baseline for {name}")
    pf = result / "realtime_cplx/powerflow"
    power_columns = [f"P_from_Source_N{i}" for i in range(1, STATIONS + 1)]
    voltage_columns = [f"Volt_N{i}" for i in range(1, STATIONS + 1)]
    powers = pd.read_csv(pf / "p_ins.csv", usecols=power_columns).to_numpy()
    voltages = pd.read_csv(pf / "vs.csv", usecols=voltage_columns).to_numpy()
    soc = pd.read_csv(pf / "SOCs.csv", usecols=[str(i) for i in range(1, STATIONS + 1)]).to_numpy()
    rates = pd.read_csv(actual, usecols=["PRICE"])["PRICE"].to_numpy()[:steps]
    for label, values in (("power", powers), ("voltage", voltages), ("SOC", soc), ("tariff", rates)):
        if len(values) != steps or not np.isfinite(values).all():
            raise ValueError(f"Incomplete or invalid {label} history for {name}")
    purchase = float(np.maximum(powers, 0).sum(axis=1) @ rates / 3.6)
    equivalent = purchase + float((50.0 - soc[-1]).sum() * 500.0 / 100.0 * rates[-1])
    reverse = np.maximum(-powers, 0)
    voltage_excess = np.maximum(1.2 - voltages, voltages - 1.593)
    return {
        "group": group,
        "case": name,
        "control_steps": steps,
        "purchase_cost": purchase,
        "equivalent_cost": equivalent,
        "terminal_mean_soc_pct": float(soc[-1].mean()),
        "peak_reverse_power_kw": float(reverse.max() * 1000.0),
        "reverse_energy_kwh": float(reverse.sum() / 3.6),
        "reverse_steps_above_0_1_kw": int((reverse > 1e-4).any(axis=1).sum()),
        "max_substation_limit_exceedance_v": float(max(0.0, voltage_excess.max()) * 1000.0),
        "substation_violation_steps_above_0_1_v": int((voltage_excess > 1e-4).any(axis=1).sum()),
    }


def run_case(group, name, forecast, hours, baseline_actual, baseline_stage):
    case = CAMPAIGN / "runs" / name
    case.mkdir(parents=True, exist_ok=False)
    result = case / "result"
    original = shlex.split((BASELINE / "command.txt").read_text())
    args = original[original.index("log_mixed_ipopt.py") + 1:]
    args[args.index("--result-dir") + 1] = str(result)
    args[args.index("--horizon-hours") + 1] = str(hours)
    args += ["--dayahead-pv-csv", str(forecast)]
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(case), *args]
    (case / "command.txt").write_text(shlex.join(command) + "\n")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(REPO), MPLBACKEND="Agg", OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"],
    )
    started = datetime.now().astimezone()
    print(f"{started.isoformat()} START {name}", flush=True)
    try:
        with (case / "run.log").open("wb") as log:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            (case / "pid").write_text(str(process.pid) + "\n")
            returncode = process.wait()
        if returncode:
            raise RuntimeError(f"Solver exited with status {returncode}")
        result_stage = json.loads((result / "realtime_cplx/cplx_stage.json").read_text())
        for field in ("forecast_traction_csv", "actual_traction_csv", "dayahead_load_avg_csv"):
            if result_stage[field] != baseline_stage[field]:
                raise ValueError(f"Baseline input mismatch in {field}")
        if Path(result_stage["dayahead_pv_csv"]) != forecast:
            raise ValueError("Incorrect PV forecast input")
        row = metrics(result, group, name, round(hours * 3600), baseline_actual)
        row["wall_hours"] = (datetime.now().astimezone() - started).total_seconds() / 3600
        write_json(case / "metrics.json", row)
    except Exception as error:
        write_json(case / "status.json", {"status": "failed", "error": str(error)})
        raise
    write_json(case / "status.json", {"status": "verified"})
    print(f"{datetime.now().astimezone().isoformat()} VERIFIED {name}", flush=True)
    return row


def write_summary(rows, baseline):
    import pandas as pd

    report = pd.DataFrame(rows).sort_values(["group", "case"])
    for metric in ("purchase_cost", "equivalent_cost"):
        report[f"{metric}_change_pct"] = (report[metric] / baseline[metric] - 1) * 100
    temporary = CAMPAIGN / "summary.tmp"
    report.to_csv(temporary, index=False)
    temporary.replace(CAMPAIGN / "summary.csv")
    summaries = {}
    for group in ("shape", "bias", "AR(1)"):
        selected = report.loc[report["group"] == group, "equivalent_cost_change_pct"]
        if not selected.empty:
            summaries[group] = {
                "count": len(selected),
                "min_pct": selected.min(),
                "max_pct": selected.max(),
                "mean_pct": selected.mean(),
            }
    pv_only = report.loc[report["group"] != "baseline"]
    write_json(CAMPAIGN / "pv_summary.json", {
        "equivalent_cost_change": summaries,
        "peak_reverse_power_kw": pv_only["peak_reverse_power_kw"].max(),
        "max_substation_limit_exceedance_v": pv_only["max_substation_limit_exceedance_v"].max(),
        "substation_violation_steps_above_0_1_v": int(pv_only["substation_violation_steps_above_0_1_v"].sum()),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--parallel", type=int, default=2)
    args = parser.parse_args()
    baseline_stage = json.loads((BASELINE / "result/realtime_cplx/cplx_stage.json").read_text())
    forecasts = {}
    for group, name in CASES:
        original = shlex.split((SOURCE_RUNS / name / "command.txt").read_text())
        forecast = (REPO / read_option(original, "--dayahead-pv-csv")).resolve(strict=True)
        forecasts[name] = forecast
    if args.smoke:
        run_case("shape", "smoke", forecasts[CASES[0][1]], 0.05, None, baseline_stage)
        return

    baseline_actual = digest(BASELINE / "result/PV_Price_Noised.csv")
    baseline = metrics(BASELINE / "result", "baseline", BASELINE.name, STEPS)
    rows = [baseline]
    ar1_runs = sorted(path for path in ROBUSTNESS_RUNS.glob("R34-PV-AR1-*") if path.is_dir())
    if len(ar1_runs) != 5:
        raise ValueError("Expected five existing AR(1) runs")
    rows.extend(metrics(path / "result", "AR(1)", path.name, STEPS, baseline_actual) for path in ar1_runs)
    write_summary(rows, baseline)
    write_json(CAMPAIGN / "manifest.json", {
        "baseline": str(BASELINE),
        "actual_pv_and_tariff_sha256": baseline_actual,
        "tracking_weight": 40,
        "parallel": args.parallel,
        "forecasts": {name: {"group": group, "path": str(forecasts[name]), "sha256": digest(forecasts[name])}
                      for group, name in CASES},
    })

    failed = []
    with ThreadPoolExecutor(max_workers=args.parallel) as workers:
        jobs = {
            workers.submit(run_case, group, name, forecasts[name], 18, baseline_actual, baseline_stage): name
            for group, name in CASES
        }
        for job in as_completed(jobs):
            try:
                rows.append(job.result())
                write_summary(rows, baseline)
            except Exception as error:
                failed.append(jobs[job])
                print(f"FAILED {jobs[job]}: {error}", file=sys.stderr, flush=True)
    write_json(CAMPAIGN / "status.json", {
        "status": "complete" if not failed else "failed",
        "verified_new_cases": len(rows) - 6,
        "failed_cases": failed,
    })
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        from Funcs.OPF.efficiencyOPF import realTimeEfficiencyOPF

        case_dir = Path(sys.argv[2])
        realTimeEfficiencyOPF._CPLX_GRB_DIR = case_dir / "solver_models"
        realTimeEfficiencyOPF._CPLX_GRB_DIR.mkdir()
        runner = REPO / "log_mixed_ipopt.py"
        sys.argv = [str(runner), *sys.argv[3:]]
        runpy.run_path(str(runner), run_name="__main__")
    else:
        main()
