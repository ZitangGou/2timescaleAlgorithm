# Two-timescale BESS dispatch in DC railway networks

This package runs the research solvers for day-ahead scheduling, rolling dispatch, nonlinear power-flow replay and the offline comparison. The input archive contains the railway trajectories, precomputed station loads and tariff from the study. The measured PV time series and their derivatives are confidential. By default the program generates a synthetic PV profile. The costs and timings in [the archival table](docs/reference_results.csv) describe the original runs. They are comparison values, not expected output for synthetic PV.

## Quick links

[Study cases and model settings](docs/experiments.md) · [Whole-run results](docs/reference_results.csv) · [Input checksums](inputs/manifest.json) · [Source tree](src/online/Funcs)

The main 11-substation run is **M1**. It produces the coupled dispatch and the decoupled comparison **D1**. For the 500 kWh tracking ablation, use **A0** and **A1** with a shared day-ahead plan. The input archive occupies about 279 MiB compressed.

## Installation and first run

Use Python 3.10 on Linux, Gurobi licensed for models above the size-limited license threshold and, for offline cases, an IPOPT executable on PATH. The tested versions were Python 3.10.21, Gurobi 13.0.3 and IPOPT 3.14.19. Gurobi licensing and the IPOPT executable must be configured separately. All railway inputs are included in the repository. Use a fresh clone or extract the source archive before running the commands below.

Run the commands in the extracted project directory. Each solver run requires a new output directory outside the project. Keep outputs private when using confidential inputs.

~~~sh
python3.10 -m venv ../rail-env
. ../rail-env/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --check-inputs
python run.py M1 --steps 180 --out ../rail-runs/smoke
python metrics.py ../rail-runs/smoke
~~~

The tests and input verification run without a solver license. Running a dispatch simulation requires a suitable Gurobi license. The smoke run solves the first three minutes, including the day-ahead calculation, both real-time algorithms and nonlinear replay. Its time and cost cannot be extrapolated to the whole day. By default short continuous tests optimize a shortened day-ahead horizon. Short binary tests use a full-day plan because a one-minute terminal constraint can make the binary problem infeasible.

## Full operating day

~~~sh
python run.py M1 --full --primal --plan-only --out ../rail-runs/plan
python run.py M1 --steps 180 --plan-from ../rail-runs/plan --out ../rail-runs/preview
python run.py M1 --full --plan-from ../rail-runs/plan --out ../rail-runs/main
~~~

The first command solves only the 1,080-interval day-ahead problem. The second uses the start of that schedule. For prefix comparisons, omit the last prediction horizon because the short run ends earlier. The third performs 64,800 one-second control steps. A full run can take many hours and store gigabytes of data. The offline problem is particularly demanding. Each of the six reference solves took roughly three days in the original experiments.

The original concurrent LP solve can return different SOC schedules at the same objective. The optional --primal flag fixes Gurobi Method to 0 in the working copy for the continuous day-ahead problem. This reproduced the archived M1 day-ahead schedule in local validation with the original PV input. The default retains the research solver settings. Reuse saved schedules for matched comparisons.

## PV input

Use `--pv /path/to/actual.csv` on every command in a comparison to provide your own data. The CSV has a single column named PV, in MW per substation, starting at 05:00 in chronological order. Supply 1,080 minute records, 64,800 second records or 64,801 second records including 23:00. A minute value is held for 60 seconds. If an endpoint is missing, the final reading is repeated. Signed meter readings are preserved. The study uses the same actual PV signal at every substation. No calendar date needs to be supplied.

For a Shape or Bias run with external PV, also provide `--forecast-source /path/to/alternate.csv` with the unscaled alternative series in the same format. The four Bias runs use the first alternative multiplied by 0.7, 0.8, 1.2 and 1.3. The AR(1) cases generate forecasts from the actual profile. Without user inputs, all alternative series are synthetic.

## Study map and run records

~~~sh
python run.py --list
python commands.py --out ../rail-runs/full-study
python commands.py --out ../rail-runs/private-study --pv-directory ../signals
~~~

The last two commands **print** the full set of commands for inspection. They do not launch the campaign. The optional signals directory contains actual.csv and Shape1.csv through Shape4.csv. The 67 case labels correspond to 63 run directories because four coupled runs also produce the decoupled comparisons.

Read [the experiment guide](docs/experiments.md) before comparing results. Each run saves settings.json, environment.json, the working source, resolved inputs, solver logs and CSV files. Main metrics are in metrics.json. Offline runs also write offline_metrics.json. Reusing an output directory is disabled. A run directory can contain PV data, generated plots, references and intermediate variables. Keep these files out of version control.

## Scope

The archive supports rerunning the procedure with replacement PV data. Exact numerical replication of measured-PV results requires the corresponding authorized PV series. Solver versions, LP degeneracy, hardware and the real-time cutoff can change individual actions and fallback counts. The original train-power sign convention is retained. These are simulation models. Linear fallback is approximate and its feasibility is evaluated by nonlinear replay.
